"""Thin wrapper around Tesseract that returns text lines with confidences.

Tesseract's own layout analysis sometimes puts the price column in a separate
block from the item names. Instead of trusting its block/line structure, words
are regrouped into rows geometrically: two words share a row when their
vertical centres are within half a text-height of each other.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract

# psm 4: single column of text of variable sizes - matches receipt layout.
TESS_CONFIG = "--oem 1 --psm 4"


@dataclass
class OcrLine:
    text: str
    confidence: float  # mean word confidence, 0-100
    bbox: tuple[int, int, int, int]  # x, y, w, h


@dataclass
class _Word:
    text: str
    conf: float
    x: int
    y: int
    w: int
    h: int

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


def _group_rows(words: list[_Word]) -> list[list[_Word]]:
    if not words:
        return []
    med_h = float(np.median([w.h for w in words]))
    rows: list[list[_Word]] = []
    for w in sorted(words, key=lambda w: w.cy):
        if rows and abs(w.cy - np.mean([r.cy for r in rows[-1]])) < 0.5 * med_h:
            rows[-1].append(w)
        else:
            rows.append([w])
    return rows


PRICE_TOKEN = re.compile(r"^-?\$?\d{1,4}[.,]\d{2}$")
# tried in order; the first that yields a valid price wins
REREAD_CONFIGS = ["--oem 1 --psm 8", "--oem 1 --psm 13",
                  "--oem 1 --psm 8 -c tessedit_char_whitelist=0123456789.,$-"]


def _reread_price(image: np.ndarray, box: tuple[int, int, int, int]) -> str | None:
    """OCR one price region again, trying a few preprocessings and page modes."""
    x, y, w, h = box
    pad = max(4, h // 3)
    y0, y1 = max(0, y - pad), min(image.shape[0], y + h + pad)
    x0, x1 = max(0, x - 2 * pad), min(image.shape[1], x + w + 2 * pad)
    crop = image[y0:y1, x0:x1]
    big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fallback = None
    for variant in (crop, big, binary):
        v = cv2.copyMakeBorder(variant, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        for cfg in REREAD_CONFIGS:
            # leading dashes are almost always the crop catching a separator line
            txt = pytesseract.image_to_string(v, config=cfg).strip().replace(" ", "").lstrip("-_~")
            if PRICE_TOKEN.match(txt):
                return txt
            if fallback is None and re.fullmatch(r"\d{3,6}", txt):  # lost decimal point: "1923"
                fallback = f"{txt[:-2]}.{txt[-2:]}"
    return fallback


def _refine_prices(image: np.ndarray, rows: list[list[_Word]]) -> None:
    """Second pass over the price column.

    The column's extent is estimated from rows whose last token already parses
    as a price. For every other row, all words that fall inside the column are
    merged into one region and re-read (prices are often split into fragments
    like "ye C4)" by the first pass).
    """
    good = [r[-1] for r in rows if len(r) > 1 and PRICE_TOKEN.match(r[-1].text)]
    if len(good) >= 2:
        anchors, price_w = good, max(w.w for w in good)
    else:  # first pass mangled every price: anchor on trailing tokens that contain digits
        anchors = [r[-1] for r in rows if len(r) > 1 and any(c.isdigit() for c in r[-1].text)]
        price_w = 0.12 * image.shape[1]
        if len(anchors) < 3:
            return
    col_right = float(np.median([w.x + w.w for w in anchors]))
    col_left = col_right - 1.3 * price_w
    for r in rows:
        if len(r) < 2 or PRICE_TOKEN.match(r[-1].text) or ":" in r[-1].text:  # skip times
            continue
        in_col = [w for w in r[1:] if w.x > col_left]
        if not in_col or abs(in_col[-1].x + in_col[-1].w - col_right) > 0.05 * image.shape[1]:
            continue
        x0 = min(w.x for w in in_col); y0 = min(w.y for w in in_col)
        # extend to the right margin: a truncated first-pass box ("8.") may stop short of the cents
        x1 = max(max(w.x + w.w for w in in_col), int(col_right + 0.5 * price_w))
        x1 = min(x1, image.shape[1] - 1)
        y1 = max(w.y + w.h for w in in_col)
        fixed = _reread_price(image, (x0, y0, x1 - x0, y1 - y0))
        if fixed:
            for w in in_col[:-1]:
                r.remove(w)
            r[-1].text = fixed


# first-pass page modes, tried in order until the layout looks like a receipt
PAGE_CONFIGS = [TESS_CONFIG, "--oem 1 --psm 6", "--oem 1 --psm 11"]


def _first_pass(image: np.ndarray, config: str) -> list[list[_Word]]:
    d = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
    words = [_Word(t.strip(), float(c), x, y, w, h)
             for t, c, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"], d["width"], d["height"])
             if t.strip()]
    rows = _group_rows(words)
    for row in rows:
        row.sort(key=lambda w: w.x)
    return rows


def _numeric_rows(rows: list[list[_Word]]) -> int:
    return sum(1 for r in rows if len(r) > 1 and any(c.isdigit() for c in r[-1].text))


def ocr_lines(image: np.ndarray, config: str | None = None, refine: bool = True) -> list[OcrLine]:
    """OCR a prepared receipt image into rows of text.

    If the first page mode finds fewer than three rows ending in a number (the
    price column was missed entirely), the next page mode is tried and the
    attempt with the most numeric rows wins.
    """
    configs = [config] if config else (PAGE_CONFIGS if refine else PAGE_CONFIGS[:1])
    best: list[list[_Word]] = []
    for cfg in configs:
        rows = _first_pass(image, cfg)
        if _numeric_rows(rows) > _numeric_rows(best):
            best = rows
        if _numeric_rows(best) >= 3:
            break
    rows = best
    if refine and image.ndim == 2:
        _refine_prices(image, rows)
    lines = []
    for row in rows:
        x0, y0 = min(w.x for w in row), min(w.y for w in row)
        x1, y1 = max(w.x + w.w for w in row), max(w.y + w.h for w in row)
        confs = [w.conf for w in row if w.conf >= 0]
        lines.append(OcrLine(" ".join(w.text for w in row), float(np.mean(confs)) if confs else 0.0,
                             (x0, y0, x1 - x0, y1 - y0)))
    return lines
