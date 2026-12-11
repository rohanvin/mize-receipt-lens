"""Locate the receipt (a bright, roughly rectangular sheet) in a photo.

Three complementary candidate generators are combined:

1. **Whiteness segmentation** - receipt paper is bright *and* unsaturated.
   Otsu threshold on `lightness - 1.5 * saturation`, then a large
   morphological close to fill in the printed text.
2. **Brightness segmentation** - plain Otsu on LAB lightness, for grey or
   low-saturation backgrounds where whiteness is less discriminative.
3. **Edge contours** - Canny edges, dilated, closed and filled, for cases
   where the background is light and photometric cues are ambiguous.

Each candidate contour is reduced to a quadrilateral (polygon approximation,
falling back to the minimum-area rectangle) and scored by
`solidity * sqrt(coverage) * whiteness_fill`: how well the quad explains the
contour, how much of the frame it covers, and how much of the quad is
actually paper-white.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import order_corners

WORK_HEIGHT = 800  # detection runs on a downscaled copy for speed


@dataclass
class Detection:
    corners: np.ndarray  # (4, 2) float32, TL TR BR BL, in original image pixels
    score: float
    method: str


def _quad_from_contour(cnt: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.04, 0.05, 0.07):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def _score(cnt: np.ndarray, quad: np.ndarray, frame_area: float, white: np.ndarray) -> float:
    quad_area = cv2.contourArea(quad.astype(np.float32))
    if quad_area <= 0:
        return 0.0
    cover = quad_area / frame_area
    if cover < 0.05 or cover > 0.98:
        return 0.0
    solidity = min(cv2.contourArea(cnt) / quad_area, quad_area / max(cv2.contourArea(cnt), 1))
    qmask = np.zeros(white.shape, np.uint8)
    cv2.fillPoly(qmask, [np.round(quad).astype(np.int32)], 1)
    fill = float(white[qmask > 0].mean() / 255) if qmask.any() else 0.0
    return float(solidity * np.sqrt(cover) * fill)


def _whiteness_mask(small: np.ndarray, close: bool = True) -> np.ndarray:
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    L = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    w = np.clip(L - 1.5 * hsv[..., 1].astype(np.float32), 0, 255).astype(np.uint8)
    w = cv2.GaussianBlur(w, (5, 5), 0)
    _, mask = cv2.threshold(w, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if close:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def _brightness_mask(small: np.ndarray) -> np.ndarray:
    L = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 0]
    L = cv2.GaussianBlur(L, (5, 5), 0)
    _, mask = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)


def _edge_mask(small: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 50, 50)
    v = float(np.median(gray))
    edges = cv2.Canny(gray, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    # fill closed outlines so contour area reflects the enclosed sheet
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(edges)
    cv2.drawContours(filled, cnts, -1, 255, cv2.FILLED)
    return filled


def detect_receipt(image: np.ndarray) -> Detection:
    """Return the best receipt quadrilateral. Falls back to the full frame."""
    h, w = image.shape[:2]
    scale = WORK_HEIGHT / h if h > WORK_HEIGHT else 1.0
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else image
    frame_area = small.shape[0] * small.shape[1]

    white = _whiteness_mask(small)
    best: Detection | None = None
    candidates = (("whiteness", white), ("brightness", _brightness_mask(small)), ("edges", _edge_mask(small)))
    for method, mask in candidates:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
            quad = _quad_from_contour(cnt)
            s = _score(cnt, quad, frame_area, white)
            if best is None or s > best.score:
                best = Detection(order_corners(quad / scale), s, method)

    if best is None or best.score < 0.15:
        full = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        return Detection(full, 0.0, "full-frame")
    return best
