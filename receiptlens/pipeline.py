"""End-to-end pipeline: photo -> detected sheet -> rectified -> enhanced -> OCR -> JSON."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detect import Detection, detect_receipt
from .enhance import enhance
from .geometry import rectify
from .ocr import OcrLine, ocr_lines
from .parse import Receipt, parse_receipt


@dataclass
class ScanResult:
    receipt: Receipt
    detection: Detection | None
    lines: list[OcrLine]
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)


def load_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return img


def scan(image: np.ndarray, *, rectify_sheet: bool = True, enhance_image: bool = True,
         refine_prices: bool = True, keep_stages: bool = False) -> ScanResult:
    """Run the full pipeline. The flags exist so each stage can be ablated."""
    t: dict[str, float] = {}
    stages: dict[str, np.ndarray] = {}

    t0 = time.perf_counter()
    det = detect_receipt(image) if rectify_sheet else None
    t["detect"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    crop = rectify(image, det.corners) if det is not None else image
    t["rectify"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    if det is not None:
        ready = enhance(crop, photometric=enhance_image)
    else:  # raw baseline: the whole photo, grayscale, no geometric help
        ready = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    t["enhance"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    lines = ocr_lines(ready, refine=refine_prices)
    t["ocr"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    receipt = parse_receipt([l.text for l in lines])
    t["parse"] = (time.perf_counter() - t0) * 1000

    if keep_stages:
        overlay = image.copy()
        if det is not None:
            pts = np.round(det.corners).astype(np.int32)
            cv2.polylines(overlay, [pts], True, (0, 200, 255), max(3, image.shape[1] // 250))
            for p in pts:
                cv2.circle(overlay, tuple(int(v) for v in p), max(6, image.shape[1] // 120), (0, 80, 255), -1)
        stages = {"detected": overlay, "rectified": crop, "enhanced": ready}
    return ScanResult(receipt, det, lines, stages, t)


def scan_file(path: str | Path, **kw) -> ScanResult:
    return scan(load_image(path), **kw)
