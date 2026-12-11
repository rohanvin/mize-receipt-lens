"""Make a rectified receipt easy to read for OCR.

Geometric normalisation (always applied after rectification):

* **Upright orientation** - receipts are taller than wide, so landscape crops
  are rotated to portrait.
* **Scale normalisation** - Tesseract is most accurate when capital letters are
  roughly 20-40 px tall, so the crop is resized to a fixed width.
* **Quiet zone** - the sheet edge is trimmed and a white border added; dark
  background slivers at the edge otherwise confuse Tesseract's layout analysis
  (it tends to drop the whole price column).

Photometric enhancement (optional, ablated in the benchmark):

* **Illumination flattening** - divide the image by an estimate of the paper
  background (dilate + large median blur). This removes shadows and lighting
  gradients without touching the ink.
* **Non-local-means denoising** - suppresses sensor noise and JPEG artefacts.
"""
from __future__ import annotations

import cv2
import numpy as np

TARGET_WIDTH = 1100


def make_upright(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if w > h * 1.15:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    k = max(31, (min(gray.shape) // 12) | 1)
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), k)
    norm = cv2.divide(gray, background, scale=255)
    return cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)


def normalise_geometry(rectified_bgr: np.ndarray) -> np.ndarray:
    """Upright, fixed-width grayscale crop with a white quiet zone."""
    img = make_upright(rectified_bgr)
    scale = TARGET_WIDTH / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    m = int(0.012 * gray.shape[1])
    gray = clear_border(gray[m:-m or None, m:-m or None])
    return cv2.copyMakeBorder(gray, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)


def clear_border(gray: np.ndarray) -> np.ndarray:
    """Paint out dark regions connected to the image edge (leftover background).

    Uses a local (adaptive) threshold so a shadowed but blank paper area is not
    mistaken for background.
    """
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 15)
    dark |= (gray < 0.45 * np.median(gray)).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    h, w = gray.shape
    out = gray.copy()
    paper = int(np.percentile(gray, 90))
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            out[labels == i] = paper
    return out


def enhance(rectified_bgr: np.ndarray, photometric: bool = True) -> np.ndarray:
    gray = normalise_geometry(rectified_bgr)
    if not photometric:
        return gray
    flat = flatten_illumination(gray)
    return cv2.fastNlMeansDenoising(flat, h=7)
