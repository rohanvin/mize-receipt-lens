"""End-to-end tests on synthetic photos (deterministic seeds)."""
import shutil

import numpy as np
import pytest

from receiptlens.detect import detect_receipt
from receiptlens.geometry import polygon_iou
from synth.generate import generate_one

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_detection_finds_the_receipt(seed):
    photo, truth = generate_one(seed)
    det = detect_receipt(photo)
    assert det.method != "full-frame"
    assert polygon_iou(det.corners, np.array(truth.corners), photo.shape[:2]) > 0.93


def test_detection_falls_back_on_blank_image():
    det = detect_receipt(np.full((400, 300, 3), 90, np.uint8))
    assert det.method == "full-frame"


@needs_tesseract
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_end_to_end(seed):
    from receiptlens import scan
    photo, truth = generate_one(seed)
    res = scan(photo, keep_stages=True)
    r, ocr = res.receipt, f"\n--- OCR text ---\n{res.text}"
    assert r.total == pytest.approx(truth.total), ocr
    assert r.merchant == truth.merchant, ocr
    assert r.date == truth.date, ocr
    assert r.validated, ocr
    assert sorted(i.price for i in r.items) == pytest.approx(sorted(i["price"] for i in truth.items))
