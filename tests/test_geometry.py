import cv2
import numpy as np
import pytest

from receiptlens.geometry import order_corners, polygon_iou, rectify


def rotated_rect(cx, cy, w, h, deg):
    rect = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], np.float32)
    a = np.deg2rad(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    return rect @ R.T + [cx, cy]


@pytest.mark.parametrize("deg", [-30, -10, 0, 10, 30])
def test_order_corners_any_input_order(deg):
    quad = rotated_rect(200, 300, 100, 200, deg)
    shuffled = quad[[2, 0, 3, 1]]
    np.testing.assert_allclose(order_corners(shuffled), quad, atol=1e-4)


def test_rectify_recovers_upright_sheet():
    img = np.zeros((600, 600, 3), np.uint8)
    quad = rotated_rect(300, 300, 200, 400, 20)
    cv2.fillPoly(img, [quad.astype(np.int32)], (255, 255, 255))
    out = rectify(img, quad)
    assert abs(out.shape[0] - 400) <= 2 and abs(out.shape[1] - 200) <= 2
    assert out[5:-5, 5:-5].mean() > 245  # all paper, no background


def test_polygon_iou():
    a = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    assert polygon_iou(a, a, (200, 200)) == pytest.approx(1.0)
    assert polygon_iou(a, a + 150, (300, 300)) == 0.0
    assert polygon_iou(a, a + [50, 0], (200, 200)) == pytest.approx(1 / 3, abs=0.02)
