import numpy as np

from make_synthetic import generate
from scanner import ScanConfig, scan_image
from scanner.detect import _quad_from_contours, auto_canny
from scanner.enhance import enhance
from scanner.evaluate import corner_error, load_annotations
from scanner.transform import four_point_transform
from scanner.utils import list_images, order_points, read_image


def test_order_points_any_permutation():
    tl, tr, br, bl = [10, 10], [200, 20], [210, 300], [5, 290]
    expected = np.array([tl, tr, br, bl], np.float32)
    for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        got = order_points(expected[perm])
        assert np.allclose(got, expected)


def test_order_points_wide_skewed_quad():
    # Wide tilted quad where BL has smaller raw (x+y) than TL
    expected = np.array([[400, 100], [1800, 300], [1700, 900], [50, 440]], np.float32)
    got = order_points(expected[[3, 1, 0, 2]])
    assert np.allclose(got, expected)


def test_four_point_transform_size():
    img = np.zeros((400, 600, 3), np.uint8)
    warped, M = four_point_transform(img, [[50, 50], [350, 60], [340, 300], [40, 290]])
    assert warped.shape[0] > 200 and warped.shape[1] > 250
    assert M.shape == (3, 3)


def test_four_point_transform_out_of_bounds_replicates():
    img = np.full((200, 200, 3), 240, np.uint8)
    warped, _ = four_point_transform(img, [[-10, 10], [180, 10], [180, 180], [-10, 180]])
    assert warped.min() >= 235


def test_auto_canny_dark_noise_floor():
    import cv2
    rng = np.random.default_rng(0)
    dark = np.clip(rng.normal(4, 6, (200, 200)), 0, 255).astype(np.uint8)
    blurred = cv2.medianBlur(dark, 5)
    edges_floor = auto_canny(blurred)
    edges_unfloored = auto_canny(blurred, min_lo=0, min_hi=0)
    assert np.count_nonzero(edges_unfloored) > 5000
    assert np.count_nonzero(edges_floor) < np.count_nonzero(edges_unfloored) * 0.1


def test_quad_rejects_low_solidity_clutter():
    # Concave L-shape (large bounding hull, low solidity) followed by a clean solid rectangle
    concave = np.array([[[10, 10]], [[300, 10]], [[300, 40]], [[40, 40]], [[40, 300]], [[10, 300]]], np.int32)
    solid = np.array([[[60, 60]], [[220, 60]], [[220, 220]], [[60, 220]]], np.int32)
    quad = _quad_from_contours([concave, solid], min_area=5000, min_solidity=0.80)
    assert quad is not None
    assert np.allclose(order_points(quad), np.array([[60, 60], [220, 60], [220, 220], [60, 220]], np.float32))


def test_enhance_outputs_binary():
    img = (np.random.default_rng(0).random((200, 150, 3)) * 255).astype(np.uint8)
    for m in ("global", "otsu", "adaptive_mean", "adaptive_gaussian"):
        out = enhance(img, m)
        assert out.ndim == 2 and set(np.unique(out)) <= {0, 255}


def test_detection_on_synthetic(tmp_path):
    generate(tmp_path, n=9, seed=1)
    ann = load_annotations(tmp_path / "corners.csv")
    paths = list_images(tmp_path)
    assert len(paths) == 9 and len(ann) == 9
    ok = 0
    for p in paths:
        res = scan_image(read_image(p), ScanConfig())
        if res.detected and corner_error(res.corners, ann[p.name]["corners"]) < 15:
            ok += 1
    assert ok / len(paths) >= 0.8
