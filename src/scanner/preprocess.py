"""Tahap 2: preprocessing (grayscale + filtering)."""
import cv2

BLUR_METHODS = ("gaussian", "median", "bilateral", "none")


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()


def _odd(k):
    k = int(k)
    return k if k % 2 == 1 else k + 1


def denoise(gray, method="median", ksize=5):
    """Filtering: Median (default hasil tuning) vs Gaussian, plus bilateral/none sebagai pembanding."""
    k = max(3, _odd(ksize))
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(gray, k)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 9, 75, 75)
    if method == "none":
        return gray
    raise ValueError(f"blur tidak dikenal: {method} (pilih salah satu dari {BLUR_METHODS})")


def preprocess(img, method="median", ksize=5, clahe=False, clip_limit=1.0,
               tile_grid_size=(8, 8), auto_clahe_thresh=70.0):
    """BGR -> grayscale -> (opsional CLAHE sebelum denoise) -> filtering.

    clahe: False | True | "auto" (hanya aktif bila rata-rata intensitas < auto_clahe_thresh).
    """
    gray = to_gray(img)
    apply_clahe = (gray.mean() < auto_clahe_thresh) if clahe == "auto" else bool(clahe)
    if apply_clahe:
        gray = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(gray)
    return denoise(gray, method, ksize)
