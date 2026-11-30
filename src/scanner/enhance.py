"""Tahap 6: thresholding / peningkatan kualitas citra hasil scan."""
import cv2

from .preprocess import to_gray

METHODS = ("global", "otsu", "adaptive_mean", "adaptive_gaussian", "clahe", "none")


def _auto_block(gray):
    b = max(15, min(gray.shape[:2]) // 30)
    return b if b % 2 == 1 else b + 1


def enhance(warped, method="adaptive_gaussian", block_size=None, C=10, global_value=127):
    """Return citra hasil (biner untuk threshold; grayscale untuk clahe/none).

    global           : ambang tetap (global_value)
    otsu             : ambang global otomatis (Otsu)
    adaptive_mean    : ambang lokal, rata-rata tetangga
    adaptive_gaussian: ambang lokal, rata-rata berbobot Gaussian
    clahe            : peningkatan kontras lokal (tanpa binerisasi)
    """
    gray = to_gray(warped)
    if method == "none":
        return gray
    if method == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    if method == "global":
        return cv2.threshold(gray, global_value, 255, cv2.THRESH_BINARY)[1]
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    block = block_size or _auto_block(gray)
    block = block if block % 2 == 1 else block + 1
    if method == "adaptive_mean":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, C)
    if method == "adaptive_gaussian":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, C)
    raise ValueError(f"metode threshold tidak dikenal: {method} (pilih dari {METHODS})")
