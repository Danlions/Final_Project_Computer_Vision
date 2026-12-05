"""Tahap 3-4: edge detection, contour detection, dan pencarian 4 sudut dokumen."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .preprocess import preprocess
from .utils import order_points, resize_max_dim

STRATEGIES = ("canny", "otsu", "both")


@dataclass
class Detection:
    corners: "np.ndarray | None"  # 4x2, koordinat gambar ASLI, urutan TL,TR,BR,BL
    method: str = "failed"        # mis. "canny-quad", "otsu-minrect", "failed"
    debug: dict = field(default_factory=dict)  # citra perantara (skala kecil) untuk visualisasi


def auto_canny(gray, sigma=0.33, min_lo=10, min_hi=30):
    """Canny dengan ambang otomatis dari median intensitas (dengan batas bawah anti-derau)."""
    v = float(np.median(gray))
    lo = int(max(min_lo, (1.0 - sigma) * v))
    hi = int(max(min_hi, min(255, (1.0 + sigma) * v)))
    return cv2.Canny(gray, lo, max(hi, lo + 1))


def _canny_mask(gray, dilate_iter=1, close_iter=1):
    edges = auto_canny(gray)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.dilate(edges, k, iterations=dilate_iter) if dilate_iter > 0 else edges.copy()
    if close_iter > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=close_iter)
    return edges, mask


def _otsu_mask(gray):
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    return mask, cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)


def _contours(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(cnts, key=cv2.contourArea, reverse=True)[:10]


def _quad_from_contours(cnts, min_area, max_area=None, min_solidity=0.80):
    """Cari kontur terbesar yang konveks dan bisa didekati poligon 4 titik (approxPolyDP)."""
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            break
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0 or (area / hull_area) < min_solidity:
            continue
        if max_area is not None and hull_area > max_area:
            continue
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.04, 0.05, 0.06):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                return approx.reshape(4, 2).astype(np.float32)
    return None


def _minrect_from_contours(cnts, min_area, max_area=None, min_solidity=0.50):
    """Fallback: persegi panjang berputar minimum dari kontur valid terbesar."""
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            break
        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area <= 0 or (area / hull_area) < min_solidity:
            continue
        if max_area is not None and hull_area > max_area:
            continue
        return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    return None


def find_document_corners(img, blur="gaussian", ksize=5, clahe=False, strategy="both",
                          max_dim=800, min_area_ratio=0.15, min_solidity=0.80):
    """Deteksi 4 sudut dokumen pada gambar BGR. Koordinat dikembalikan pada skala gambar asli."""
    small, scale = resize_max_dim(img, max_dim)
    gray = preprocess(small, blur, ksize, clahe)
    img_area = small.shape[0] * small.shape[1]
    min_area = min_area_ratio * img_area
    max_area = 0.96 * img_area

    order = ["canny", "otsu"] if strategy == "both" else [strategy]
    stages = {}
    for name in order:
        if name == "canny":
            raw, mask = _canny_mask(gray)
        elif name == "otsu":
            raw, mask = _otsu_mask(gray)
        else:
            raise ValueError(f"strategy tidak dikenal: {name} (pilih dari {STRATEGIES})")
        stages[name] = (raw, mask, _contours(mask))

    debug = {"gray": gray, "scale": scale,
             **{f"{n}_raw": s[0] for n, s in stages.items()},
             **{f"{n}_mask": s[1] for n, s in stages.items()}}

    for name, (_, _, cnts) in stages.items():          # 1) poligon 4 titik
        quad = _quad_from_contours(cnts, min_area, max_area=max_area, min_solidity=min_solidity)
        if quad is not None:
            return Detection(order_points(quad / scale), f"{name}-quad", debug)
    for name, (_, _, cnts) in stages.items():          # 2) fallback minAreaRect
        rect = _minrect_from_contours(cnts, min_area, max_area=max_area)
        if rect is not None:
            return Detection(order_points(rect / scale), f"{name}-minrect", debug)
    return Detection(None, "failed", debug)
