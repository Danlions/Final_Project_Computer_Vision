"""Tahap 5: koreksi perspektif (perspective transform)."""
import cv2
import numpy as np

from .utils import order_points


def four_point_transform(img, corners):
    """Luruskan dokumen berdasarkan 4 sudut. Return (citra_hasil, matriks_3x3)."""
    tl, tr, br, bl = order_points(corners)
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    width, height = max(width, 2), max(height, 2)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    # BORDER_REPLICATE mencegah tepi hitam buatan bila sudut fallback sedikit keluar bingkai
    warped = cv2.warpPerspective(img, M, (width, height), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, M
