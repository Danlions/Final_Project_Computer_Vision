"""Evaluasi: anotasi ground truth, corner error, dan metrik kualitas citra."""
import csv
from pathlib import Path

import cv2
import numpy as np

from .utils import order_points

CORNER_COLS = ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"]
CSV_HEADER = ["filename"] + CORNER_COLS + ["condition"]


def load_annotations(csv_path):
    """Baca anotasi sudut. Return {nama_file: {"corners": 4x2 (TL,TR,BR,BL), "condition": str}}.

    Format CSV: filename,x1,y1,x2,y2,x3,y3,x4,y4,condition  (condition opsional)
    """
    ann = {}
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return ann
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                pts = np.array([float(row[c]) for c in CORNER_COLS], dtype=np.float32).reshape(4, 2)
            except (KeyError, ValueError, TypeError):
                continue
            ann[row["filename"].strip()] = {
                "corners": order_points(pts),
                "condition": (row.get("condition") or "normal").strip() or "normal",
            }
    return ann


def corner_error(pred, gt):
    """Rata-rata jarak Euclidean (piksel) antar-sudut prediksi dan ground truth."""
    p, g = order_points(pred), order_points(gt)
    return float(np.linalg.norm(p - g, axis=1).mean())


def normalized_error_pct(err_px, shape):
    """Corner error sebagai persen dari panjang diagonal gambar (agar adil antar resolusi)."""
    h, w = shape[:2]
    return 100.0 * err_px / float(np.hypot(h, w))


def sharpness(gray):
    """Variansi Laplacian: makin tinggi makin tajam."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def contrast(gray):
    """Standar deviasi intensitas: proksi sederhana untuk kontras."""
    return float(gray.std())


def foreground_ratio(binary):
    """Persentase piksel gelap (teks) pada citra biner. Halaman teks umumnya kecil (sekitar 3-20%);
    nilai sangat besar biasanya berarti bayangan/derau ikut menjadi 'teks'."""
    return 100.0 * float((binary < 128).mean())


def ocr_confidence(img):
    """Metrik keterbacaan opsional via Tesseract. Return (rata-rata confidence, jumlah kata) atau (nan, 0)."""
    try:
        import pytesseract
        from pytesseract import Output

        d = pytesseract.image_to_data(img, output_type=Output.DICT)
        confs = [float(c) for c, t in zip(d["conf"], d["text"]) if str(t).strip() and float(c) >= 0]
        return (float(np.mean(confs)) if confs else 0.0), len(confs)
    except Exception:
        return float("nan"), 0
