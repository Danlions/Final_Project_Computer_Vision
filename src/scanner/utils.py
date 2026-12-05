"""Fungsi bantu: baca/tulis gambar, urutkan titik sudut, resize."""
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(folder):
    """Daftar semua gambar (rekursif) di folder, terurut."""
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


def read_image(path):
    """Baca gambar BGR. Aman untuk path non-ASCII (Windows). EXIF orientation diikuti."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gagal membaca gambar: {path}")
    return img


def write_image(path, img):
    """Tulis gambar; membuat folder otomatis."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"Gagal menulis gambar: {path}")
    buf.tofile(str(path))


def order_points(pts):
    """Urutkan 4 titik menjadi [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])  # searah jarum jam (sumbu y ke bawah)
    pts = pts[np.argsort(ang)]
    # Normalisasi rentang x dan y mencegah rotasi 90° pada dokumen miring/lebar
    span = np.maximum(pts.max(axis=0) - pts.min(axis=0), 1.0)
    norm = (pts - pts.min(axis=0)) / span
    start = int(np.argmin(norm.sum(axis=1)))  # titik dengan (x_norm + y_norm) terkecil = top-left
    return np.roll(pts, -start, axis=0).astype(np.float32)


def resize_max_dim(img, max_dim=800):
    """Perkecil gambar agar sisi terpanjang <= max_dim. Return (gambar_kecil, skala)."""
    h, w = img.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale == 1.0:
        return img.copy(), 1.0
    small = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return small, scale
