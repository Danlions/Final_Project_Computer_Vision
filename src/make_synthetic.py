"""Buat foto dokumen SINTETIS + ground truth sudut, untuk smoke test tanpa dataset asli.

Contoh:  python src/make_synthetic.py --n 30 --out dataset/synthetic
Hasil data sintetis TIDAK menggantikan 30 foto asli yang diwajibkan; hanya untuk uji kode.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scanner.evaluate import CSV_HEADER
from scanner.utils import order_points, write_image

WORDS = ["computer", "vision", "document", "scanner", "perspective", "contour", "threshold",
         "edge", "filter", "corner", "image", "project", "report", "lorem", "ipsum", "data"]


def _make_page(rng, w=600, h=800):
    page = np.full((h, w, 3), rng.integers(228, 252), np.uint8)
    cv2.putText(page, "LAPORAN PERCOBAAN", (40, 70), cv2.FONT_HERSHEY_DUPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.line(page, (40, 90), (w - 40, 90), (40, 40, 40), 2)
    y = 140
    while y < h - 60:
        text = " ".join(rng.choice(WORDS, size=int(rng.integers(4, 7))))
        cv2.putText(page, text, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 30), 1, cv2.LINE_AA)
        y += 34
    return page


def _background(rng, W, H):
    base = rng.integers(30, 170, 3).astype(np.float32)
    bg = np.ones((H, W, 3), np.float32) * base
    stripes = (np.sin(np.arange(W) / rng.uniform(6, 20))[None, :, None] * rng.uniform(4, 14))
    bg += stripes + rng.normal(0, 6, (H, W, 1))
    return np.clip(bg, 0, 255).astype(np.uint8)


def make_sample(rng, condition, W=1200, H=900, page_w=600, page_h=800):
    """Return (gambar, sudut_gt TL,TR,BR,BL)."""
    for _ in range(100):
        scale = rng.uniform(0.62, 0.85) * H / page_h
        jitter = {"normal": 0.04, "skew": 0.16, "lowlight": 0.06}[condition]
        angle = np.deg2rad(rng.uniform(-8, 8) if condition != "skew" else rng.uniform(-30, 30))
        cx, cy = W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-30, 30)
        base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32) * [page_w / 2, page_h / 2] * scale
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float32)
        quad = base @ R.T + [cx, cy]
        quad += rng.uniform(-jitter, jitter, (4, 2)) * [page_w * scale, page_h * scale]
        if quad.min() > 8 and quad[:, 0].max() < W - 8 and quad[:, 1].max() < H - 8:
            break
    src = np.array([[0, 0], [page_w - 1, 0], [page_w - 1, page_h - 1], [0, page_h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, quad.astype(np.float32))

    bg = _background(rng, W, H)
    page = _make_page(rng, page_w, page_h)
    warped = cv2.warpPerspective(page, M, (W, H))
    mask = cv2.warpPerspective(np.full((page_h, page_w), 255, np.uint8), M, (W, H))

    shadow = cv2.GaussianBlur(np.roll(mask, (12, 12), axis=(0, 1)), (41, 41), 0).astype(np.float32) / 255.0
    img = bg.astype(np.float32) * (1 - 0.45 * shadow[..., None])
    m = (mask.astype(np.float32) / 255.0)[..., None]
    img = img * (1 - m) + warped.astype(np.float32) * m

    ramp = np.linspace(rng.uniform(0.65, 1.0), rng.uniform(0.9, 1.1), W, dtype=np.float32)[None, :, None]
    img *= ramp
    if condition == "lowlight":
        img *= rng.uniform(0.25, 0.45)
    img += rng.normal(0, 4 if condition != "lowlight" else 7, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), order_points(quad)


def generate(out_dir, n=30, seed=42):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = ["normal", "skew", "lowlight"]
    rows = []
    for i in range(n):
        cond = conds[i % 3]
        img, corners = make_sample(rng, cond)
        name = f"synthetic_{i + 1:02d}_{cond}.jpg"
        write_image(out_dir / name, img)
        rows.append([name] + [f"{v:.1f}" for v in corners.reshape(-1)] + [cond])
    with open(out_dir / "corners.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(rows)
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="dataset/synthetic")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print(f"Membuat {a.n} gambar sintetis di {generate(a.out, a.n, a.seed)}")
