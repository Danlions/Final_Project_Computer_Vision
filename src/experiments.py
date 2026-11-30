"""Eksperimen wajib P01 (hasil -> results/experiment_*.csv dan results/images/exp_*.png).

  filter    : Gaussian vs Median (+ variasi ksize) pada gambar bersih dan ber-derau salt & pepper
  threshold : global (127) vs Otsu vs adaptive (mean / gaussian) pada hasil perspektif
  lowlight  : pencahayaan rendah (gambar digelapkan bertahap), dengan/tanpa CLAHE
Uji sudut miring: beri label condition "skew" pada anotasi; ringkasan per-kondisi ada di metrics_summary.csv.

Contoh:  python src/experiments.py --exp all
         python src/experiments.py --exp filter --input dataset/synthetic --annotations dataset/synthetic/corners.csv
"""
import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scanner import ScanConfig, scan_image  # noqa: E402
from scanner.enhance import enhance  # noqa: E402
from scanner.evaluate import (corner_error, foreground_ratio, load_annotations,  # noqa: E402
                              normalized_error_pct, ocr_confidence, sharpness)
from scanner.utils import list_images, read_image  # noqa: E402
from scanner.visualize import save_panel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOL = 2.0  # % diagonal


def add_salt_pepper(img, amount=0.02, seed=0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < amount / 2] = 0
    out[mask > 1 - amount / 2] = 255
    return out


def darken(img, factor, noise_sigma=6.0, seed=0):
    """Simulasi cahaya rendah: kalikan intensitas + derau sensor."""
    rng = np.random.default_rng(seed)
    out = img.astype(np.float32) * factor + rng.normal(0, noise_sigma, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def load_set(input_dir, ann_path, limit):
    paths = list_images(input_dir)[: limit or None]
    if not paths:
        raise SystemExit(f"Tidak ada gambar di '{input_dir}'.")
    ann = load_annotations(ann_path)
    return [(p, read_image(p), ann.get(p.name)) for p in paths]


def evaluate_config(items, cfg, transform=None):
    """Jalankan pipeline pada semua gambar; return dict metrik ringkas."""
    det = succ = 0
    errs, times = [], []
    for _, img, gt in items:
        im = transform(img) if transform else img
        res = scan_image(im, cfg)
        times.append(res.runtime_ms)
        det += res.detected
        if res.detected:
            if gt is not None:
                e = corner_error(res.corners, gt["corners"])
                errs.append(e)
                succ += normalized_error_pct(e, img.shape) <= TOL
            else:
                succ += 1
    n = len(items)
    return {"detection_rate_%": 100 * det / n, "success_rate_%": 100 * succ / n,
            "mean_corner_error_px": float(np.mean(errs)) if errs else np.nan,
            "mean_runtime_ms": float(np.mean(times))}


def bar_plot(df, label_col, value_cols, path, title):
    fig, axes = plt.subplots(1, len(value_cols), figsize=(5.2 * len(value_cols), 4), squeeze=False)
    for ax, col in zip(axes[0], value_cols):
        df.plot.bar(x=label_col, y=col, ax=ax, legend=False, rot=45, color="#4C78A8")
        ax.set_title(col)
        ax.set_xlabel("")
    fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- eksperimen 1
def exp_filter(items, out):
    rows = []
    scenarios = {"bersih": None, "salt_pepper_2%": lambda im: add_salt_pepper(im, 0.02)}
    for sname, tf in scenarios.items():
        for blur in ("gaussian", "median"):
            for k in (3, 5, 9):
                m = evaluate_config(items, ScanConfig(blur=blur, ksize=k), tf)
                rows.append({"scenario": sname, "blur": blur, "ksize": k, **m})
    df = pd.DataFrame(rows)
    df.round(2).to_csv(out / "experiment_filter.csv", index=False)
    df["config"] = df["scenario"] + "|" + df["blur"] + "|k" + df["ksize"].astype(str)
    bar_plot(df, "config", ["success_rate_%", "mean_corner_error_px", "mean_runtime_ms"],
             out / "images/exp_filter.png", "Gaussian vs Median filtering")
    print("\n[filter]\n", df.drop(columns="config").round(2).to_string(index=False))


# ---------------------------------------------------------------- eksperimen 2
def exp_threshold(items, out, n_panels=5):
    methods = ["global", "otsu", "adaptive_mean", "adaptive_gaussian"]
    rows, panels = [], 0
    for p, img, _ in items:
        res = scan_image(img, ScanConfig())
        if not res.detected:
            continue
        outs = {}
        for m in methods:
            e = enhance(res.warped, m)
            outs[m] = e
            conf, words = ocr_confidence(e)
            rows.append({"filename": p.name, "threshold": m, "foreground_%": foreground_ratio(e),
                         "sharpness": sharpness(e), "ocr_conf": conf, "ocr_words": words})
        if panels < n_panels:
            save_panel(out / f"images/exp_threshold_{p.stem}.png",
                       [("Perspektif (asli)", res.warped)] + [(m, outs[m]) for m in methods],
                       title=f"Threshold: {p.name}", ncols=5, cell=3.4)
            panels += 1
    df = pd.DataFrame(rows)
    summ = df.groupby("threshold")[["foreground_%", "sharpness", "ocr_conf", "ocr_words"]].mean().round(2)
    summ.to_csv(out / "experiment_threshold.csv")
    df.round(2).to_csv(out / "experiment_threshold_per_image.csv", index=False)
    print("\n[threshold]\n", summ.to_string())
    print("Catatan: foreground_% terlalu tinggi = bayangan ikut jadi 'teks'. ocr_conf = NaN bila "
          "pytesseract tidak terpasang. Nilai akhir tetap harus dinilai juga secara visual (panel PNG).")


# ---------------------------------------------------------------- eksperimen 3
def exp_lowlight(items, out):
    rows = []
    for factor in (1.0, 0.6, 0.4, 0.25, 0.15, 0.1):
        tf = (lambda im, f=factor: darken(im, f))
        for clahe in (False, True):
            m = evaluate_config(items, ScanConfig(clahe=clahe), tf)
            rows.append({"brightness": factor, "clahe": clahe, **m})
    df = pd.DataFrame(rows)
    df.round(2).to_csv(out / "experiment_lowlight.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    for clahe, g in df.groupby("clahe"):
        ax.plot(g["brightness"], g["success_rate_%"], marker="o", label=f"CLAHE={clahe}")
    ax.invert_xaxis()
    ax.set_xlabel("faktor kecerahan (kecil = gelap)")
    ax.set_ylabel("success rate (%)")
    ax.set_title("Uji pencahayaan rendah")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "images/exp_lowlight.png", dpi=110)
    plt.close(fig)
    print("\n[lowlight]\n", df.round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="all", choices=["filter", "threshold", "lowlight", "all"])
    ap.add_argument("--input", default=str(ROOT / "dataset/raw"))
    ap.add_argument("--annotations", default=str(ROOT / "dataset/annotations/corners.csv"))
    ap.add_argument("--output", default=str(ROOT / "results"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.output)
    (out / "images").mkdir(parents=True, exist_ok=True)
    items = load_set(a.input, a.annotations, a.limit)
    print(f"{len(items)} gambar, {sum(g is not None for *_, g in items)} dengan anotasi")
    if a.exp in ("filter", "all"):
        exp_filter(items, out)
    if a.exp in ("threshold", "all"):
        exp_threshold(items, out)
    if a.exp in ("lowlight", "all"):
        exp_lowlight(items, out)
    print(f"\nHasil di {out}/experiment_*.csv dan {out}/images/exp_*.png")


if __name__ == "__main__":
    main()
