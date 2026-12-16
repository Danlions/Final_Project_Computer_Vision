"""Entry point: jalankan Automatic Document Scanner pada satu folder foto.

Contoh:
  python src/main.py
  python src/main.py --blur median --ksize 5 --threshold adaptive_gaussian
  python src/main.py --input dataset/synthetic --annotations dataset/synthetic/corners.csv --output results/synthetic
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scanner import ScanConfig, scan_image
from scanner.enhance import METHODS as THRESH_METHODS
from scanner.evaluate import (contrast, corner_error, foreground_ratio, load_annotations,
                              normalized_error_pct, sharpness)
from scanner.preprocess import BLUR_METHODS, to_gray
from scanner.detect import STRATEGIES
from scanner.utils import list_images, read_image, write_image
from scanner.visualize import draw_prediction_vs_gt, save_panel

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "dataset/raw"), help="folder foto dokumen")
    ap.add_argument("--annotations", default=str(ROOT / "dataset/annotations/corners.csv"),
                    help="CSV ground truth sudut (opsional)")
    ap.add_argument("--output", default=str(ROOT / "results"), help="folder hasil")
    ap.add_argument("--blur", default="median", choices=BLUR_METHODS)
    ap.add_argument("--ksize", type=int, default=5)
    ap.add_argument("--clahe", action="store_true", help="aktifkan CLAHE sebelum filtering")
    ap.add_argument("--strategy", default="both", choices=STRATEGIES)
    ap.add_argument("--threshold", default="adaptive_gaussian", choices=THRESH_METHODS)
    ap.add_argument("--tol", type=float, default=2.0,
                    help="batas corner error (%% diagonal gambar) agar dianggap berhasil, default 2.0")
    ap.add_argument("--limit", type=int, default=0, help="proses hanya N gambar pertama (0 = semua)")
    ap.add_argument("--no-figures", action="store_true", help="lewati panel matplotlib (lebih cepat)")
    ap.add_argument("--gui", action="store_true", help="buka aplikasi GUI interaktif (src/app.py)")
    return ap.parse_args()


def summarize(df):
    """Ringkasan: seluruh data dan per-kondisi."""
    def agg(g):
        return pd.Series({
            "n_images": len(g),
            "detection_rate_%": 100 * g["detected"].mean(),
            "success_rate_%": 100 * g["success"].mean(),
            "mean_corner_error_px": g["corner_error_px"].mean(),
            "mean_corner_error_%diag": g["corner_error_pct"].mean(),
            "median_corner_error_px": g["corner_error_px"].median(),
            "mean_runtime_ms": g["runtime_ms"].mean(),
        })
    overall = agg(df).to_frame("ALL").T
    by_cond = df.groupby("condition").apply(agg, include_groups=False) if df["condition"].nunique() > 1 else None
    return pd.concat([overall, by_cond]) if by_cond is not None else overall


def main():
    a = parse_args()
    if a.gui:
        from app import ScannerApp
        ScannerApp().mainloop()
        return
    cfg = ScanConfig(blur=a.blur, ksize=a.ksize, clahe=a.clahe, strategy=a.strategy, threshold=a.threshold)
    out = Path(a.output)
    paths = list_images(a.input)
    if a.limit:
        paths = paths[: a.limit]
    if not paths:
        raise SystemExit(f"Tidak ada gambar di '{a.input}'. Taruh foto di dataset/raw/ "
                         f"atau buat data uji: python src/make_synthetic.py")
    ann = load_annotations(a.annotations)
    print(f"{len(paths)} gambar | anotasi: {len(ann)} | config: {cfg.as_dict()}")

    rows = []
    for i, p in enumerate(paths, 1):
        img = read_image(p)
        res = scan_image(img, cfg)
        gt = ann.get(p.name)
        err_px = err_pct = np.nan
        if res.detected and gt is not None:
            err_px = corner_error(res.corners, gt["corners"])
            err_pct = normalized_error_pct(err_px, img.shape)
        success = bool(res.detected and (gt is None or err_pct <= a.tol))

        rows.append({
            "filename": p.name,
            "condition": gt["condition"] if gt else "unknown",
            "detected": res.detected, "success": success, "method": res.method,
            "corner_error_px": err_px, "corner_error_pct": err_pct,
            "runtime_ms": round(res.runtime_ms, 2),
            "width": img.shape[1], "height": img.shape[0],
            "sharpness": sharpness(to_gray(res.enhanced)) if res.detected else np.nan,
            "contrast": contrast(to_gray(res.enhanced)) if res.detected else np.nan,
            "foreground_%": foreground_ratio(res.enhanced) if res.detected and res.enhanced.ndim == 2 else np.nan,
            "blur": cfg.blur, "ksize": cfg.ksize, "clahe": cfg.clahe, "threshold": cfg.threshold,
        })

        stem = p.stem
        vis = draw_prediction_vs_gt(img, res.corners, gt["corners"] if gt else None)
        write_image(out / "images/corners" / f"{stem}.jpg", vis)
        if res.detected:
            write_image(out / "images/warped" / f"{stem}.jpg", res.warped)
            write_image(out / "images/scan" / f"{stem}.png", res.enhanced)
        if not a.no_figures:
            save_panel(out / "images/panels" / f"{stem}.png",
                       [("Sebelum", img), ("Corner (hijau=prediksi, merah=GT)", vis),
                        ("Perspektif dikoreksi", res.warped), (f"Hasil scan ({cfg.threshold})", res.enhanced)],
                       title=f"{p.name} | {res.method} | {res.runtime_ms:.0f} ms")
        print(f"[{i:>3}/{len(paths)}] {p.name:<40} {res.method:<14} "
              f"err={err_px:6.1f}px  {res.runtime_ms:6.0f} ms")

    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "metrics.csv", index=False)
    summary = summarize(df)
    summary.round(2).to_csv(out / "metrics_summary.csv")
    print("\n=== RINGKASAN ===")
    print(summary.round(2).to_string())
    print(f"\nTersimpan di: {out}/metrics.csv, metrics_summary.csv, images/")
    if not ann:
        print("Catatan: belum ada anotasi -> corner error tidak dihitung. Jalankan: python src/annotate.py")


if __name__ == "__main__":
    main()
