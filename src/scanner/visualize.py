"""Visualisasi: gambar sudut, panel sebelum/sesudah."""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # tanpa jendela GUI; aman di server/VS Code
import matplotlib.pyplot as plt  # noqa: E402

from .utils import order_points  # noqa: E402

LABELS = ("TL", "TR", "BR", "BL")


def draw_corners(img, corners, color=(0, 255, 0), label=True):
    """Gambar poligon dan 4 sudut pada salinan gambar."""
    out = img.copy()
    if corners is None:
        return out
    pts = order_points(corners)
    t = max(2, int(round(max(out.shape[:2]) / 400)))
    cv2.polylines(out, [pts.astype(int).reshape(-1, 1, 2)], True, color, t, cv2.LINE_AA)
    for p, name in zip(pts, LABELS):
        cv2.circle(out, tuple(int(v) for v in p), t * 3, color, -1, cv2.LINE_AA)
        if label:
            cv2.putText(out, name, (int(p[0]) + t * 4, int(p[1]) - t * 4), cv2.FONT_HERSHEY_SIMPLEX,
                        t * 0.4, color, max(1, t // 2 + 1), cv2.LINE_AA)
    return out


def draw_prediction_vs_gt(img, pred, gt):
    """Prediksi (hijau) vs ground truth (merah)."""
    out = draw_corners(img, gt, (0, 0, 255), label=False)
    return draw_corners(out, pred, (0, 255, 0), label=True)


def save_panel(path, items, title=None, ncols=None, cell=4.0):
    """Simpan beberapa gambar berdampingan. items = [(judul, citra BGR atau gray), ...]."""
    n = len(items)
    ncols = ncols or n
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * 1.15 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, im) in zip(axes.ravel(), items):
        if im is None:
            ax.set_title(f"{name}\n(gagal)", fontsize=9, color="red")
            continue
        if im.ndim == 2:
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(name, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
