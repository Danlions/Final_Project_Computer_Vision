"""Alat anotasi ground truth: klik 4 sudut dokumen pada tiap foto -> dataset/annotations/corners.csv.

Tombol:  klik kiri = tambah titik (4 titik, urutan bebas)   u = undo   r = reset
         Enter/Spasi = simpan   s = lewati   c = ganti label kondisi   q = keluar
Foto yang sudah dianotasi otomatis dilewati, jadi bisa dilanjutkan kapan saja.
Koordinat disimpan pada resolusi ASLI foto. Jalankan di komputer lokal (butuh jendela GUI).
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scanner.evaluate import CSV_HEADER, load_annotations
from scanner.utils import list_images, order_points, read_image

ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = ["normal", "skew", "lowlight", "clutter"]
WIN = "Anotasi sudut dokumen"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "dataset/raw"))
    ap.add_argument("--output", default=str(ROOT / "dataset/annotations/corners.csv"))
    ap.add_argument("--condition", default="normal", choices=CONDITIONS, help="label awal")
    ap.add_argument("--max-view", type=int, default=1000, help="sisi terpanjang jendela (piksel)")
    a = ap.parse_args()

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(load_annotations(out))
    todo = [p for p in list_images(a.input) if p.name not in done]
    if not todo:
        print("Semua gambar sudah dianotasi (atau folder kosong).")
        return
    new_file = not out.exists()
    cond_idx = CONDITIONS.index(a.condition)
    pts = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    saved = 0
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(CSV_HEADER)
        for idx, p in enumerate(todo, 1):
            img = read_image(p)
            scale = min(1.0, a.max_view / max(img.shape[:2]))
            base = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            pts.clear()
            while True:
                view = base.copy()
                for q in pts:
                    cv2.circle(view, q, 5, (0, 255, 0), -1)
                if len(pts) > 1:
                    cv2.polylines(view, [np.array(pts, np.int32)], len(pts) == 4, (0, 255, 0), 2)
                cv2.putText(view, f"[{idx}/{len(todo)}] {p.name}  kondisi={CONDITIONS[cond_idx]}  titik={len(pts)}/4",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(WIN, view)
                k = cv2.waitKey(20) & 0xFF
                if k == ord("q"):
                    print(f"Selesai. {saved} anotasi baru -> {out}")
                    cv2.destroyAllWindows()
                    return
                if k == ord("u") and pts:
                    pts.pop()
                elif k == ord("r"):
                    pts.clear()
                elif k == ord("c"):
                    cond_idx = (cond_idx + 1) % len(CONDITIONS)
                elif k == ord("s"):
                    break
                elif k in (13, 32) and len(pts) == 4:
                    corners = order_points(np.array(pts, np.float32) / scale)
                    w.writerow([p.name] + [f"{v:.1f}" for v in corners.reshape(-1)] + [CONDITIONS[cond_idx]])
                    f.flush()
                    saved += 1
                    break
    cv2.destroyAllWindows()
    print(f"Selesai. {saved} anotasi baru -> {out}")


if __name__ == "__main__":
    main()
