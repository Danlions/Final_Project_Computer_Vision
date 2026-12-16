"""Aplikasi GUI interaktif: P01 Automatic Document Scanner.

Jalankan:
  python src/app.py
"""
import argparse
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scanner import ScanConfig, scan_image
from scanner.enhance import METHODS as THRESH_METHODS
from scanner.evaluate import corner_error, foreground_ratio, load_annotations, normalized_error_pct, sharpness
from scanner.preprocess import BLUR_METHODS, to_gray
from scanner.utils import list_images, read_image, write_image
from scanner.visualize import draw_prediction_vs_gt


def _cv_to_pil(img_bgr_or_gray, max_w: int, max_h: int) -> Image.Image:
    """Konversi citra OpenCV (BGR/gray) ke PIL Image terskala agar muat di kanvas."""
    if img_bgr_or_gray.ndim == 2:
        rgb = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return Image.fromarray(resized)


class ScannerApp(tk.Tk):
    """Antarmuka desktop interaktif untuk Automatic Document Scanner (P01)."""

    def __init__(self, initial_image: str | None = None):
        super().__init__()
        self.title("P01 - Automatic Document Scanner (Computer Vision)")
        self.geometry("1280x750")
        self.minsize(1020, 680)
        self.configure(bg="#f1f5f9")

        self.dataset_paths = list_images(ROOT / "dataset/raw")
        self.annotations = load_annotations(ROOT / "dataset/annotations/corners.csv")
        self.current_path: Path | None = None
        self.current_img: np.ndarray | None = None
        self.last_result = None
        self._photo_refs: list[ImageTk.PhotoImage] = []

        self._init_vars()
        self._build_ui()

        if initial_image and Path(initial_image).exists():
            self.load_image(Path(initial_image))
        elif self.dataset_paths:
            self.load_image(self.dataset_paths[0])

    def _init_vars(self):
        self.var_sample = tk.StringVar()
        self.var_blur = tk.StringVar(value="median")
        self.var_ksize = tk.IntVar(value=5)
        self.var_clahe = tk.BooleanVar(value=False)
        self.var_strategy = tk.StringVar(value="both")
        self.var_threshold = tk.StringVar(value="adaptive_gaussian")
        self.var_C = tk.IntVar(value=12)
        self.var_show_gt = tk.BooleanVar(value=True)
        self.var_auto_scan = tk.BooleanVar(value=False)
        self.var_status = tk.StringVar(value="Siap. Pilih foto dokumen lalu klik 'Scan Dokumen'.")

    def _build_ui(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Header.TLabel", font=("Segoe UI", 12, "bold"), foreground="#0f172a", background="#f1f5f9")
        style.configure("Sub.TLabel", font=("Segoe UI", 9), foreground="#475569", background="#f1f5f9")
        style.configure("Card.TFrame", background="#ffffff", relief="solid", borderwidth=1)
        style.configure("PanelTitle.TLabel", font=("Segoe UI", 10, "bold"), foreground="#1e3a5f", background="#ffffff")
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"))

        # Top header bar
        top = tk.Frame(self, bg="#1e3a5f", padx=14, pady=9)
        top.pack(fill="x")
        tk.Label(
            top,
            text="P01 - Automatic Document Scanner",
            font=("Segoe UI", 13, "bold"),
            fg="#ffffff",
            bg="#1e3a5f",
        ).pack(side="left")
        tk.Label(
            top,
            text="Mata Kuliah Computer Vision  |  Preprocessing • Deteksi 4 Sudut • Perspective Warp • Thresholding",
            font=("Segoe UI", 9),
            fg="#cbd5e1",
            bg="#1e3a5f",
        ).pack(side="right")

        # Bottom status bar (pack before expanding body so it is never clipped)
        status = tk.Label(
            self,
            textvariable=self.var_status,
            anchor="w",
            font=("Segoe UI", 9),
            bg="#e2e8f0",
            fg="#1e293b",
            padx=12,
            pady=4,
        )
        status.pack(fill="x", side="bottom")

        body = tk.Frame(self, bg="#f1f5f9")
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # Left sidebar: controls
        sidebar = tk.Frame(body, width=300, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        sidebar.pack(side="left", fill="y", padx=(0, 10))
        sidebar.pack_propagate(False)

        pad = {"padx": 10, "pady": 2}
        tk.Label(sidebar, text="1. Sumber Foto", font=("Segoe UI", 10, "bold"), fg="#1e3a5f", bg="#ffffff").pack(
            anchor="w", padx=10, pady=(6, 2)
        )
        ttk.Button(sidebar, text="Buka Foto dari Komputer...", command=self.open_file).pack(fill="x", **pad)

        if self.dataset_paths:
            names = [p.name for p in self.dataset_paths]
            self.cmb_sample = ttk.Combobox(sidebar, textvariable=self.var_sample, values=names, state="readonly")
            self.cmb_sample.pack(fill="x", padx=10, pady=2)
            self.cmb_sample.bind("<<ComboboxSelected>>", self._on_select_sample)

            nav = tk.Frame(sidebar, bg="#ffffff")
            nav.pack(fill="x", padx=10, pady=(1, 4))
            ttk.Button(nav, text="< Sebelumnya", command=lambda: self._step_sample(-1)).pack(side="left", expand=True, fill="x", padx=(0, 3))
            ttk.Button(nav, text="Berikutnya >", command=lambda: self._step_sample(1)).pack(side="left", expand=True, fill="x", padx=(3, 0))

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=10, pady=4)
        tk.Label(sidebar, text="2. Parameter Pipeline", font=("Segoe UI", 10, "bold"), fg="#1e3a5f", bg="#ffffff").pack(
            anchor="w", padx=10, pady=(1, 2)
        )

        row_f = tk.Frame(sidebar, bg="#ffffff")
        row_f.pack(fill="x", padx=10, pady=2)
        row_f.columnconfigure(0, weight=3)
        row_f.columnconfigure(1, weight=1)
        tk.Label(row_f, text="Filter:", font=("Segoe UI", 9), bg="#ffffff", fg="#334155").grid(row=0, column=0, sticky="w")
        tk.Label(row_f, text="ksize:", font=("Segoe UI", 9), bg="#ffffff", fg="#334155").grid(row=0, column=1, sticky="w", padx=(6, 0))
        cb_blur = ttk.Combobox(row_f, textvariable=self.var_blur, values=list(BLUR_METHODS), state="readonly")
        cb_blur.grid(row=1, column=0, sticky="ew")
        cb_blur.bind("<<ComboboxSelected>>", lambda _e: self._on_param_change())
        cb_k = ttk.Combobox(row_f, textvariable=self.var_ksize, values=["3", "5", "7", "9"], state="readonly", width=5)
        cb_k.grid(row=1, column=1, sticky="ew", padx=(6, 0))
        cb_k.bind("<<ComboboxSelected>>", lambda _e: self._on_param_change())

        row_t = tk.Frame(sidebar, bg="#ffffff")
        row_t.pack(fill="x", padx=10, pady=2)
        row_t.columnconfigure(0, weight=1)
        row_t.columnconfigure(1, weight=2)
        tk.Label(row_t, text="Strategi:", font=("Segoe UI", 9), bg="#ffffff", fg="#334155").grid(row=0, column=0, sticky="w")
        tk.Label(row_t, text="Thresholding:", font=("Segoe UI", 9), bg="#ffffff", fg="#334155").grid(row=0, column=1, sticky="w", padx=(6, 0))
        cb_st = ttk.Combobox(row_t, textvariable=self.var_strategy, values=["both", "canny", "otsu"], state="readonly", width=8)
        cb_st.grid(row=1, column=0, sticky="ew")
        cb_st.bind("<<ComboboxSelected>>", lambda _e: self._on_param_change())
        cb_th = ttk.Combobox(row_t, textvariable=self.var_threshold, values=list(THRESH_METHODS), state="readonly")
        cb_th.grid(row=1, column=1, sticky="ew", padx=(6, 0))
        cb_th.bind("<<ComboboxSelected>>", lambda _e: self._on_param_change())

        c_frame = tk.Frame(sidebar, bg="#ffffff")
        c_frame.pack(fill="x", padx=10, pady=2)
        tk.Label(c_frame, text="Konstanta C (Adaptive):", font=("Segoe UI", 9), bg="#ffffff", fg="#334155").pack(side="left")
        spin_c = ttk.Spinbox(c_frame, from_=2, to=24, textvariable=self.var_C, width=5, command=self._on_param_change)
        spin_c.pack(side="right")

        ttk.Checkbutton(sidebar, text="Aktifkan CLAHE (Lowlight)", variable=self.var_clahe, command=self._on_param_change).pack(
            anchor="w", padx=10, pady=1
        )
        ttk.Checkbutton(sidebar, text="Tampilkan Ground Truth (Merah)", variable=self.var_show_gt, command=self._on_show_gt_change).pack(
            anchor="w", padx=10, pady=1
        )
        ttk.Checkbutton(sidebar, text="Auto-scan saat ganti foto/parameter", variable=self.var_auto_scan).pack(
            anchor="w", padx=10, pady=1
        )

        ttk.Button(sidebar, text="Scan Dokumen", style="Primary.TButton", command=self.run_scan).pack(fill="x", padx=10, pady=(4, 2))
        btn_row = tk.Frame(sidebar, bg="#ffffff")
        btn_row.pack(fill="x", padx=10, pady=(1, 4))
        ttk.Button(btn_row, text="Reset Optimal", command=self.reset_defaults).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(btn_row, text="Simpan Scan...", command=self.save_scan).pack(side="left", expand=True, fill="x", padx=(3, 0))

        # Metrics summary box in sidebar
        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=10, pady=4)
        tk.Label(sidebar, text="3. Metrik Hasil", font=("Segoe UI", 10, "bold"), fg="#1e3a5f", bg="#ffffff").pack(
            anchor="w", padx=10, pady=(0, 2)
        )
        self.lbl_metrics = tk.Label(
            sidebar,
            text="-",
            justify="left",
            anchor="nw",
            font=("Consolas", 9),
            bg="#f8fafc",
            fg="#0f172a",
            relief="solid",
            bd=1,
            padx=8,
            pady=5,
        )
        self.lbl_metrics.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        # Right area: Notebook with 2 tabs
        right = tk.Frame(body, bg="#f1f5f9")
        right.pack(side="left", fill="both", expand=True)

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)

        tab_main = tk.Frame(self.tabs, bg="#f1f5f9", padx=6, pady=6)
        tab_debug = tk.Frame(self.tabs, bg="#f1f5f9", padx=6, pady=6)
        self.tabs.add(tab_main, text="  Hasil Utama (Input -> Warp -> Scan)  ")
        self.tabs.add(tab_debug, text="  Tahap Intermediate (Gray / Edge / Mask)  ")

        # Tab 1: 3 side-by-side panels
        tab_main.columnconfigure((0, 1, 2), weight=1)
        tab_main.rowconfigure(0, weight=1)
        self.pan_detect = self._make_panel(tab_main, "1. Input & Deteksi 4 Sudut", 0, 0)
        self.pan_warped = self._make_panel(tab_main, "2. Koreksi Perspektif (Warped)", 0, 1)
        self.pan_scan = self._make_panel(tab_main, "3. Hasil Scan (Enhanced)", 0, 2)

        # Tab 2: 2x2 debug intermediate views
        tab_debug.columnconfigure((0, 1), weight=1)
        tab_debug.rowconfigure((0, 1), weight=1)
        self.pan_dbg_gray = self._make_panel(tab_debug, "A. Grayscale + Filter", 0, 0)
        self.pan_dbg_edge = self._make_panel(tab_debug, "B. Canny Edges (auto_canny)", 0, 1)
        self.pan_dbg_cmask = self._make_panel(tab_debug, "C. Mask Morfologi Canny (Dilate + Close)", 1, 0)
        self.pan_dbg_omask = self._make_panel(tab_debug, "D. Mask Otsu (Fallback)", 1, 1)

    def _add_combo(self, parent, label, var, values):
        tk.Label(parent, text=label, font=("Segoe UI", 9), bg="#ffffff", fg="#334155").pack(anchor="w", padx=10, pady=(2, 0))
        cb = ttk.Combobox(parent, textvariable=var, values=[str(v) for v in values], state="readonly")
        cb.pack(fill="x", padx=10, pady=(0, 2))
        cb.bind("<<ComboboxSelected>>", lambda _e: self.run_scan())

    def _make_panel(self, parent, title, row, col):
        frame = tk.Frame(parent, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        frame.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)
        tk.Label(frame, text=title, font=("Segoe UI", 10, "bold"), fg="#1e3a5f", bg="#f8fafc", pady=6).pack(fill="x")
        lbl = tk.Label(frame, bg="#ffffff", text="(Belum ada gambar)", fg="#64748b")
        lbl.pack(fill="both", expand=True, padx=6, pady=6)
        return lbl

    def _on_select_sample(self, _event=None):
        name = self.var_sample.get()
        for p in self.dataset_paths:
            if p.name == name:
                self.load_image(p)
                break

    def _step_sample(self, delta: int):
        if not self.dataset_paths:
            return
        idx = 0
        if self.current_path in self.dataset_paths:
            idx = (self.dataset_paths.index(self.current_path) + delta) % len(self.dataset_paths)
        self.load_image(self.dataset_paths[idx])

    def open_file(self):
        path = filedialog.askopenfilename(
            title="Pilih Foto Dokumen",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("All files", "*.*")],
        )
        if path:
            self.load_image(Path(path))

    def load_image(self, path: Path):
        try:
            self.current_img = read_image(path)
        except Exception as exc:
            messagebox.showerror("Gagal membaca gambar", str(exc))
            return
        self.current_path = path
        self.last_result = None
        if hasattr(self, "cmb_sample") and path in self.dataset_paths:
            self.var_sample.set(path.name)
        if self.var_auto_scan.get():
            self.run_scan()
        else:
            self._show_preview_only()

    def _on_param_change(self):
        if self.current_img is None:
            return
        if self.var_auto_scan.get():
            self.run_scan()
        else:
            self.var_status.set(f"{self.current_path.name}  |  Parameter diubah — klik 'Scan Dokumen' untuk memproses ulang.")

    def _on_show_gt_change(self):
        if self.current_img is None:
            return
        if self.last_result is not None:
            self.run_scan()
        else:
            self._show_preview_only()

    def _show_preview_only(self):
        if self.current_img is None or self.current_path is None:
            return
        gt = self.annotations.get(self.current_path.name)
        gt_corners = gt["corners"] if (gt and self.var_show_gt.get()) else None
        vis_input = draw_prediction_vs_gt(self.current_img, None, gt_corners)

        self._photo_refs.clear()
        self._set_panel_image(self.pan_detect, vis_input, 300, 560)
        for p in (self.pan_warped, self.pan_scan, self.pan_dbg_gray, self.pan_dbg_edge, self.pan_dbg_cmask, self.pan_dbg_omask):
            p.config(image="", text="(Klik 'Scan Dokumen' untuk memproses)")

        h, w = self.current_img.shape[:2]
        self.lbl_metrics.config(text="\n".join([
            f"File     : {self.current_path.name}",
            f"Resolusi : {w}x{h}",
            f"Kondisi  : {gt['condition'] if gt else 'custom'}",
            "Status   : Belum dipindai",
        ]))
        self.var_status.set(f"{self.current_path.name} dimuat — atur parameter lalu klik 'Scan Dokumen'.")

    def reset_defaults(self):
        self.var_blur.set("median")
        self.var_ksize.set(5)
        self.var_clahe.set(False)
        self.var_strategy.set("both")
        self.var_threshold.set("adaptive_gaussian")
        self.var_C.set(12)
        self._on_param_change()

    def run_scan(self):
        if self.current_img is None or self.current_path is None:
            return
        cfg = ScanConfig(
            blur=self.var_blur.get(),
            ksize=int(self.var_ksize.get()),
            clahe=bool(self.var_clahe.get()),
            strategy=self.var_strategy.get(),
            threshold=self.var_threshold.get(),
            C=int(self.var_C.get()),
        )
        res = scan_image(self.current_img, cfg)
        self.last_result = res

        gt = self.annotations.get(self.current_path.name)
        gt_corners = gt["corners"] if (gt and self.var_show_gt.get()) else None
        vis_detect = draw_prediction_vs_gt(self.current_img, res.corners, gt_corners)

        self._photo_refs.clear()
        self._set_panel_image(self.pan_detect, vis_detect, 300, 560)
        self._set_panel_image(self.pan_warped, res.warped, 300, 560)
        self._set_panel_image(self.pan_scan, res.enhanced, 300, 560)

        dbg = res.debug or {}
        self._set_panel_image(self.pan_dbg_gray, dbg.get("gray"), 440, 270)
        self._set_panel_image(self.pan_dbg_edge, dbg.get("canny_raw"), 440, 270)
        self._set_panel_image(self.pan_dbg_cmask, dbg.get("canny_mask"), 440, 270)
        self._set_panel_image(self.pan_dbg_omask, dbg.get("otsu_mask"), 440, 270)

        # Update metrics
        h, w = self.current_img.shape[:2]
        lines = [
            f"File     : {self.current_path.name}",
            f"Resolusi : {w}x{h}",
            f"Kondisi  : {gt['condition'] if gt else 'custom'}",
            f"Metode   : {res.method}",
            f"Runtime  : {res.runtime_ms:.1f} ms",
        ]
        if res.detected and gt is not None:
            epx = corner_error(res.corners, gt["corners"])
            epct = normalized_error_pct(epx, self.current_img.shape)
            lines.append(f"Error    : {epx:.1f} px ({epct:.2f}% diag)")
            lines.append(f"Status   : {'SUKSES (<=2%)' if epct <= 2.0 else 'MELENCENG (>2%)'}")
        elif res.detected:
            lines.append("Status   : Terdeteksi")
        else:
            lines.append("Status   : GAGAL DETEKSI")

        if res.detected and res.enhanced is not None:
            shp = sharpness(to_gray(res.enhanced))
            lines.append(f"Sharpness: {shp:.1f}")
            if res.enhanced.ndim == 2:
                lines.append(f"Foregrnd : {foreground_ratio(res.enhanced):.2f}%")

        self.lbl_metrics.config(text="\n".join(lines))
        self.var_status.set(
            f"{self.current_path.name}  |  Metode: {res.method}  |  Runtime: {res.runtime_ms:.1f} ms  |  "
            f"Config: {cfg.blur}(k={cfg.ksize}), {cfg.threshold}(C={cfg.C}), CLAHE={cfg.clahe}"
        )

    def _set_panel_image(self, label: tk.Label, img: np.ndarray | None, max_w: int, max_h: int):
        if img is None:
            label.config(image="", text="(Tidak tersedia / gagal)")
            return
        pil_im = _cv_to_pil(img, max_w, max_h)
        photo = ImageTk.PhotoImage(pil_im)
        self._photo_refs.append(photo)
        label.config(image=photo, text="")

    def save_scan(self):
        if self.last_result is None or not self.last_result.detected or self.last_result.enhanced is None:
            messagebox.showwarning("Belum ada hasil", "Belum ada hasil scan yang bisa disimpan.")
            return
        default_name = f"{self.current_path.stem}_scan.png" if self.current_path else "scan.png"
        out_path = filedialog.asksaveasfilename(
            title="Simpan Hasil Scan",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
        )
        if out_path:
            write_image(out_path, self.last_result.enhanced)
            messagebox.showinfo("Tersimpan", f"Hasil scan berhasil disimpan ke:\n{out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default=None, help="path foto awal yang langsung dimuat")
    args = ap.parse_args()
    app = ScannerApp(initial_image=args.image)
    app.mainloop()


if __name__ == "__main__":
    main()
