# Final Project Computer Vision — P01 Automatic Document Scanner

Kelompok **XX** — ganti nama folder/ini sesuai nomor kelompok.

| Anggota | Peran utama |
|---|---|
| Anggota 1 — _nama_ | Data & anotasi, video demo |
| Anggota 2 — _nama_ | Preprocessing & enhancement (filter, threshold) |
| Anggota 3 — _nama_ | Deteksi sudut & perspective transform |
| Anggota 4 — _nama_ | Evaluasi, `main.py`, tes, laporan & presentasi |

## Pipeline

```
foto -> grayscale + filtering (Gaussian/Median) -> Canny + contour -> 4 sudut (approxPolyDP, fallback minAreaRect / Otsu)
     -> perspective transform -> thresholding (global / Otsu / adaptive) -> hasil scan
```

## Setup di VS Code

1. Buka folder ini: **File > Open Folder**. Install ekstensi yang disarankan (muncul otomatis).
2. Buat virtual environment lalu install dependensi (terminal VS Code):

   ```bash
   python -m venv .venv
   # Windows (PowerShell):  .venv\Scripts\Activate.ps1
   # macOS / Linux:         source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. `Ctrl+Shift+P` > **Python: Select Interpreter** > pilih `.venv`.
4. Tombol **Run and Debug** (F5) sudah menyediakan konfigurasi siap pakai (`.vscode/launch.json`).

## Cara menjalankan

```bash
# 0) Smoke test tanpa dataset asli (30 foto sintetis + ground truth)
python src/make_synthetic.py
python src/main.py --input dataset/synthetic --annotations dataset/synthetic/corners.csv --output results/synthetic

# 1) Taruh >= 30 foto asli di dataset/raw/, lalu beri anotasi 4 sudut (GUI, jalankan di komputer lokal)
python src/annotate.py            # klik 4 sudut; tekan c untuk ganti label kondisi (normal/skew/lowlight/clutter)

# 2) Jalankan scanner pada dataset asli
python src/main.py                # opsi: --blur median --ksize 5 --threshold adaptive_gaussian --clahe

# 3) Eksperimen wajib
python src/experiments.py --exp all

# 4) Tes
pytest
```

Keluaran: `results/metrics.csv` (per gambar), `results/metrics_summary.csv` (total + per kondisi),
`results/images/{corners,warped,scan,panels}/`, `results/experiment_*.csv`, `results/images/exp_*.png`.

## Format anotasi (`dataset/annotations/corners.csv`)

```
filename,x1,y1,x2,y2,x3,y3,x4,y4,condition
foto_01.jpg,120.0,80.5,900.0,95.0,930.5,1200.0,100.0,1180.0,normal
```
Koordinat piksel pada resolusi asli. Urutan sudut tidak penting (diurutkan otomatis). `condition` bebas,
disarankan: `normal`, `skew`, `lowlight`, `clutter` — dipakai untuk ringkasan per kondisi.

## Pemetaan ke ketentuan tugas

| Ketentuan | Di mana |
|---|---|
| >= 30 foto, variasi latar/sudut/cahaya | `dataset/raw/` (**harus diambil sendiri**) |
| Gaussian vs median | `experiments.py --exp filter` (bersih vs derau salt & pepper, ksize 3/5/9) |
| Global vs adaptive threshold | `experiments.py --exp threshold` (+ panel visual dan metrik OCR bila Tesseract terpasang) |
| Sudut miring | label `skew` di anotasi, lihat `metrics_summary.csv` |
| Cahaya rendah | `experiments.py --exp lowlight` (gambar digelapkan bertahap, dengan/tanpa CLAHE) |
| Corner error, success rate, runtime | `metrics.csv` / `metrics_summary.csv`; sukses = corner error <= 2% diagonal (`--tol`) |
| Sebelum/sesudah, visualisasi corner | `results/images/panels/` |

## Alur kerja Git & GitHub (4 orang)

**Pemilik repo** (satu orang):

```bash
git init
git add .
git commit -m "Initial commit: scaffold P01"
git branch -M main
git remote add origin https://github.com/<username>/<nama-repo>.git
git push -u origin main
```
Lalu di GitHub: **Settings > Collaborators > Add people**, tambahkan 3 anggota lain. Mereka harus menerima undangan (via email/notifikasi) sebelum bisa push.

**Anggota lain:** `git clone <url>` lalu bekerja di branch masing-masing:

```bash
git checkout -b feat/<nama>-<topik>     # contoh: feat/budi-annotasi
git add <file>; git commit -m "pesan jelas"
git push -u origin feat/<nama>-<topik>  # lalu buka Pull Request di GitHub
```

Aturan singkat: jangan push langsung ke `main`; PR di-review minimal 1 orang; `git pull` sebelum mulai kerja;
satu orang satu area file agar tidak bentrok. Opsional: **Settings > Branches** untuk mewajibkan review pada `main`.
Berkas > 100 MB (mis. `demo.mp4`) ditolak GitHub: pakai Git LFS atau tautan Drive.

## Catatan penting

- Data sintetis hanya untuk menguji kode dan **bukan pengganti dataset asli**; hasilnya tidak boleh dilaporkan sebagai hasil eksperimen. Pada data sintetis, deteksi memang mudah (kontras tinggi).
- Corner error kecil yang konsisten (beberapa piksel) wajar: dilasi tepi pada deteksi membuat kontur sedikit lebih besar dari sudut sebenarnya. Bahas ini di laporan.
- Jangan menyimpulkan metode "terbaik" dari satu skenario: laporkan juga kegagalan dan alasannya (latar mirip warna kertas, dokumen terpotong, bayangan kuat), sesuai prinsip tugas.
