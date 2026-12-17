# Final Project Computer Vision: P01 Automatic Document Scanner

Mata Kuliah: **Computer Vision**

| Anggota | NIM | Peran utama |
|---|---|---|
| **Dwiky Jerryan Koryanto Muhammad** (Ketua) | 2401401 | Integrasi, evaluasi, `main.py`, pembuatan GUI aplikasi tes & laporan |
| **Muhammad Rifa Ardhan** | 2400920 | Data & anotasi, video demo |
| **Rafi Ahmad Habibi** | 2409956 | Preprocessing & enhancement (filter, threshold) |
| **Adrian Satria Rahardjo** | 2404300 | Deteksi sudut & perspective transform |

## Pipeline

```
foto -> grayscale + filtering (Gaussian/Median) -> Canny + contour -> 4 sudut (approxPolyDP, fallback minAreaRect / Otsu)
     -> perspective transform -> thresholding (global / Otsu / adaptive) -> hasil scan
```

## Cara menjalankan

```bash
# 0) Smoke test tanpa dataset asli (30 foto sintetis + ground truth)
python src/make_synthetic.py
python src/main.py --input dataset/synthetic --annotations dataset/synthetic/corners.csv --output results/synthetic

# 1) Taruh >= 30 foto asli di dataset/raw/, lalu beri anotasi 4 sudut (GUI, jalankan di komputer lokal)
python src/annotate.py            # klik 4 sudut; tekan c untuk ganti label kondisi (normal/skew/lowlight/clutter)

# 2) Jalankan aplikasi GUI interaktif (untuk demo & uji coba per foto)
python src/main.py --gui          # atau: python src/app.py

# 3) Jalankan scanner batch pada dataset asli
python src/main.py                # default: --blur median --ksize 5 --threshold adaptive_gaussian

# 4) Eksperimen wajib
python src/experiments.py --exp all

# 5) Tes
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
disarankan: `normal`, `skew`, `lowlight`, `clutter`, dipakai untuk ringkasan per kondisi.

## Catatan

- Data sintetis hanya untuk menguji kode dan **bukan pengganti dataset asli**; hasilnya tidak dilaporkan sebagai hasil eksperimen. Pada data sintetis, deteksi memang mudah (kontras tinggi).
- Corner error kecil yang konsisten (beberapa piksel) wajar: dilasi tepi pada deteksi membuat kontur sedikit lebih besar dari sudut sebenarnya.
