# Sub-Bab Metodologi, Implementasi & Analisis Kegagalan: Deteksi Sudut dan Transformasi Perspektif (Anggota 3)

> Berkas kode terkait: [`src/scanner/detect.py`](../src/scanner/detect.py), [`src/scanner/transform.py`](../src/scanner/transform.py), dan [`src/scanner/utils.py`](../src/scanner/utils.py).

---

## 1. Metodologi Deteksi Sudut dan Transformasi Perspektif

Tahap deteksi sudut dan transformasi perspektif bertugas menemukan empat titik sudut terluar dokumen dari citra hasil *preprocessing*, lalu memetakan bidang miring tersebut menjadi citra persegi panjang tegak lurus (*fronto-parallel*).

```text
Citra BGR -> Resize (max_dim=800) -> Grayscale + Filter
  ├─ Jalur 1 (Canny) : auto_canny -> Dilasi (1x) + Closing (1x) -> Kontur -> Filter Area & Solidity -> approxPolyDP (4 titik)
  └─ Jalur 2 (Otsu)  : Threshold Otsu -> Closing 7x7 (2x)      -> Kontur -> Filter Area & Solidity -> approxPolyDP (4 titik)
  -> Fallback bila 4 titik gagal: minAreaRect
  -> Kembalikan ke skala asli (quad / scale) -> order_points (TL, TR, BR, BL) -> four_point_transform -> Citra Warped
```

### 1.1 Reduksi Skala dan Pemetaan Koordinat (`utils.py`, `detect.py`)

Foto beresolusi tinggi (pada dataset ini $2268 \times 4032$ piksel) terlebih dahulu diperkecil menggunakan `resize_max_dim(img, max_dim=800)` dengan interpolasi `INTER_AREA` agar sisi terpanjang maksimal $800$ piksel:

$$s = \min\left(1{,}0,\ \frac{800}{\max(H, W)}\right)$$

Pada citra $2268 \times 4032$, faktor skala bernilai $s = 800 / 4032 \approx 0{,}1984$ (ukuran kerja $450 \times 800$), sehingga **1 piksel pada skala deteksi setara dengan $\approx 5{,}04$ piksel pada citra asli**. Proses ini mempercepat deteksi tepi dan pencarian kontur sekaligus meredam tekstur mikro permukaan meja, lalu hasil koordinat sudut dikembalikan ke skala asli melalui pembagian `quad / scale`.

### 1.2 Deteksi Tepi `auto_canny` dan Morfologi (`detect.py`)

Ambang atas dan bawah pada Canny dihitung secara otomatis dari nilai *median* intensitas citra keabuan $v = \operatorname{median}(I_{\text{gray}})$ dengan parameter $\sigma = 0{,}33$:

$$T_{\text{lo}} = \max\Big(T_{\text{min,lo}},\ \lfloor (1 - \sigma)\,v \rfloor\Big), \qquad T_{\text{hi}} = \max\Big(T_{\text{min,hi}},\ \min\big(255,\ \lfloor (1 + \sigma)\,v \rfloor\big)\Big)$$

Pada implementasi yang disempurnakan, ditambahkan batas bawah (*noise floor*) $T_{\text{min,lo}} = 10$ dan $T_{\text{min,hi}} = 30$. Tanpa batas bawah ini, citra yang sangat gelap ($v \le 10$) menghasilkan ambang Canny amat kecil (misalnya $T_{\text{lo}} = 2, T_{\text{hi}} = 5$) sehingga derau sensor memicu tepi palsu di seluruh latar belakang.

Untuk menutup celah kecil pada garis tepi dokumen sebelum pencarian kontur, peta tepi Canny diproses dengan kernel persegi $3 \times 3$:
1. **Dilasi (`dilate`, `iterations=1`)**: menebalkan garis tepi agar segmen tepi yang terputus 1–2 piksel saling tersambung.
2. **Morphological Closing (`MORPH_CLOSE`, `iterations=1`)**: menutup celah sempit sisa dilasi tanpa memperlebar kontur secara berlebihan.

### 1.3 Seleksi Kontur, `approxPolyDP`, dan Strategi Fallback (`detect.py`)

Kontur diekstrak dengan `cv2.findContours(..., cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)` dan diambil 10 kontur berluas terbesar. Kandidat poligon dokumen disaring menggunakan tiga kriteria:

1. **Batas luas minimum dan maksimum:** $\text{area}(C) \ge 0{,}15 \cdot A_{\text{img}}$ (`min_area_ratio=0.15`) untuk menyingkirkan kontur objek teks/ilustrasi di dalam halaman, serta $\text{area}(\text{hull}(C)) \le 0{,}96 \cdot A_{\text{img}}$ agar kontur bingkai tepi gambar tidak dipilih.
2. **Solidity kontur (`min_solidity=0.80`):**
   $$\text{solidity}(C) = \frac{\text{area}(C)}{\text{area}(\text{convexHull}(C))} \ge 0{,}80$$
   Halaman dokumen datar merupakan bentuk konveks ($\text{solidity} \approx 0{,}98\text{–}0{,}99$ pada seluruh dataset asli). Pemeriksaan ini mencegah kontur latar berantakan (*clutter*) atau derau berbentuk cekung yang membesar drastis saat dikenai `convexHull`.
3. **Aproksimasi poligon (`approxPolyDP`):** Diterapkan bertahap pada `convexHull(c)` untuk $\varepsilon \in \{0{,}02; 0{,}03; 0{,}04; 0{,}05; 0{,}06\}$ terhadap keliling kontur hingga ditemukan tepat 4 titik sudut.

Pipeline menggunakan strategi **berjenjang (`strategy="both"`)**:
- Prioritas 1: **`canny-quad`** (paling tahan terhadap latar bertekstur/meja kayu).
- Prioritas 2: **`otsu-quad`** (thresholding Otsu + `MORPH_CLOSE` $7 \times 7$ sebanyak 2 iterasi; bertindak sebagai penyelamat bila tepi Canny terputus).
- Prioritas 3 & 4: **`canny-minrect`** lalu **`otsu-minrect`** (`cv2.minAreaRect` pada kontur valid terbesar dengan `min_solidity=0.50`) jika aproksimasi 4 titik tetap gagal.

### 1.4 Pengurutan Sudut (`utils.py`) dan Transformasi Perspektif (`transform.py`)

Empat titik hasil deteksi diurutkan secara konsisten menjadi `[TL, TR, BR, BL]` oleh `order_points()`:
1. Mengurutkan titik searah jarum jam berdasarkan sudut polar $\theta_i = \operatorname{atan2}(y_i - \bar{y},\ x_i - \bar{x})$ terhadap sentroid, sehingga urutan titik dijamin tidak pernah menyilang (*self-intersecting*).
2. Menentukan titik awal `TL` berdasarkan jumlah koordinat ternormalisasi minimum:
   $$\text{TL} = \arg\min_i \left(\frac{x_i - x_{\min}}{\max(\Delta x, 1)} + \frac{y_i - y_{\min}}{\max(\Delta y, 1)}\right)$$
   Normalisasi rentang $\Delta x, \Delta y$ mencegah sudut `BL` terpilih keliru sebagai `TL` pada dokumen lebar yang sangat miring.

Selanjutnya, `four_point_transform()` menghitung dimensi kanvas tujuan dari sisi berhadapan terpanjang:

$$W_{\text{dst}} = \max\big(\|\mathbf{p}_{\text{BR}} - \mathbf{p}_{\text{BL}}\|_2,\ \|\mathbf{p}_{\text{TR}} - \mathbf{p}_{\text{TL}}\|_2\big), \quad H_{\text{dst}} = \max\big(\|\mathbf{p}_{\text{TR}} - \mathbf{p}_{\text{BR}}\|_2,\ \|\mathbf{p}_{\text{TL}} - \mathbf{p}_{\text{BL}}\|_2\big)$$

Matriks homografi $M \in \mathbb{R}^{3 \times 3}$ dihitung dengan `cv2.getPerspectiveTransform` untuk memetakan `[TL, TR, BR, BL]` ke `[(0,0), (W-1,0), (W-1,H-1), (0,H-1)]`, kemudian diterapkan via `cv2.warpPerspective` menggunakan interpolasi `INTER_CUBIC` dan `borderMode=cv2.BORDER_REPLICATE` (agar sudut fallback yang sedikit keluar bingkai tidak menghasilkan blok hitam buatan pada tahap thresholding).

---

## 2. Eksperimen, Penyempurnaan, dan Analisis Kondisi

Seluruh pengujian dijalankan pada **30 foto dokumen asli** (`dataset/raw/`, resolusi $2268 \times 4032$ piksel, diagonal $4626{,}0$ piksel) yang mencakup kondisi `normal` (10 foto), `skew` (10 foto), dan `lowlight` (10 foto), serta uji stres pada kasus kegagalan terarah.

### 2.1 Ablasi Strategi Deteksi (`canny` vs `otsu` vs `both`)

Pengujian ablasi dengan konfigurasi `blur="median"`, `ksize=5` pada 30 foto asli dirangkum pada Tabel 1.

| Strategi | Metode Terpilih | Detection Rate (%) | Success Rate (%) | Mean Error (px) | Median Error (px) |
|---|---|---:|---:|---:|---:|
| `canny` saja | `canny-quad`: 29, `failed`: 1 | 96,67% (29/30) | 96,67% | 9,91 | 9,15 |
| `otsu` saja | `otsu-quad`: 25, `otsu-minrect`: 5 | 100,00% (30/30) | 53,33% (16/30) | 313,07 | 49,00 |
| **`both` (gabungan)** | **`canny-quad`: 29, `otsu-quad`: 1** | **100,00% (30/30)** | **100,00% (30/30)** | **9,86** | **8,98** |

**Analisis:**
- **Mengapa `otsu` tunggal hanya mencapai 53,33%:** Pada banyak foto dengan meja kayu terang/berpola atau latar ruangan yang kompleks (seperti `IMG_4350`, `IMG_4356`, `IMG_4363`, `IMG_4381`), area terang pada latar atau permukaan kayu ikut melewati ambang Otsu dan menyatu dengan kertas, menyebabkan error hingga $> 1000$ piksel dan 5 gambar jatuh ke `otsu-minrect`.
- **Mengapa `canny` tunggal gagal pada `IMG_4382.JPG.jpeg`:** Pada kondisi gelap `IMG_4382` (mean intensitas $74{,}6$), salah satu sisi kertas yang berbatasan dengan kayu gelap memiliki celah pada peta tepi Canny sehingga kontur luar dokumen tidak menutup sempurna. Kontur tertutup terbesar yang tersisa hanyalah bingkai ilustrasi di dalam halaman dengan luas **11,6%** ($41.700$ dari $360.000$ piksel). Berkat `min_area_ratio = 0.15` (15%), kontur palsu tersebut ditolak, sehingga sistem beralih ke jalur cadangan **`otsu-quad`** yang berhasil mendeteksi batas kertas penuh dengan error hanya **8,15 px** (**0,18% diagonal**).

### 2.2 Perbandingan Sebelum vs Sesudah Penyempurnaan (`detect.py`)

Penyempurnaan pada `detect.py` (pengurangan `dilate` dari 2 menjadi 1 iterasi dan `MORPH_CLOSE` dari 2 menjadi 1 iterasi, batas bawah `auto_canny` `min_lo=10, min_hi=30`, filter `min_solidity=0.80`, dan `max_area=0.96`) dievaluasi pada 30 foto asli dengan konfigurasi terpilih (`median`, `ksize=5`, `adaptive_gaussian`) pada Tabel 2.

| Kondisi | Jumlah | Mean Error Sebelum (px) | Mean Error Sesudah (px) | Median Error Sesudah (px) | Mean Error (% diag) | Success Rate (%) |
|---|---:|---:|---:|---:|---:|---:|
| **ALL** | 30 | 12,58 | **9,86** | **8,98** | **0,21%** | **100,00%** |
| `lowlight` | 10 | 11,83 | **9,30** | 8,38 | 0,20% | 100,00% |
| `normal` | 10 | 12,07 | **9,19** | 8,64 | 0,20% | 100,00% |
| `skew` | 10 | 13,83 | **11,08** | 10,90 | 0,24% | 100,00% |

Pada 30 foto asli, penyempurnaan menurunkan rata-rata *corner error* sebesar **21,6%** (dari **12,58 px** menjadi **9,86 px**, rentang **4,32–16,17 px**), dan pada 30 citra uji sintetis menurunkan error dari **3,65 px** menjadi **1,67 px** tanpa mengorbankan *detection rate* maupun *success rate* (tetap **100%**).

### 2.3 Pengujian Pencahayaan Rendah (`--exp lowlight`)

Tabel 3 membandingkan performa sebelum dan sesudah penyempurnaan `detect.py` pada simulasi penggelapan bertahap (`--exp lowlight`, `results/experiment_lowlight.csv`, grafik pada `results/images/exp_lowlight.png`, `ScanConfig` default `blur="gaussian"`, `ksize=5`, derau sensor $\sigma = 6{,}0$).

| Faktor Kecerahan | `CLAHE` | Success Sebelum (%) | Mean Error Sebelum (px) | Success Sesudah (%) | Mean Error Sesudah (px) | Mean Runtime (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 1,00 (asli) | `False` | 100,00 | 14,02 | **100,00** | **9,69** | 90,97 |
| 1,00 (asli) | `True` | 76,67 *(96,67 setelah tuning CLAHE)* | 172,49 *(60,52)* | **100,00** | **10,54** | 93,34 |
| 0,60 | `False` | 100,00 | 14,05 | **100,00** | **9,70** | 90,28 |
| 0,60 | `True` | 86,67 | 106,90 | **100,00** | **10,59** | 95,05 |
| 0,40 | `False` | 100,00 | 14,12 | **100,00** | **9,86** | 90,93 |
| 0,40 | `True` | 93,33 | 64,21 | **100,00** | **10,30** | 90,92 |
| 0,25 | `False` | 100,00 | 14,50 | **100,00** | **9,83** | 93,69 |
| 0,25 | `True` | 96,67 | 62,97 | **100,00** | **10,13** | 82,85 |
| 0,15 | `False` | 96,67 | 49,86 | **100,00** | **9,93** | 85,16 |
| 0,15 | `True` | 96,67 | 60,55 | **100,00** | **10,32** | 78,85 |
| 0,10 | `False` | 96,67 | 51,64 | **100,00** | **9,93** | 84,77 |
| 0,10 | `True` | 96,67 | 59,55 | **100,00** | **9,81** | 82,86 |

*(Catatan: Kolom "Sebelum" untuk nilai 76,67–96,67% berasal dari `results/experiment_lowlight.csv` awal; pengujian ulang setelah `clip_limit=1.0` tetap menyisakan kegagalan pada `IMG_4381` saat `CLAHE=True` dan `IMG_4344` pada faktor `0.10–0.15` sebelum `detect.py` diperbarui).*

**Dua akar kegagalan yang berhasil diperbaiki pada `detect.py`:**
1. **Ledakan derau pada `brightness=0.10–0.15` (`IMG_4344.JPG.jpeg`):** Sebelum perbaikan, pada faktor gelap ekstrem nilai median intensitas turun ke $v = 4{,}0$, sehingga `auto_canny` menghitung ambang $(2, 5)$ di bawah tingkat derau sensor ($\sigma = 6{,}0$). Hal ini memicu kontur derau raksasa seluas **72,4%** (`hull=97,1%`, `solidity=0,75`) dengan error **1088,1 px**. Penambahan batas bawah `min_lo=10, min_hi=30` dan filter `solidity >= 0.80` memulihkan `IMG_4344` ke error normal ($\approx 9\text{–}10$ px).
2. **Kontur clutter cekung saat `CLAHE=True` (`IMG_4381.JPG.jpeg`):** Saat CLAHE diaktifkan pada foto dengan latar meja/laptop berantakan (`IMG_4381`), tepi papan kayu dan laptop ikut menguat membentuk kontur gabungan seluas **24,7%** dengan `solidity = 0,60`, sedikit lebih besar daripada kontur dokumen sebenarnya (**22,6%**, `solidity = 0,99`). Sebelumnya `convexHull` mengubah kontur `24,7%` tersebut menjadi poligon 41,3% (`err = 1391,3 px`). Dengan syarat `min_solidity = 0.80`, kontur clutter dilewati dan kontur dokumen `22,6%` langsung terpilih.

### 2.4 Analisis Kondisi `skew` dan `clutter`

- **Kondisi `skew` (10 foto):** Rata-rata error sudut pada kondisi `skew` (**11,08 px**) sedikit lebih tinggi dibanding `normal` (**9,19 px**) dan `lowlight` (**9,30 px**). Semakin miring sudut pengambilan kamera, *perspective foreshortening* memperkecil luas dokumen di citra—pada dataset ini luas *ground truth* terkecil tercatat pada `IMG_4381` (**21,58%**) dan `IMG_4368` (**21,95%**). Nilai `min_area_ratio = 0.15` terbukti krusial: cukup rendah untuk tetap menerima dokumen miring berukuran ~21%, namun cukup tinggi untuk menolak kontur isi halaman (seperti kotak 11,6% pada `IMG_4382`). Selain itu, pada sudut miring ekstrem, metode panjang sisi maksimum pada `four_point_transform()` cenderung meregangkan sisi yang terkompresi perspektif tanpa memulihkan rasio aspek fisik asli kertas (mis. A4 $1:\sqrt{2}$) secara eksplisit.
- **Kondisi `clutter`:** Meskipun pada anotasi tidak dipisahkan label `clutter` tersendiri, beberapa foto (seperti `IMG_4381` dan `IMG_4382`) memuat latar laptop, tangan, dan kain berpola di belakang papan kayu. Selama tepi kertas masih terpisah dari objek latar oleh tepi papan atau celah gelap, kombinasi `canny-quad` dan filter `solidity >= 0.80` mampu memisahkan dokumen. Namun, jika objek terang di latar menyentuh langsung batas kertas, kontur keduanya dapat bergabung (dibahas pada Sub-bab 3).

---

## 3. Analisis Kegagalan dan Keterbatasan

### 3.1 Mengapa Tetap Terjadi *Corner Error* Beberapa Piksel Akibat Dilasi Tepi?

Meskipun seluruh 30 foto asli berhasil dipindai dengan error rata-rata hanya **0,21%** diagonal, secara sistematis poligon prediksi (garis hijau pada panel `results/images/corners/`) berada sedikit **di luar** batas kertas asli (garis merah):

1. **Pergeseran ke luar akibat ketebalan pita tepi:** `auto_canny` menandai piksel tepat di sepanjang gradien batas kertas–meja. Saat `cv2.dilate` ($3 \times 3$, 1 iterasi) diterapkan untuk menyambung celah tepi, garis tepi melebar $\pm 1$ piksel ke sisi dalam maupun sisi luar. Ketika `cv2.findContours` mengekstrak kontur terluar (berluas terbesar) dan `convexHull` membungkusnya, titik sudut terdorong ke luar sebesar $\approx 1{,}5\text{–}2$ piksel pada skala deteksi ($800$ px).
2. **Penggandaan skala saat proyeksi balik:** Karena koordinat dikalikan $1/s \approx 5{,}04$ untuk kembali ke resolusi $2268 \times 4032$, pergeseran $1{,}8$ piksel pada skala kecil otomatis menjadi **$1{,}8 \times 5{,}04 \approx 9{,}1$ piksel** pada citra asli (mendekati median error empiris **8,98 px**). Inilah sebabnya di pinggir citra *warped* sering tersisa garis tipis meja kayu, yang pada tahap binerisasi muncul sebagai bingkai tipis di tepi hasil scan. Penurunan iterasi dilasi dari 2 ke 1 berhasil menekan bias ini dari **12,58 px** menjadi **9,86 px**, tetapi tidak dapat dihilangkan hingga nol selama batas diperoleh dari kontur luar tepi yang didilasi.

### 3.2 Contoh Kasus Gagal yang Dikumpulkan (`results/images/failure_cases/`)

Untuk menguji batas ketangguhan algoritma di luar 30 foto standar, empat skenario kegagalan sintetis terkontrol disusun dan diuji pada pipeline final (`median`, `ksize=5`, `both`). Ringkasan hasil ditunjukkan pada Tabel 4.

| Skenario Kasus Gagal | Berkas Visual | Metode Terpilih | Corner Error | Penyebab Kegagalan |
|---|---|---|---:|---|
| **1. Latar mirip kertas + gradien cahaya** | [`fail_01_latar_mirip_kertas.jpg`](../results/images/failure_cases/fail_01_latar_mirip_kertas.jpg) | `otsu-quad` | **159,3 px** (10,62% diag) | Kontras tepi kertas–meja terlalu lemah untuk `auto_canny`; fallback Otsu menggabungkan sisi meja terang ke dalam area kertas. |
| **2. Bayangan kuat diagonal** | [`fail_02_bayangan_kuat.jpg`](../results/images/failure_cases/fail_02_bayangan_kuat.jpg) | `canny-quad` | **86,7 px** (5,78% diag) | Gradien tepi bayangan tajam di dalam halaman jauh lebih kuat daripada tepi luar kertas yang gelap, sehingga kontur mengikuti garis bayangan. |
| **3. Sudut terpotong keluar bingkai** | [`fail_03_sudut_terpotong.jpg`](../results/images/failure_cases/fail_03_sudut_terpotong.jpg) | `otsu-quad` | **30,2 px** (2,01% diag) | Sudut kanan-bawah berada di luar bingkai kamera: loop Canny terbuka dan poligon terpotong menjadi segi-5, sehingga `otsu-quad` memotong sudut di tepi gambar. |
| **4. Clutter ekstrem menempel batas** | [`fail_04_clutter_ekstrem.jpg`](../results/images/failure_cases/fail_04_clutter_ekstrem.jpg) | `canny-quad` | **221,2 px** (14,75% diag) | Objek persegi terang di latar bersinggungan dengan tepi kertas, menyatukan kontur keduanya menjadi satu poligon besar dengan `solidity >= 0.80`. |

### 3.3 Keterbatasan dan Rekomendasi Pengembangan

1. **Asumsi kontras tepi dan latar seragam:** Canny mengasumsikan gradien terkuat adalah batas kertas (gagal pada bayangan keras dan latar sewarna kertas), sedangkan fallback `otsu` mengasumsikan dokumen lebih terang daripada seluruh latar (*bimodal*).
2. **Asumsi 4 sudut utuh di dalam bingkai:** `approxPolyDP` menuntut tepat 4 verteks tertutup; dokumen yang terlipat, melengkung, atau salah satu sudutnya keluar bingkai tidak dapat direkonstruksi ke titik sudut virtualnya.
3. **Arah pengembangan:** (a) Menggunakan **Hough Line Transform** pada segmen tepi untuk menghitung perpotongan 4 garis lurus sehingga presisi sub-piksel meningkat sekaligus mampu mengekstrapolasi sudut terpotong; (b) mengganti deteksi berbasis tepi klasik dengan segmentasi semantik ringan (mis. U-Net/MobileNet) bila aplikasi harus menangani latar putih atau bayangan ekstrem.
