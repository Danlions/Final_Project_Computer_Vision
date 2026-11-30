# Sub-Bab Metodologi & Eksperimen: Preprocessing dan Enhancement (Anggota 2)

> Berkas kode terkait: [`src/scanner/preprocess.py`](../src/scanner/preprocess.py) dan [`src/scanner/enhance.py`](../src/scanner/enhance.py).

---

## 1. Metodologi Preprocessing dan Enhancement

Tahap *preprocessing* dan *enhancement* berperan pada dua titik krusial dalam pipeline pemindai dokumen otomatis: (1) menyiapkan citra masukan agar batas dokumen terdeteksi akurat oleh Canny dan kontur pada tahap awal, serta (2) meningkatkan kontras dan keterbacaan teks pada citra dokumen setelah koreksi perspektif (*perspective warp*).

```text
Citra BGR -> Grayscale -> [Opsional CLAHE] -> Filtering (Median/Gaussian) -> (Deteksi Batas & Warp)
          -> Gaussian 3x3 -> Thresholding (Global / Otsu / Adaptive Mean / Adaptive Gaussian) -> Hasil Scan
```

### 1.1 Konversi Grayscale dan CLAHE Kondisional (`preprocess.py`)

Citra masukan RGB/BGR dikonversi menjadi citra keabuan (*grayscale*) untuk menyederhanakan pemrosesan tepi menjadi satu kanal intensitas:

$$I_{\text{gray}} = 0{,}299\,R + 0{,}587\,G + 0{,}114\,B$$

Untuk kondisi pencahayaan sangat rendah, diterapkan **Contrast Limited Adaptive Histogram Equalization (CLAHE)** sebelum *filtering*. Berbeda dengan ekualisasi histogram global, CLAHE membagi citra menjadi blok lokal (*tile grid* $8 \times 8$) dan meratakan distribusi histogram pada masing-masing blok dengan batas penguatan (*clip limit*, disetel ke `1.0`) agar derau di area seragam tidak ikut menguat secara berlebihan. Selain mode eksplisit (`clahe=True/False`), modul juga mendukung mode `"auto"` yang hanya mengaktifkan CLAHE ketika rata-rata intensitas grayscale berada di bawah ambang gelap (`gray.mean() < 70.0`).

### 1.2 Spatial Filtering (`preprocess.py`)

Sebelum deteksi tepi Canny, derau frekuensi tinggi perlu diredam agar tidak memicu tepi palsu. Dua filter spasial utama yang dibandingkan adalah:

1. **Gaussian Filtering:** Melakukan konvolusi citra dengan kernel Gaussian $k \times k$ berbobot simetris:

   $$G(x, y) = \frac{1}{2\pi\sigma^2} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$$

   dengan $\sigma$ dihitung otomatis dari ukuran kernel $k$. Filter ini efektif meredam derau Gaussian (*additive white noise*), tetapi cenderung menghaluskan tepi tajam kertas apabila $k$ terlalu besar.

2. **Median Filtering:** Mengganti nilai piksel pusat dengan nilai tengah dari jendela ketetanggaan $W_{k \times k}(x, y)$:

   $$I_{\text{med}}(x, y) = \operatorname{median}_{(i, j) \in W_{k \times k}(x, y)} I(i, j)$$

   Karena bersifat non-linear, median filter sangat efektif menghilangkan derau impuls (*salt & pepper*) sekaligus mempertahankan ketajaman tepi (*edge-preserving*) batas dokumen.

### 1.3 Image Enhancement / Thresholding (`enhance.py`)

Setelah dokumen mengalami transformasi perspektif (*warped*), citra dihaluskan ringan menggunakan Gaussian $3 \times 3$, lalu dibinerisasi untuk memisahkan teks gelap dari latar kertas putih:

1. **Global Thresholding:** Menggunakan satu nilai ambang tetap $T = 127$ untuk seluruh piksel:

   $$B(x, y) = \begin{cases} 255, & I(x, y) > T \\ 0, & I(x, y) \le T \end{cases}$$

2. **Otsu's Thresholding:** Menentukan ambang global optimal $T^*$ secara otomatis dari histogram citra dengan memaksimalkan variansi antar-kelas (*between-class variance*):

   $$\sigma_B^2(T) = \omega_0(T)\,\omega_1(T)\,\left[\mu_0(T) - \mu_1(T)\right]^2$$

   di mana $\omega_0, \omega_1$ adalah probabilitas kelas latar/teks dan $\mu_0, \mu_1$ adalah rata-rata intensitas masing-masing kelas.

3. **Adaptive Thresholding (Mean & Gaussian):** Menghitung nilai ambang lokal $T(x, y)$ untuk tiap piksel berdasarkan jendela tetangga berukuran $b \times b$ dikurangi konstanta $C$:

   $$T(x, y) = \mu_W(x, y) - C$$

   Pada **Adaptive Mean**, $\mu_W(x, y)$ merupakan rata-rata aritmetika seragam dalam jendela $b \times b$; pada **Adaptive Gaussian**, $\mu_W(x, y)$ merupakan rata-rata berbobot Gaussian sehingga piksel yang lebih dekat ke pusat memiliki bobot lebih besar. Ukuran blok dihitung adaptif terhadap dimensi citra *warped*:

   $$b = \max\left(15, \left\lfloor \frac{\min(H, W)}{30} \right\rfloor\right) \quad (\text{dibulatkan ke bilangan ganjil})$$

   Pada dataset uji, rumus ini menghasilkan $b \in [45, 67]$ piksel (rata-rata $56{,}3$). Nilai $C$ disetel dari bawaan $10$ menjadi **$12$** melalui eksperimen penyetelan parameter.

---

## 2. Desain Eksperimen dan Metrik Evaluasi

Eksperimen dilakukan pada **30 foto dokumen asli** (`dataset/raw/`, resolusi $2268 \times 4032$ piksel) yang dilengkapi anotasi *ground truth* empat sudut (`dataset/annotations/corners.csv`) dalam tiga kondisi: `normal` (10 foto), `skew` (10 foto), dan `lowlight` (10 foto).

Tiga rangkaian eksperimen dijalankan melalui `src/experiments.py`:
1. **Eksperimen Filtering (`--exp filter`):** Membandingkan `gaussian` vs `median` pada variasi ukuran kernel $k \in \{3, 5, 9\}$ untuk kondisi citra **bersih** dan citra yang diberi derau buatan **salt & pepper 2%**.
2. **Eksperimen Thresholding (`--exp threshold`):** Membandingkan `global` ($T=127$), `otsu`, `adaptive_mean`, dan `adaptive_gaussian` pada hasil *warped* seluruh foto yang terdeteksi.
3. **Eksperimen Pencahayaan Rendah (`--exp lowlight`):** Menggelapkan seluruh dataset secara bertahap dengan faktor kecerahan $\{1{,}0;\ 0{,}6;\ 0{,}4;\ 0{,}25;\ 0{,}15;\ 0{,}1\}$ ditambah derau sensor ($\sigma = 6{,}0$), lalu membandingkan `CLAHE=False` vs `CLAHE=True`.

**Metrik yang digunakan:**
- **Detection Rate (%):** Persentase foto yang kontur 4 sudutnya berhasil ditemukan.
- **Success Rate (%):** Persentase foto dengan *normalized corner error* $\le 2\%$ dari panjang diagonal citra.
- **Mean Corner Error (px):** Rata-rata jarak Euclidean antara 4 sudut prediksi dan *ground truth*.
- **Mean Runtime (ms):** Rata-rata waktu pemrosesan per citra (di luar I/O berkas).
- **Foreground Ratio (`foreground_%`):** Persentase piksel gelap ($< 128$) pada citra biner. Pada halaman teks normal nilainya berkisar $3\text{–}20\%$; nilai terlalu tinggi mengindikasikan bayangan ikut terklasifikasi sebagai teks.
- **Sharpness:** Variansi Laplacian $\operatorname{Var}(\nabla^2 I)$ sebagai proksi ketajaman tepi huruf. *(Catatan: metrik `ocr_conf` bernilai `NaN` karena Tesseract OCR tidak terpasang pada lingkungan uji, sehingga keterbacaan teks dinilai melalui metrik proksi dan inspeksi visual panel).*

---

## 3. Hasil Eksperimen dan Pembahasan

### 3.1 Perbandingan Gaussian vs Median Filtering (`--exp filter`)

Hasil kuantitatif pada `results/experiment_filter.csv` (visualisasi grafik pada `results/images/exp_filter.png`) dirangkum pada Tabel 1.

| Skenario | Filter | `ksize` | Detection (%) | Success (%) | Mean Corner Error (px) | Mean Runtime (ms) |
|---|---|---:|---:|---:|---:|---:|
| `bersih` | `gaussian` | 3 | 100,00 | 100,00 | 14,85 | 388,75 |
| `bersih` | `gaussian` | 5 | 100,00 | 100,00 | 14,13 | 392,03 |
| `bersih` | `gaussian` | 9 | 100,00 | 96,67 | 49,44 | 351,13 |
| `bersih` | `median` | 3 | 100,00 | 100,00 | 14,26 | 432,06 |
| `bersih` | `median` | 5 | 100,00 | **100,00** | **12,58** | **383,80** |
| `bersih` | `median` | 9 | 100,00 | 100,00 | 11,62 | 743,08 |
| `salt_pepper_2%` | `gaussian` | 3 | 100,00 | 96,67 | 49,08 | 312,66 |
| `salt_pepper_2%` | `gaussian` | 5 | 100,00 | 100,00 | 14,07 | 397,29 |
| `salt_pepper_2%` | `gaussian` | 9 | 100,00 | 96,67 | 47,68 | 359,89 |
| `salt_pepper_2%` | `median` | 3 | 100,00 | 96,67 | 45,85 | 362,79 |
| `salt_pepper_2%` | `median` | 5 | 100,00 | **100,00** | **12,57** | **284,14** |
| `salt_pepper_2%` | `median` | 9 | 100,00 | 100,00 | 11,25 | 372,25 |

**Analisis:**
- **Mengapa `median` mengungguli `gaussian`:** Pada `ksize=5`, `median` memperoleh *success rate* **100%** di skenario bersih maupun *salt & pepper* 2% dengan *corner error* lebih rendah (**12,58 px** bersih dan **12,57 px** derau) dibandingkan `gaussian` (**14,13 px** dan **14,07 px**). Sifat *edge-preserving* pada median filter membersihkan bintik derau impuls tanpa mengaburkan transisi tajam antara tepi kertas dan latar.
- **Pengaruh `ksize` dan kasus kegagalan:**
  - `ksize=3` belum memadai menghadapi derau *salt & pepper* 2%: pada kedua filter, 1 gambar melenceng dari batas toleransi (*success rate* turun ke **96,67%**, error rata-rata melonjak ke **45,85–49,08 px**).
  - `gaussian` dengan `ksize=9` mengalami *over-smoothing* sehingga melemahkan gradien tepi batas dokumen pada 1 gambar bersih (*success rate* turun ke **96,67%**, error **49,44 px**). Sebaliknya, `median` `ksize=9` menjaga akurasi tetap 100% (11,25–11,62 px), namun waktu komputasi pada skenario bersih meningkat hampir dua kali lipat (**743,08 ms**).
  - Oleh karena itu, **`median` dengan `ksize=5`** dipilih sebagai konfigurasi optimal karena paling seimbang antara presisi sudut, ketahanan derau, dan kecepatan eksekusi.

---

### 3.2 Perbandingan Metode Thresholding & Penyetelan Parameter (`--exp threshold`)

Hasil rata-rata pada 30 citra (`results/experiment_threshold.csv`) setelah penyetelan `C=12` ditunjukkan pada Tabel 2, sedangkan contoh panel visual tersedia pada `results/images/exp_threshold_IMG_4339.JPG.png` (`normal`), `exp_threshold_IMG_4340.JPG.png` (`skew`), `exp_threshold_IMG_4344.JPG.png` (`lowlight`), `exp_threshold_IMG_4350.JPG.png` (`normal`), dan `exp_threshold_IMG_4353.JPG.png` (`skew`).

| Metode Thresholding | Rata-rata `foreground_%` | Rata-rata `sharpness` | Karakteristik Visual |
|---|---:|---:|---|
| `global` ($T=127$) | 15,43% | 3939,69 | Gagal total pada area bayangan (`lowlight`), pudar di foto terang |
| `otsu` | 6,02% | 3516,57 | Bersih pada cahaya merata, namun gagal pada gradien bayangan kuat |
| `adaptive_mean` ($C=12$) | 6,06% | 3723,44 | Bayangan hilang, namun sedikit lebih banyak bintik tepi |
| **`adaptive_gaussian` ($C=12$)** | **5,19%** | **4094,25** | **Teks paling tajam, latar paling bersih & minim bayangan** |

**Analisis Kualitatif Panel Visual & Kegagalan:**
1. **`global` ($T=127$):** Karena memakai ambang tunggal, metode ini sangat peka terhadap variasi iluminasi. Pada foto `lowlight` seperti `IMG_4344` (`foreground_% = 56,20%`) serta `IMG_4364` (**91,94%**), `IMG_4379` (**89,56%**), dan `IMG_4382` (**85,90%**), area bayangan bernilai intensitas $< 127$ langsung berubah menjadi blok hitam pekat yang menutupi teks. Sebaliknya, pada foto terang seperti `IMG_4368` (**1,88%**) dan `IMG_4381` (**2,00%**), huruf tipis di bagian atas halaman tampak pudar atau terputus.
2. **`otsu`:** Jauh lebih adaptif terhadap pergeseran kecerahan global dibanding $T=127$, namun tetap gagal bila pencahayaan tidak merata di dalam satu halaman. Pada `IMG_4354` (`lowlight` dengan gradien bayangan), Otsu masih menghasilkan `foreground_% = 25,51%` karena ambang global tidak mampu memisahkan bagian kiri halaman yang gelap dari teks di bagian kanan yang terang.
3. **`adaptive_mean` vs `adaptive_gaussian`:** Kedua metode adaptif lokal berhasil menghilangkan bayangan pada seluruh foto `lowlight` dan menjaga teks terbaca utuh dari atas hingga bawah halaman. **`adaptive_gaussian`** unggul dengan *sharpness* tertinggi (**4094,25**) dan `foreground_%` paling stabil (**5,19%** vs **6,06%** pada `adaptive_mean`), karena pembobotan Gaussian lebih fokus pada intensitas sekitar piksel pusat sehingga meminimalkan bintik derau di tepi kertas.
4. **Penyetelan parameter `block_size` dan `C`:** Pengujian kombinasi `block_size` $\{21, 31, 41, 61, 81, \text{auto}\}$ dan $C \in \{6, 10, 12, 14, 18\}$ menunjukkan bahwa `_auto_block` ($b \in [45, 67]$) dengan **$C = 12$** memberi kompromi terbaik: menurunkan artefak tepi dibanding $C=10$ (`foreground_%` `adaptive_gaussian` turun dari **5,38%** menjadi **5,19%**), tanpa menipiskan goresan huruf halus pada foto berteks tipis (`IMG_4368`) seperti yang mulai terjadi pada $C \ge 14$ dengan blok kecil ($b \le 31$).

---

### 3.3 Pengujian Pencahayaan Rendah dan Efek CLAHE (`--exp lowlight`)

Hasil eksperimen simulasi pencahayaan rendah (`results/experiment_lowlight.csv`, grafik pada `results/images/exp_lowlight.png`) dengan `clipLimit=2.0` bawaan ditampilkan pada Tabel 3.

| Faktor Kecerahan | `CLAHE` | Detection (%) | Success (%) | Mean Corner Error (px) | Mean Runtime (ms) |
|---:|---|---:|---:|---:|---:|
| 1,00 (asli) | `False` | 100,00 | **100,00** | **14,02** | 475,45 |
| 1,00 (asli) | `True` | 100,00 | 76,67 | 172,49 | 514,15 |
| 0,60 | `False` | 100,00 | **100,00** | **14,05** | 527,26 |
| 0,60 | `True` | 100,00 | 86,67 | 106,90 | 365,71 |
| 0,40 | `False` | 100,00 | **100,00** | **14,12** | 336,84 |
| 0,40 | `True` | 100,00 | 93,33 | 64,21 | 361,09 |
| 0,25 | `False` | 100,00 | **100,00** | **14,50** | 326,06 |
| 0,25 | `True` | 100,00 | 96,67 | 62,97 | 334,76 |
| 0,15 | `False` | 100,00 | 96,67 | **49,86** | 299,07 |
| 0,15 | `True` | 100,00 | 96,67 | 60,55 | 291,34 |
| 0,10 | `False` | 100,00 | 96,67 | **51,64** | 336,62 |
| 0,10 | `True` | 100,00 | 96,67 | 59,55 | 405,64 |

**Analisis Temuan dan Perbaikan CLAHE:**
- **Mengapa `CLAHE=True` (`clipLimit=2.0`) menurunkan akurasi pada foto terang:** Saat diterapkan sebelum deteksi tepi pada foto bercahaya normal (`1,00`), CLAHE mendongkrak kontras lokal serat meja kayu, bayangan ringan, serta teks di dalam halaman. Akibatnya, Canny menghasilkan banyak tepi palsu di sekitar dan di dalam kertas sehingga kontur poligon melenceng (*success rate* turun ke **76,67%** dengan *mean corner error* **172,49 px**).
- **Mengapa `CLAHE=False` tetap tangguh hingga `0,25`:** Fungsi `auto_canny` menghitung ambang bawah dan atas secara proporsional terhadap *median* intensitas citra ($\sigma = 0{,}33$), sehingga otomatis menyesuaikan diri ketika keseluruhan gambar menjadi gelap, dan baru kehilangan akurasi pada 1 gambar saat faktor kecerahan sangat ekstrem (`0,15` dan `0,10`, *success rate* **96,67%**).
- **Hasil tuning urutan & `clipLimit` CLAHE:** Pengujian lanjutan pada skala deteksi (`max_dim=800`) menunjukkan bahwa (1) menempatkan **CLAHE sebelum `denoise`** lebih baik daripada sesudah `denoise` karena filter median meredam derau yang ikut teramplifikasi CLAHE, dan (2) menurunkan **`clipLimit` dari `2.0` ke `1.0`** memperbaiki *success rate* pada foto terang (`90,00%` → **96,67%**) sekaligus melampaui `no_clahe` pada kondisi sangat gelap (`factor=0.10`: **96,67%**, error **48,83 px** vs **93,33%**, error **80,01 px**). Oleh karena itu, `preprocess.py` diperbarui menggunakan `clip_limit=1.0` dan opsi `clahe="auto"` agar CLAHE tidak mengganggu citra terang.

---

## 4. Ringkasan Evaluasi Akhir Konfigurasi Terpilih

Berdasarkan seluruh eksperimen di atas, konfigurasi terbaik yang dipilih untuk tahap *preprocessing* dan *enhancement* adalah **`median` (`ksize=5`) + `adaptive_gaussian` (`block_size=auto`, `C=12`)** (dengan `clahe=False` untuk kondisi umum atau `"auto"`/`clip_limit=1.0` untuk pencahayaan ekstrem). Evaluasi penuh pada seluruh 30 foto asli (`results/metrics_summary.csv`) menghasilkan performa pada Tabel 4.

| Kondisi | Jumlah | Detection (%) | Success (%) | Mean Error (px) | Mean Error (% diag) | Median Error (px) | Mean Runtime (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ALL** | 30 | **100,00** | **100,00** | **12,58** | **0,27%** | **12,32** | **349,09** |
| `lowlight` | 10 | 100,00 | 100,00 | 11,83 | 0,26% | 11,04 | 442,92 |
| `normal` | 10 | 100,00 | 100,00 | 12,07 | 0,26% | 12,05 | 283,63 |
| `skew` | 10 | 100,00 | 100,00 | 13,83 | 0,30% | 14,07 | 320,71 |

Seluruh 30 foto berhasil dipindai dengan *success rate* **100%** (error piksel 6,51–20,92 px, atau rata-rata **0,27%** panjang diagonal, jauh di bawah ambang toleransi 2%), `foreground_%` stabil di **4,21%–5,70%**, serta teks pada seluruh hasil scan tetap tajam dan bebas blok bayangan.
