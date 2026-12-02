# Project Matdis — Kelompok 5
## CBIR Citra Daun (Histogram/PMF) + Secret Sharing XOR (n, n)

Notebook `Citra_Daun_Kelompok5 (2).ipynb` menggabungkan dua jalur yang bertemu di satu titik:

1. **Jalur 1 — CBIR (Content-Based Image Retrieval).** Setiap citra daun diubah menjadi *Probability Mass Function* (PMF) dari histogram intensitas, lalu dicari citra paling mirip dengan tiga ukuran kemiripan: Euclidean, Chi-Square, dan Irisan Histogram.
2. **Jalur 2 — Secret Sharing XOR (n, n) dengan n ≥ 3.** Sebuah citra dipecah menjadi n *share* acak yang hanya bisa digabung kembali bila **semua** share lengkap.
3. **Titik temu.** Alat CBIR dipakai untuk menguji apakah *share* masih "bocor" informasi citra aslinya (Sel 4, bagian 3).

Notebook dijalankan di **Google Colab** (memakai `google.colab.drive`).

---

## Daftar Isi
- [Cara membaca rujukan kode](#cara-membaca-rujukan-kode)
- [Prasyarat dan struktur dataset](#prasyarat-dan-struktur-dataset)
- [Alur keseluruhan](#alur-keseluruhan)
- [Sel 1 — Setup dan pemuatan dataset](#sel-1--setup-dan-pemuatan-dataset)
- [Sel 2 — Fungsi inti](#sel-2--fungsi-inti)
- [Sel 3 — Ekstraksi fitur, momen, pencarian Top-k](#sel-3--ekstraksi-fitur-momen-pencarian-top-k)
- [Sel 4 — Secret sharing XOR dan uji keamanan](#sel-4--secret-sharing-xor-dan-uji-keamanan)
- [Sel 5 — Percobaan 1: pengaruh jumlah bin](#sel-5--percobaan-1-pengaruh-jumlah-bin)
- [Sel 6 — Percobaan 2 dan 4: metrik dan mode warna](#sel-6--percobaan-2-dan-4-metrik-dan-mode-warna)
- [Sel 7 — Percobaan 3: galat bit vs teori Binomial](#sel-7--percobaan-3-galat-bit-vs-teori-binomial)
- [Sel 8 — Daftar file hasil](#sel-8--daftar-file-hasil)
- [Ringkasan hasil](#ringkasan-hasil)
- [Catatan temuan dan perbaikan yang disarankan](#catatan-temuan-dan-perbaikan-yang-disarankan)

---

## Cara membaca rujukan kode

Notebook terdiri dari **8 sel kode** (tanpa sel markdown). Rujukan ditulis sebagai **`Sel N, baris X–Y`**, dengan baris dihitung dari **baris pertama di dalam sel tersebut** (bukan nomor baris global notebook). Di Colab, aktifkan *Tools → Settings → Editor → Show line numbers* agar nomor baris sama.

## Prasyarat dan struktur dataset

**Library:** `numpy`, `pandas`, `matplotlib`, `Pillow`, serta `os` dan `time` (bawaan Python).

**Struktur folder di Google Drive** (diatur di Sel 1, baris 13–15):

```
MyDrive/Matdis_Kelompok5/
├── dataset_160/          # 8 sub-folder kategori, masing-masing 20 citra
│   ├── Pepper__bell___Bacterial_spot/
│   ├── Pepper__bell___healthy/
│   ├── Potato__Early_Blight/
│   ├── Potato__Healthy/
│   ├── Potato__Late_Blight/
│   ├── Tomato__Healthy/
│   ├── Tomato__Late_Blight/
│   └── Tomato__Leaf_Mold/
└── hasil_cbir/           # dibuat otomatis, berisi seluruh CSV dan PNG hasil
```

Dataset: **160 citra, 8 kategori, 20 citra per kategori**.

## Alur keseluruhan

```
Sel 1  muat 160 citra (RGB + grayscale) + label
  │
Sel 2  definisikan fungsi: PMF, momen, 3 ukuran kemiripan, bagi_xor, gabung_xor
  │
  ├── JALUR 1 (CBIR) ──────────────┐
  │   Sel 3  ekstraksi PMF + momen,│
  │          cari_top_k, Presisi@5 │
  │   Sel 5  variasi jumlah bin    │
  │   Sel 6  variasi metrik & warna│
  │                                │
  ├── JALUR 2 (Secret Sharing) ────┤
  │   Sel 4  tabel kebenaran XOR,  │
  │          bagi/gabung citra     │
  │   Sel 7  simulasi bit-flip     │
  │          vs teori Binomial     │
  │                                │
  └── TITIK TEMU: Sel 4 bagian 3 ──┘
       (share diuji memakai alat CBIR)
  │
Sel 8  daftar file keluaran
```

---

## Sel 1 — Setup dan pemuatan dataset

### Import dan mount Drive — `Sel 1, baris 1–10`
```python
from google.colab import drive
drive.mount('/content/drive')
```
Mengimpor library dan menghubungkan Google Drive ke Colab agar dataset dapat dibaca. Baris 7 membuat notebook **hanya jalan di Colab**; untuk lokal, hapus baris 7 dan 10 lalu ubah `BASE_DIR`.

### Konfigurasi path — `Sel 1, baris 12–16`
```python
BASE_DIR    = "/content/drive/MyDrive/Matdis_Kelompok5"
DATASET_DIR = os.path.join(BASE_DIR, "dataset_160")
OUTPUT_DIR  = os.path.join(BASE_DIR, "hasil_cbir")
os.makedirs(OUTPUT_DIR, exist_ok=True)
```
Menetapkan folder dataset dan folder keluaran. `exist_ok=True` membuat folder `hasil_cbir` bila belum ada dan tidak error bila sudah ada.

### Menentukan kategori — `Sel 1, baris 18–23`
Daftar kategori diambil dari **nama sub-folder** di `DATASET_DIR` (hanya direktori, baris 21–22) lalu diurutkan (`sorted`). Urutan alfabetis ini penting karena menentukan **indeks citra** yang dipakai di sel lain (misalnya `idx_uji = 40`).

### Memuat seluruh citra — `Sel 1, baris 25–45`
| Baris | Proses |
|---|---|
| 25–28 | Menyiapkan 4 list kosong: `filenames`, `labels`, `images_rgb`, `images_gray` |
| 30–35 | Untuk tiap kategori, ambil file berekstensi valid (`.jpg .jpeg .png .bmp`, baris 19) secara terurut |
| 38 | Buka citra dengan `with Image.open(...)` agar file tertutup otomatis |
| 39 | `img.convert("RGB")` → array `uint8` berbentuk (H, W, 3) |
| 40 | `img.convert("L")` → array `uint8` berbentuk (H, W) (grayscale) |
| 42–45 | Simpan nama file, label (nama kategori), citra RGB, dan citra grayscale |

Satu citra disimpan dalam **dua representasi** karena percobaan selanjutnya membandingkan grayscale vs RGB.

### Ringkasan dataset — `Sel 1, baris 47–50`
Mencetak total citra dan jumlah kategori, lalu menampilkan tabel jumlah citra per kategori via `value_counts()`. **Output:** 160 citra, 8 kategori, masing-masing 20.

---

## Sel 2 — Fungsi inti

Sel ini hanya berisi definisi fungsi (tidak ada perhitungan berat). Semua sel berikutnya memanggil fungsi-fungsi ini.

### `hitung_pmf_gray(img_gray, bins=32)` — `Sel 2, baris 1–5`
Menghitung histogram citra grayscale lalu **dinormalisasi** sehingga jumlahnya 1 (menjadi PMF).
- Baris 3: `np.histogram(..., bins=bins, range=(0, 256))` membagi intensitas 0–255 ke `bins` interval sama lebar.
- Baris 5: `h / total`. Bila `total == 0` dikembalikan vektor nol (pengaman pembagian nol).

Secara matematis, `p(x_j) = n_j / N`, dengan `n_j` jumlah piksel di bin ke-j dan `N` total piksel. Hasil: vektor panjang `bins`.

### `hitung_pmf_rgb(img_rgb, bins_per_channel=32)` — `Sel 2, baris 7–14`
Membuat PMF untuk citra berwarna:
- Baris 10–12: untuk tiap kanal (R, G, B) hitung histogram dan normalisasi **per kanal**.
- Baris 13: ketiga PMF **digabung** (`np.concatenate`) menjadi vektor panjang `3 × bins_per_channel` (default 96).
- Baris 14: dinormalisasi sekali lagi dengan `/ np.sum(gabung)` agar total tepat 1. Karena tiap kanal sudah berjumlah 1, jumlah gabungan 3, sehingga pembagian ini memberi bobot sama (1/3) pada tiap kanal.

### `hitung_momen(img_gray)` — `Sel 2, baris 16–26`
Menghitung tiga momen statistik dari PMF intensitas **256 bin** (satu bin per nilai intensitas):
| Baris | Besaran | Rumus |
|---|---|---|
| 22 | Mean μ | `Σ x·p(x)` |
| 23 | Variansi σ² | `Σ (x−μ)²·p(x)` |
| 24 | Simpangan baku σ | `√σ²` |
| 25 | Skewness γ₁ | `Σ (x−μ)³·p(x) / σ³` (0 bila σ = 0) |

Mean menunjukkan tingkat kecerahan, variansi menunjukkan sebaran kontras, skewness menunjukkan kemiringan distribusi (negatif = condong ke intensitas tinggi/terang).

### `d_euclid(p, q)` — `Sel 2, baris 28–30`
Jarak Euclidean antar-PMF: `√Σ (pᵢ − qᵢ)²`. **Makin kecil = makin mirip.**

### `d_chi2(p, q)` — `Sel 2, baris 32–36`
Jarak Chi-Square: `Σ (pᵢ − qᵢ)² / (pᵢ + qᵢ)`. **Makin kecil = makin mirip.**
Baris 34–35 membuat *mask* `s > 0` sehingga bin yang kosong di kedua PMF dilewati dan tidak terjadi pembagian nol.

### `irisan_histogram(p, q)` — `Sel 2, baris 38–40`
Histogram Intersection: `Σ min(pᵢ, qᵢ)`. Nilainya 0–1, **makin besar = makin mirip** (1 berarti identik). Ini kebalikan arah dari dua jarak di atas, sehingga ditangani khusus di `cari_top_k` (lihat Sel 3).

### `bagi_xor(img, n=3, seed=42)` — `Sel 2, baris 42–51`
Memecah citra rahasia `S` menjadi `n` share dengan skema **XOR (n, n)**:
- Baris 44–45: menolak `n < 3` (`ValueError`) sesuai ketentuan proyek.
- Baris 46: generator acak berbenih `seed` (hasil dapat diulang).
- Baris 47: membuat `n − 1` share acak berukuran sama dengan citra, nilai 0–255.
- Baris 48–50: share terakhir = `S ⊕ S₁ ⊕ … ⊕ S_{n−1}`.
- Baris 51: mengembalikan list `n` share.

Hasilnya: `S₁ ⊕ S₂ ⊕ … ⊕ Sₙ = S`. Tiap share sendirian terlihat sebagai derau acak.

### `gabung_xor(shares)` — `Sel 2, baris 53–58`
Merekonstruksi citra dengan meng-XOR-kan semua share secara berantai (baris 55–57). Bila ada share yang kurang, hasilnya tetap berupa derau.

### Konfirmasi — `Sel 2, baris 60`
Mencetak pesan bahwa seluruh fungsi sudah terdefinisi.

---

## Sel 3 — Ekstraksi fitur, momen, pencarian Top-k

### 1) Ekstraksi fitur — `Sel 3, baris 1–3`
```python
pmf_gray_32 = np.array([hitung_pmf_gray(im, bins=32) for im in images_gray])
pmf_rgb_96  = np.array([hitung_pmf_rgb(im, bins_per_channel=32) for im in images_rgb])
```
Membuat dua matriks fitur *database*: `pmf_gray_32` berbentuk (160, 32) dan `pmf_rgb_96` berbentuk (160, 96).

### Tabel fitur per citra — `Sel 3, baris 5–19`
- Baris 6–16: untuk tiap citra hitung momen (μ, σ², γ₁) dan simpan bersama nama file, kategori, serta **jumlah total PMF** (baris 11–12; harus ≈ 1 sebagai pemeriksaan kebenaran normalisasi).
- Baris 18–19: jadikan `DataFrame` lalu simpan ke `hasil_ekstraksi_dan_momen.csv`.

### Menyimpan fitur — `Sel 3, baris 20–26`
`np.savez_compressed` menyimpan nama file, label, dan kedua matriks PMF ke `fitur_cbir.npz` sehingga fitur dapat dimuat ulang tanpa menghitung dari awal.

### Statistik momen per kategori — `Sel 3, baris 28–32`
`groupby("Kategori")` lalu `agg(["mean", "std"])` pada tiga momen, disimpan ke `statistik_momen_per_kategori.csv` dan ditampilkan.

### `cari_top_k(query_pmf, database_pmf, database_labels, metrik="chi2", k=5, exclude_idx=None)` — `Sel 3, baris 35–56`
Fungsi pencarian inti CBIR:
| Baris | Proses |
|---|---|
| 37–39 | Iterasi seluruh citra di database; lewati indeks `exclude_idx` (supaya citra query tidak mencari dirinya sendiri) |
| 40–48 | Hitung skor sesuai `metrik`: `euclid`, `chi2`, atau `irisan`; metrik lain memicu `ValueError` |
| 46 | Untuk `irisan`, nilai **dinegatifkan** agar urutan *ascending* menaruh irisan terbesar di depan |
| 49 | Simpan tuple `(skor, label, indeks)` |
| 51 | Urutkan naik berdasarkan skor |
| 53–55 | Ambil `k` teratas; skor irisan dikembalikan ke nilai aslinya (`-val`, baris 54) |

Mengembalikan list `(indeks, label, nilai)` sepanjang `k`.

### `evaluasi_presisi_at_k(database_pmf, database_labels, metrik="chi2", k=5)` — `Sel 3, baris 58–64`
Evaluasi **leave-one-out**: setiap citra bergantian menjadi query (baris 60–61, dengan `exclude_idx=i`). Baris 62 menghitung berapa dari `k` hasil yang berlabel sama dengan query; baris 63 membaginya dengan `k` sehingga diperoleh Presisi@k per citra. Mengembalikan **rata-rata** dan **list per-citra** (baris 64).

> `Presisi@5 = (jumlah hasil Top-5 berkategori sama dengan query) / 5`

### Visualisasi contoh Top-5 — `Sel 3, baris 66–85`
Query = citra indeks 0 (`idx_q`), fitur RGB 96 bin, jarak Chi-Square. Panel pertama menampilkan query, lima panel berikutnya hasil Top-1 sampai Top-5 dengan judul hijau/BENAR atau merah/SALAH (baris 76–77). Gambar disimpan ke `top5_contoh_query.png`.

### Presisi rata-rata baseline — `Sel 3, baris 87–88`
Menghitung Presisi@5 seluruh database dengan RGB 96 bin + Chi-Square. **Output: 42,88%**.

---

## Sel 4 — Secret sharing XOR dan uji keamanan

### 1) Tabel kebenaran skema (3, 3) — `Sel 4, baris 1–19`
Tiga loop bersarang (baris 3–5) menelusuri seluruh 2³ = 8 kombinasi bit `S, S1, S2`. Untuk tiap kombinasi dihitung `S3 = S ⊕ S1 ⊕ S2` (baris 6) dan rekonstruksi `S1 ⊕ S2 ⊕ S3` (baris 7), lalu dicek apakah sama dengan `S` (baris 14). Disimpan ke `tabel_kebenaran_xor_n3.csv`. **Output:** kolom "Identik" bernilai `True` pada seluruh 8 baris, yang membuktikan secara aljabar Boolean bahwa `S1 ⊕ S2 ⊕ (S ⊕ S1 ⊕ S2) = S`.

### 2) Penerapan pada citra — `Sel 4, baris 21–36`
- Baris 22–23: ambil citra grayscale indeks 40 sebagai citra rahasia.
- Baris 24: bagi menjadi 3 share (`seed=2026`).
- Baris 27–28: rekonstruksi **lengkap** (3 share) dan **parsial** (hanya 2 share).
- Baris 30–32: bandingkan dengan `np.array_equal` dan hitung galat piksel maksimum.
- **Output:** rekonstruksi 3 share identik (galat maks 0); rekonstruksi 2 share gagal.

### Visualisasi share — `Sel 4, baris 38–58`
Enam panel: citra asli, Share 1–3, gabungan 2 share (gagal), gabungan 3 share (identik). Disimpan ke `secret_sharing_n3.png`.

### 3) Uji keamanan share dengan alat CBIR — `Sel 4, baris 60–94`
Inilah **titik temu kedua jalur**. Idenya: bila skema aman, share seharusnya menyerupai derau seragam sehingga tidak mirip dengan citra asli dan tidak bisa dipakai mencari citra asli di database.
- Baris 61–62: PMF dan momen citra asli.
- Baris 64–73: baris pembanding untuk citra asli. Teori distribusi seragam 0–255 memberi mean 127,5, variansi 5461,25, dan skewness 0.
- Baris 75–89: untuk tiap share hitung momen, jarak ke citra asli (Euclid, Chi², irisan), dan Presisi@5 bila share dijadikan query ke database (baris 78–79).
- Baris 91–94: simpan ke `uji_keamanan_share_cbir.csv`.

**Hasil:** mean share ≈ 127,5, variansi ≈ 5400–5500, skewness ≈ 0, irisan dengan citra asli hanya ≈ 0,59–0,60, dan Presisi@5 share = 0.

### Uji skala penuh — `Sel 4, baris 96–104`
Untuk setiap citra dalam database, ambil **Share 1** (seed berbeda per citra: `1000 + i`, baris 99), jadikan query, lalu hitung Presisi@5 rata-rata. **Output: 12,62%**, sekitar level tebakan acak (lihat catatan temuan nomor 1).

### Plot PMF — `Sel 4, baris 106–125`
Panel kiri: PMF citra asli. Panel kanan: PMF ketiga share dibandingkan garis seragam teoretis `1/32 = 0,03125` (baris 116). Share tampak mendekati seragam. Disimpan ke `uji_keamanan_histogram_share.png`.

---

## Sel 5 — Percobaan 1: pengaruh jumlah bin

`Sel 5, baris 1–48`

- Baris 1: variasi jumlah bin per kanal `[4, 8, 16, 32, 64, 128, 256]`.
- Baris 4–27: untuk tiap `b`, bangun ulang fitur Grayscale (baris 7) dan RGB (baris 14), hitung Presisi@5 untuk Chi-Square dan Euclid (baris 8–9, 15–16), dan ukur waktu dengan `time.time()` (baris 6, 10, 13, 17).
- Baris 19–27: kumpulkan hasil per `b`; `Total_Bin_RGB = 3b`.
- Baris 29–32: simpan ke `percobaan1_pengaruh_bin.csv` dan tampilkan.
- Baris 34–48: plot 4 kurva (RGB/Gray × Chi²/Euclid) dengan sumbu-x skala log₂, simpan ke `percobaan1_pengaruh_bin.png`.

**Temuan:**
| Bin/kanal | Gray Chi² | RGB Chi² |
|---|---|---|
| 4 | 27,13 % | 41,75 % |
| 8 | 35,50 % | 43,00 % |
| 16 | 36,13 % | **44,38 %** |
| 32 | 34,63 % | 42,88 % |
| 256 | 34,75 % | 42,50 % |

Akurasi naik tajam dari 4 ke 8–16 bin, lalu **mendatar** (bahkan sedikit turun) pada bin lebih banyak. Bin yang terlalu banyak tidak menambah akurasi tetapi memperbesar dimensi fitur (waktu RGB naik dari ±1,1 detik ke ±1,4–2,0 detik pada 64–256 bin).

---

## Sel 6 — Percobaan 2 dan 4: metrik dan mode warna

`Sel 6, baris 1–50`

- Baris 1–6: dua konfigurasi fitur (Gray 32 bin, RGB 96 bin) × tiga metrik (`euclid`, `chi2`, `irisan`).
- Baris 11–25: untuk setiap kombinasi (6 total), hitung Presisi@5 rata-rata (baris 13) dan **rincian per kategori** (baris 20–25, via `groupby("Kategori")`).
- Baris 27–31: simpan ke `percobaan2_perbandingan_metrik.csv` dan `percobaan4_presisi_per_kategori.csv`.
- Baris 38–50: diagram batang pengelompokan metrik × mode warna beserta label persen, disimpan ke `percobaan2_4_perbandingan_metrik_warna.png`.

**Hasil (Presisi@5 rata-rata):**
| Representasi | Euclidean | Chi-Square | Irisan |
|---|---|---|---|
| Grayscale 32 bin | 31,87 % | 34,63 % | 33,00 % |
| RGB 96 bin | 42,50 % | **42,88 %** | 42,75 % |

- **Warna lebih berpengaruh daripada pilihan metrik:** RGB unggul sekitar 8–11 poin persentase atas grayscale.
- Selisih antar-metrik kecil, Chi-Square sedikit terbaik.
- Per kategori, `Tomato__Healthy` paling mudah (86 % pada RGB), sedangkan `Tomato__Late_Blight` dan kategori Pepper paling sulit (≈ 16–34 %).

---

## Sel 7 — Percobaan 3: galat bit vs teori Binomial

`Sel 7, baris 1–60`

Mensimulasikan kerusakan transmisi: tiap **bit** pada Share 1 dibalik dengan peluang `p`, lalu dilihat berapa proporsi piksel hasil rekonstruksi yang salah.

- Baris 1–2: daftar `p` dari 0 sampai 0,5 dan generator acak berbenih 2026.
- Baris 5: share bersih dibuat ulang dari citra uji (`seed=2026`).
- Baris 13: `np.unpackbits` memecah tiap piksel (8-bit) menjadi 8 bit tunggal.
- Baris 14: topeng pembalik bit, bernilai 1 dengan peluang `p`.
- Baris 15–16: XOR topeng ke bit, lalu `np.packbits` menyusun kembali menjadi piksel.
- Baris 19–20: rekonstruksi dari 3 share (satu rusak) dan hitung **proporsi piksel yang salah** secara empiris.
- Baris 21: **teori Binomial** `P(salah) = 1 − (1 − p)⁸`, yaitu satu piksel salah bila **minimal satu dari 8 bit** terbalik.
- Baris 30–31: simpan contoh rekonstruksi untuk `p = 0,01; 0,05; 0,20`.
- Baris 33–36: simpan ke `percobaan3_galat_binomial.csv`.
- Baris 39–60: plot kurva teori (hitam) vs simulasi (merah) beserta tiga contoh gambar rusak.

**Mengapa galat hanya di Share 1 menyebar ke seluruh hasil:** karena XOR bersifat *bit-per-bit*, bit yang terbalik di satu share langsung membalik bit yang sama pada hasil rekonstruksi.

**Hasil:** simulasi sangat dekat dengan teori (selisih absolut maksimum ≈ 0,003). Contoh: `p = 0,05` → simulasi 33,48 % vs teori 33,66 %. Untuk `p = 0,5`, hampir seluruh piksel (≈ 99,6 %) salah.

---

## Sel 8 — Daftar file hasil

`Sel 8, baris 1–5` mencantumkan seluruh file di `hasil_cbir/` beserta ukurannya dalam KB.

| File | Dihasilkan di |
|---|---|
| `hasil_ekstraksi_dan_momen.csv` | Sel 3, baris 19 |
| `fitur_cbir.npz` | Sel 3, baris 20–26 |
| `statistik_momen_per_kategori.csv` | Sel 3, baris 30 |
| `top5_contoh_query.png` | Sel 3, baris 84 |
| `tabel_kebenaran_xor_n3.csv` | Sel 4, baris 17 |
| `secret_sharing_n3.png` | Sel 4, baris 57 |
| `uji_keamanan_share_cbir.csv` | Sel 4, baris 92 |
| `uji_keamanan_histogram_share.png` | Sel 4, baris 124 |
| `percobaan1_pengaruh_bin.csv` / `.png` | Sel 5, baris 30 / 47 |
| `percobaan2_perbandingan_metrik.csv` | Sel 6, baris 30 |
| `percobaan4_presisi_per_kategori.csv` | Sel 6, baris 31 |
| `percobaan2_4_perbandingan_metrik_warna.png` | Sel 6, baris 49 |
| `percobaan3_galat_binomial.csv` / `.png` | Sel 7, baris 34 / 59 |

---

## Ringkasan hasil

| Pertanyaan | Jawaban dari notebook |
|---|---|
| Fitur apa yang terbaik? | RGB (±42–44 %) mengalahkan grayscale (±32–36 %) |
| Metrik terbaik? | Chi-Square, tetapi selisihnya tipis |
| Berapa bin yang cukup? | Sekitar 16 bin per kanal; lebih dari itu tidak menambah akurasi |
| Apakah skema XOR (3, 3) benar? | Ya: 8/8 kombinasi bit identik; rekonstruksi 3 share galat 0; 2 share gagal |
| Apakah share bocor informasi? | Tidak terdeteksi: momen share ≈ distribusi seragam, Presisi@5 share ≈ tebakan acak |
| Apakah galat bit sesuai teori? | Ya, simulasi ≈ `1 − (1 − p)⁸` |

---

## Catatan temuan dan perbaikan yang disarankan

Beberapa hal berikut saya temukan saat membaca kode. Sebaiknya diperbaiki sebelum dikumpulkan karena dapat membingungkan pembaca laporan.

1. **Angka "120 citra" dan "1/6" tidak sesuai dataset (`Sel 4, baris 96 dan 104`).** Dataset berisi **160 citra dan 8 kategori**, sehingga level tebakan acak yang benar adalah **1/8 = 12,5 %**, bukan 1/6 = 16,67 %. Teks "120 citra" juga perlu diganti menjadi 160. Dengan acuan yang benar, hasil 12,62 % justru **sangat dekat dengan tebakan acak**, yang memperkuat kesimpulan bahwa share tidak membocorkan informasi. Header kolom `Sel 4, baris 66–68` ("Teori Acak") sudah benar.
2. **Komentar kategori keliru (`Sel 4, baris 22`).** Komentar menyebut indeks 40 sebagai `Potato__Late_Blight`, padahal output menunjukkan `Potato__Early_Blight` (indeks 40–59 = kategori ketiga). Ganti komentar atau pilih indeks yang sesuai.
3. **Perbedaan skema evaluasi pada baris pembanding (`Sel 4, baris 72`).** Presisi@5 citra asli dihitung dengan *leave-one-out* untuk seluruh database, sedangkan baris share (baris 78–79) memakai satu query tanpa pengecualian. Keduanya tidak sepenuhnya sebanding; beri catatan pada laporan.
4. **Nama berkas "percobaan4" ditulis dari Sel 6 (`baris 28, 31`).** Sel yang sama menangani percobaan 2 dan 4 sehingga penamaan variabel `df_percobaan4_kat` bisa membingungkan; pertimbangkan satu penamaan konsisten.
5. **Ketergantungan Colab (`Sel 1, baris 7 dan 10`).** Untuk dijalankan di lokal, ganti `BASE_DIR` dan hapus pemanggilan `drive.mount`. `display(...)` (baris 50) juga hanya tersedia di lingkungan Jupyter/Colab.
6. **Konsistensi hasil.** Seed 2026 (Sel 4 dan 7) dan `1000 + i` (Sel 4, baris 99) membuat hasil dapat direproduksi; pertahankan agar angka di laporan tidak berubah antar-eksekusi.
