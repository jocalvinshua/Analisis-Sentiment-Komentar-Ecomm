# Analisis Sentimen Komentar E-Commerce

Menganalisis sentimen pada komentar berbahasa Indonesia di aplikasi e-commerce menggunakan tiga model *deep learning*: LSTM, IndoBERT Base P1, dan CNN-BiLSTM.

## 1. Latar Belakang Permasalahan

Platform e-commerce seperti Shopee dan Tokopedia menjadi tempat bagi pelanggan untuk memberikan ulasan terhadap produk maupun layanan toko. Komentar pelanggan dapat memberikan gambaran mengenai kepuasan, pengalaman berbelanja, serta kualitas pelayanan yang diberikan oleh penjual.

Namun, jumlah komentar yang banyak membuat proses pengelompokan sentimen secara manual membutuhkan waktu dan tenaga. Akibatnya, pihak perusahaan, khususnya pengelola layanan pelanggan, dapat mengalami keterlambatan dalam mengidentifikasi keluhan maupun memahami kepuasan pelanggan.

Untuk mengatasi permasalahan tersebut, proyek ini mengembangkan sistem klasifikasi sentimen otomatis menggunakan pendekatan *Natural Language Processing* (NLP). Sistem mengelompokkan komentar ke dalam tiga kategori:

- **Positif**: komentar yang menunjukkan kepuasan atau pengalaman baik.
- **Negatif**: komentar yang menunjukkan ketidakpuasan atau pengalaman buruk.
- **Netral**: komentar yang tidak secara jelas menunjukkan sentimen positif maupun negatif.

Salah satu tantangan dalam analisis sentimen berbahasa Indonesia adalah penggunaan bahasa informal, ungkapan ambigu, dan sarkasme. Contohnya, komentar *"Wah mantap banget nih ditipu! Terima kasih seller"* menggunakan kata-kata yang terlihat positif, tetapi sebenarnya menyampaikan sentimen negatif.

Oleh karena itu, proyek ini membandingkan tiga arsitektur model untuk mengetahui kemampuannya dalam mengklasifikasikan sentimen komentar e-commerce berbahasa Indonesia.

### Dataset

Dataset yang digunakan adalah **AIbnuHibban/e-commerce-sentiment-bahasa-indonesia**, yang tersedia di Hugging Face.

Tautan dataset: https://huggingface.co/datasets/AIbnuHibban/e-commerce-sentiment-bahasa-indonesia

Berdasarkan eksplorasi awal, dataset terdiri dari 21.840 sampel dengan distribusi label sebagai berikut:

| Sentimen | Jumlah | Persentase |
|---|---:|---:|
| Positif | 7.480 | 34,2% |
| Negatif | 7.470 | 34,2% |
| Netral | 6.890 | 31,5% |
| **Total** | **21.840** | **100%** |

Rata-rata panjang komentar adalah 5,17 kata atau sekitar 34,50 karakter. Karakteristik komentar yang relatif pendek menjadi salah satu pertimbangan dalam pemilihan arsitektur model.

## 2. Preprocess Awal

Tahap preprocessing dilakukan untuk membersihkan dan menormalisasi komentar sebelum digunakan dalam proses pelatihan model.

Beberapa tahapan preprocessing yang diterapkan adalah:

1. **Pembersihan data**
   - Menghapus baris yang tidak memiliki komentar atau label sentimen.
   - Kolom `category` yang kosong tidak dijadikan alasan untuk menghapus data karena bukan merupakan fitur maupun target klasifikasi.
   - Duplikat dan komentar dengan label berbeda ditangani melalui pembagian data berbasis kelompok teks untuk mencegah kebocoran data antar-subset.

2. **Case folding**  
   Mengubah seluruh huruf menjadi huruf kecil agar variasi kapitalisasi tidak menghasilkan perbedaan kata.

3. **Penghapusan URL dan mention**
   - Menghapus tautan seperti `https://example.com`.
   - Menghapus mention seperti `@toko`.

4. **Normalisasi huruf dan tanda baca berulang**
   - Huruf yang berulang tiga kali atau lebih disederhanakan menjadi satu huruf.
   - Tanda baca yang sama dan berulang disederhanakan menjadi satu tanda.
   - Contoh: `zonkkkk!!!` menjadi `zonk!`.

5. **Konversi emoji menjadi teks**  
   Emoji diubah menjadi deskripsi berbahasa Indonesia agar informasi emosional tetap dapat dimanfaatkan oleh model. Contoh: `😊` menjadi `wajah tersenyum`.

6. **Normalisasi kata informal**  
   Kata informal dinormalisasi secara selektif berdasarkan frekuensi kemunculannya pada data latih. Contohnya, variasi kata `ga`, `gak`, dan `gk` dapat dinormalisasi menjadi `tidak`.

7. **Penanganan stopword**  
   Stopword tidak dihapus pada konfigurasi akhir. Keputusan ini mempertimbangkan hasil pengujian serta pentingnya mempertahankan kata negasi seperti `tidak`, `bukan`, dan `belum` yang dapat mengubah makna sentimen.

8. **Pembagian data**  
   Dataset dibagi menjadi:
   - 80% data training.
   - 10% data validation.
   - 10% data testing.

   Pembagian menggunakan pendekatan *Stratified Group K-Fold* dengan 10 fold dan random seed 42. Pengelompokan berdasarkan teks digunakan untuk mencegah komentar identik tersebar di subset yang berbeda.

### Tokenisasi

Tokenisasi disesuaikan dengan jenis model:

- **LSTM dan CNN-BiLSTM:** menggunakan `TextVectorization` untuk mengubah teks menjadi urutan indeks token, kemudian dilakukan padding agar panjang input seragam.
- **IndoBERT:** menggunakan tokenizer WordPiece bawaan `indobenchmark/indobert-base-p1`.

Panjang maksimum input ditentukan berdasarkan persentil ke-95 (P95) dari panjang token pada data training setelah preprocessing.

## 3. Training Configuration dan Arsitektur

Proyek ini membandingkan tiga model dengan pendekatan arsitektur yang berbeda. Ketiganya dilatih untuk mengklasifikasikan komentar ke dalam tiga kelas sentimen.

### A. LSTM (Long Short-Term Memory)

LSTM merupakan model berbasis *recurrent neural network* yang digunakan untuk mempelajari hubungan antar-token dalam suatu urutan teks.

**Arsitektur:**

`Input → Embedding (128) → LSTM (32) → Dense (3, Softmax)`

| Konfigurasi | Nilai |
|---|---|
| Embedding dimension | 128 |
| LSTM units | 32 |
| Output layer | Dense (3) |
| Activation output | Softmax |
| Optimizer | Adam |
| Loss function | Sparse Categorical Crossentropy |
| Batch size | 64 |
| Maximum epochs | 20 |
| Early stopping patience | 5 |
| Random seed | 42 |

Model terbaik disimpan berdasarkan nilai `val_loss` terendah.

### B. IndoBERT Base P1

IndoBERT merupakan model berbasis Transformer yang telah melalui proses *pretraining* menggunakan korpus bahasa Indonesia. Model ini kemudian di-*fine-tune* untuk tugas klasifikasi sentimen.

**Arsitektur:**

`Input Text → WordPiece Tokenizer → IndoBERT Base P1 → Classification Head (3 Classes)`

| Konfigurasi | Nilai |
|---|---|
| Pretrained model | `indobenchmark/indobert-base-p1` |
| Number of classes | 3 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Training batch size | 16 |
| Evaluation batch size | 32 |
| Epochs | 3 |
| Warmup steps | 329 |
| Random seed | 42 |

Model terbaik dipilih berdasarkan nilai `f1_macro` pada data validation.

### C. CNN-BiLSTM

CNN-BiLSTM merupakan arsitektur usulan yang menggabungkan kemampuan CNN dalam mengekstraksi fitur lokal berupa pola kata dan frasa dengan kemampuan BiLSTM dalam memahami hubungan antarkata dari dua arah.

**Arsitektur:**

`Input → Embedding (64) → Conv1D (64, Kernel 5) → BiLSTM (64) → GlobalMaxPooling1D → Dropout (0.5) → Dense (64, ReLU) → Dense (3, Softmax)`

| Konfigurasi | Nilai |
|---|---|
| Embedding dimension | 64 |
| Conv1D filters | 64 |
| Kernel size | 5 |
| BiLSTM units | 64 |
| Pooling | GlobalMaxPooling1D |
| Dropout | 0.5 |
| Dense units | 64 |
| Output layer | Dense (3) |
| Activation output | Softmax |
| Optimizer | Adam |
| Loss function | Sparse Categorical Crossentropy |
| Batch size | 64 |
| Maximum epochs | 20 |
| Early stopping patience | 5 |
| Random seed | 42 |

### Strategi Pelatihan

Untuk menjaga perbandingan tetap konsisten, model LSTM dan CNN-BiLSTM menggunakan pembagian data, seed, serta konfigurasi pelatihan yang sama. IndoBERT menggunakan konfigurasi pelatihan khusus sesuai karakteristik model Transformer.

Ketiga model menggunakan *class weighting* untuk membantu menangani perbedaan distribusi kelas pada data training.

Eksperimen pelatihan juga mencakup perbandingan varian input teks saja dan teks dengan rating. Namun, **demonstrasi aplikasi menggunakan input komentar saja tanpa rating**, sehingga prediksi yang ditampilkan berfokus pada sentimen berdasarkan isi komentar.

## 4. Demonstrasi Model

Proyek ini menyediakan aplikasi demonstrasi sederhana untuk mencoba ketiga model secara langsung. Pengguna dapat memasukkan komentar berbahasa Indonesia, kemudian sistem akan menampilkan hasil prediksi dari LSTM, IndoBERT, dan CNN-BiLSTM.

### Struktur Folder

Pastikan struktur proyek kurang lebih seperti berikut:

```text
Analisis-Sentiment-Komentar-Ecomm/
│
├── app.py
├── inference.py
├── preprocessing.py
├── requirements.txt
│
├── checkpoints/
│   ├── lstm/
│   │   └── best_model.keras
│   │
│   ├── cnn-bilstm/
│   │   └── best_model.keras
│   │
│   ├── indobert/
│   │   └── best_model/
│   │       ├── config.json
│   │       ├── model.safetensors
│   │       └── ...
│   │
│   └── tokenizer.pkl
│
└── ...
```

**Catatan:** Folder `checkpoints` berisi model hasil pelatihan yang diperlukan untuk menjalankan inferensi. Pastikan file model tersedia secara lokal sebelum menjalankan aplikasi.

### Persyaratan

Pastikan perangkat sudah memiliki:

- Python **3.13.2**
- Pip (Python Package Installer)
- Git
- Checkpoint ketiga model yang diperlukan untuk inferensi.

### Cara Menjalankan Aplikasi

**1. Instal Python 3.13.2**

Unduh Python 3.13.2 melalui halaman resmi berikut:

https://www.python.org/downloads/release/python-3132/

Pada proses instalasi Windows, pastikan opsi **Add Python to PATH** dicentang.

Setelah instalasi selesai, buka terminal dan periksa versi Python:

```powershell
py -3.13 --version
```

Pastikan versi Python yang muncul adalah 3.13.x.

**2. Clone repository**

```bash
git clone <URL_REPOSITORY>
```

Masuk ke direktori proyek:

```bash
cd Analisis-Sentiment-Komentar-Ecomm
```

**3. Buat virtual environment**

Gunakan Python 3.13 untuk membuat environment khusus proyek:

```powershell
py -3.13 -m venv .venv
```

**4. Aktifkan virtual environment**

Pada Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Jika berhasil, nama environment `.venv` akan muncul di awal baris terminal.

**5. Perbarui pip**

```powershell
python -m pip install --upgrade pip
```

**6. Install dependensi**

Pastikan virtual environment sudah aktif, kemudian jalankan:

```powershell
pip install -r requirements.txt
```

Proses ini akan memasang seluruh library yang diperlukan untuk menjalankan aplikasi, termasuk TensorFlow, Keras, PyTorch, Transformers, dan Gradio.

**7. Jalankan aplikasi**

Setelah seluruh dependensi berhasil dipasang:

```powershell
python app.py
```

**8. Buka demonstrasi**

Buka alamat lokal yang ditampilkan pada terminal untuk mengakses aplikasi demonstrasi melalui browser.

### Cara Menggunakan

<img src="assets\gambar_layar_utama.png" alt="gambar-layar-utama" width="400" height="300">

1. Masukkan komentar pelanggan berbahasa Indonesia pada kolom teks.
2. Klik tombol prediksi.
3. Sistem melakukan preprocessing terhadap komentar.
4. Ketiga model (LSTM, IndoBERT, dan CNN-BiLSTM) memproses komentar tersebut.
5. Hasil prediksi ditampilkan berupa kelas sentimen dan nilai confidence dari masing-masing model.