# Analisis Kinerja Algoritma Naive Bayes, SVM, dan Random Forest dengan Integrasi Fitur Teks dan Sumber dalam Deteksi Hoaks (Studi Kasus Bahasa Indonesia)

Repositori Tugas Akhir Program Studi Sistem dan Teknologi Informasi, Sekolah Teknik Elektro dan Informatika (STEI), Institut Teknologi Bandung (ITB).

- **Penulis:** Muhammad Nurul Hakim (18222097)
- **Pembimbing:** Dr. Riza Satria Perdana, S.T., M.T.

## Ringkasan Penelitian

Repositori ini memuat kode konstruksi korpus, *pipeline* eksperimen komparatif 12 kombinasi (2 representasi teks x 3 algoritma klasifikasi x 2 skenario fitur), artefak model terlatih (`.pkl`), purwarupa antarmuka pengujian berbasis Streamlit, serta berkas sumber LaTeX laporan Tugas Akhir.

- **Korpus utama siap latih:** 21.902 artikel berita berbahasa Indonesia (9.778 hoaks / 44,64% dan 12.124 non-hoaks / 55,36%) dari tiga domain (`kompas.com`, `turnbackhoax.id`, `republika.co.id`) setelah *preprocessing* PySastrawi dan penyaringan dokumen `< 15` token.
- **Representasi fitur:** Leksikal TF-IDF (`max_features=10000`, `ngram_range=(1, 2)`, `sublinear_tf=True`) dan Semantik *pre-trained* FastText `cc.id.300` (300 dimensi berbasis *mean pooling*).
- **Skenario fitur:** S1 (fitur teks murni) dan S2 (fitur teks + *One-Hot Encoding* domain sumber berita yang di-*fit* di dalam setiap *training fold*).
- **Algoritma klasifikasi:** Naive Bayes adaptif (Multinomial NB untuk TF-IDF; Gaussian NB untuk FastText), SVM (kernel RBF), dan Random Forest, dievaluasi menggunakan *Stratified 10-Fold Cross-Validation* (*macro averaging*).

## Ringkasan Hasil Eksperimen Utama (Skenario S1 - Teks Murni)

| Representasi | Algoritma | F1-Score Macro (%) | Waktu 10-Fold (s) |
| :--- | :--- | :---: | :---: |
| TF-IDF | Multinomial NB | 94,18 ± 0,44 | 0,4 |
| TF-IDF | **SVM-RBF** | **96,91 ± 0,33** | 3.484,1 |
| TF-IDF | Random Forest | 94,72 ± 0,37 | 254,2 |
| FastText | Gaussian NB | 74,71 ± 0,68 | 3,3 |
| FastText | SVM-RBF | 92,73 ± 0,30 | 513,3 |
| FastText | Random Forest | 89,49 ± 0,54 | 424,2 |

> Integrasi fitur sumber berita pada S2 meningkatkan *F1-Score* hingga 99,92% (SVM-RBF TF-IDF), namun eksperimen kontrol tiga tingkat homogenitas domain membuktikan bahwa lonjakan tersebut dipicu oleh *confounding bias* dan *shortcut learning*. Oleh karena itu, Skenario S1 (teks murni) ditetapkan sebagai konfigurasi yang lebih valid untuk generalisasi berita baru.

## Struktur Berkas Utama

```text
.
├── labeling_dataset.ipynb      # Konstruksi dan pelabelan korpus gabungan (result_dataset_1.csv)
├── implementasi_TA.ipynb       # Pipeline eksperimen komparatif 10-Fold CV dan ekspor artefak .pkl
├── app_gui.py                  # Purwarupa antarmuka pengujian berita berbasis Streamlit
├── requirements.txt            # Daftar pustaka Python beserta versinya
├── model_config_tfidf.pkl      # Konfigurasi mode representasi TF-IDF
├── model_hoax_tfidf.pkl        # Model Random Forest terlatih (TF-IDF)
├── vectorizer.pkl              # TfidfVectorizer terlatih (10.000 fitur)
├── model_config_fasttext.pkl   # Konfigurasi mode representasi FastText
├── model_hoax_fasttext.pkl     # Model Random Forest terlatih (FastText)
├── ohe_source.pkl              # OneHotEncoder domain sumber (handle_unknown='ignore')
├── Dataset/                    # Korpus utama (result_dataset_1.csv) dan 2 korpus kontrol
└── TA.tex, Bab I--VII, ...     # Berkas sumber LaTeX laporan Tugas Akhir
```

## Instalasi dan Penggunaan

### 1. Instalasi Dependensi Python (Python 3.12+)

```bash
pip install -r requirements.txt
```

### 2. Unduh Model *Pre-trained* FastText Bahasa Indonesia (Khusus Mode FastText)

Berkas biner penuh `cc.id.300.bin` (~7,24 GB / 6,74 GiB) tidak disertakan di repositori ini karena melebihi batas ukuran berkas GitHub. Untuk menjalankan eksperimen atau purwarupa GUI pada mode **FastText**:

1. Unduh berkas `cc.id.300.bin.gz` dari halaman resmi FastText:
   https://fasttext.cc/docs/en/crawl-vectors.html (tautan langsung: `https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.id.300.bin.gz`).
2. Ekstrak arsip `.gz` tersebut hingga menghasilkan berkas `cc.id.300.bin`.
3. Letakkan `cc.id.300.bin` langsung di direktori root repositori ini (sejajar dengan `app_gui.py` dan `implementasi_TA.ipynb`).

> Mode **TF-IDF** pada purwarupa GUI dapat dijalankan langsung tanpa mengunduh `cc.id.300.bin`.

### 3. Menjalankan Purwarupa Antarmuka (Streamlit)

```bash
streamlit run app_gui.py
```

Antarmuka mendukung pemilihan mode secara waktu nyata: **TF-IDF**, **FastText**, atau **Bandingkan Keduanya (TF-IDF vs FastText)** apabila `cc.id.300.bin` tersedia di direktori root.

### 4. Mereproduksi Eksperimen

1. Buka `implementasi_TA.ipynb` pada Jupyter Notebook atau VS Code.
2. Atur kunci `CONFIG['text_representation']` ke `'tfidf'` atau `'fasttext'`.
3. Jalankan seluruh sel secara berurutan untuk mereproduksi evaluasi *Stratified 10-Fold Cross-Validation*, visualisasi hasil, dan ekspor ulang artefak `.pkl`.
