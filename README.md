# NeuroScan AI — Brain MRI Classification (Classical Machine Learning)

> **Aplikasi Web Klasifikasi Citra MRI Otak** menggunakan **Machine Learning Klasik** (**HOG + SVM** dan **HOG + Random Forest**) dengan antarmuka modern **Dark Navy Futuristic Glassmorphism** berbasis Streamlit.

**Live Demo:** `[Akan diperbarui dengan tautan Streamlit Community Cloud pada Tahap 17]`

---

## Ringkasan Proyek

**NeuroScan AI** dikembangkan untuk keperluan edukasi, penelitian akademik, dan demonstrasi mata kuliah Pembelajaran Mesin. Proyek ini secara khusus menerapkan pendekatan **Machine Learning klasik** (tanpa arsitektur Deep Learning seperti CNN/ResNet) untuk mengklasifikasikan citra MRI otak ke dalam **4 kategori**:
- **Glioma**
- **Meningioma**
- **Pituitary**
- **No Tumor**

Seluruh eksperimen—mulai dari audit integritas dataset, ekstraksi fitur **Histogram of Oriented Gradients (HOG)**, *hyperparameter tuning* dengan **3-Fold Stratified Cross-Validation**, hingga evaluasi akhir pada *Test Set* yang steril—dijalankan secara lokal dan ditampilkan secara transparan di dalam aplikasi web.

---

## Fitur Utama Aplikasi Web

1. **Dashboard**: Ringkasan proyek, telemetri dataset & model aktual, arsitektur algoritma, distribusi kelas interaktif, dan laporan *data hygiene*.
2. **Brain Classification**: Antarmuka *drag-and-drop* unggah citra MRI, pemilihan model aktif (**HOG + SVM** atau **HOG + Random Forest**), inferensi *real-time*, grafik distribusi probabilitas 4 kelas, penjelasan metodologi skor *confidence* (*Platt Scaling* vs *Ensemble Voting*), dan **Feature Extraction Inspector** (citra *grayscale* + peta gradien HOG).
3. **Model Comparison**: Perbandingan objektif *head-to-head* kedua model, grafik metrik Macro Average & per kelas, *Confusion Matrix* interaktif berdampingan, perbandingan waktu komputasi, serta log hasil *GridSearchCV*.
4. **Prediction History**: Pencatatan otomatis riwayat klasifikasi citra, filter model/kelas, pencarian nama file, visualisasi distribusi prediksi, dan ekspor log ke format CSV.
5. **About Project**: Dokumentasi *end-to-end pipeline*, referensi dataset, konfigurasi aktual, *tech stack*, dan batasan teknis AI medis.

---

## Sumber Dataset & Audit Integritas Data

- **Nama Dataset:** Brain Tumor MRI Dataset
- **Kurator / Sumber:** [Masoud Nickparvar — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- **Dokumentasi Lokal:** Lihat [`data/README.md`](data/README.md)

Untuk menjamin evaluasi yang adil dan bebas dari *data leakage*, dilakukan audit otomatis menggunakan *hash* byte (**SHA-256**) dan *perceptual difference hash* (**dHash**), diikuti pembagian ulang menggunakan **Stratified Group Split (70% Train / 15% Validation / 15% Test)**:

| Parameter Audit Dataset | Hasil Aktual |
| :--- | :---: |
| Total Citra Mentah Valid | **7,200** |
| Citra Korup / Rusak | **0** |
| Overlap Bawaan Split Kaggle (Exact SHA-256 / Visual dHash) | **0 hash / 284 grup** |
| Duplikat Persis Dihapus | **187** |
| Konflik Label Dihapus | **7** |
| Total Citra Bersih Digunakan | **7,006** |
| Pembagian Akhir (Train / Validation / Test) | **4,906 / 1,050 / 1,050** |
| Kebocoran Data Pasca-Split (*Post-Split Leakage*) | **0 (Terverifikasi)** |

![Distribusi Kelas MRI](results/charts/class_distribution.png)

---

## Metodologi Machine Learning Klasik

### 1. Preprocessing Citra (`src/preprocessing.py`)
- Konversi citra MRI ke **Grayscale (1 kanal)**.
- *Resize* seragam ke **128 × 128 piksel** menggunakan interpolasi `cv2.INTER_AREA`.
- Normalisasi intensitas piksel ke rentang **[0.0, 1.0]** dengan tipe data `float32`.

### 2. Ekstraksi Fitur HOG (`src/feature_extraction.py`)
- **Orientations:** `9`
- **Pixels per Cell:** `(16, 16)`
- **Cells per Block:** `(2, 2)`
- **Block Normalization:** `L2-Hys` (`transform_sqrt=True`)
- **Panjang Vektor Fitur:** **1,764 fitur** per citra (`float32`), digunakan secara identik oleh kedua model.

![Visualisasi Sampel HOG](results/charts/hog_sample_visualization.png)

### 3. Model Klasifikasi & Hyperparameter Tuning (3-Fold Stratified CV, `scoring=f1_macro`)
- **HOG + SVM (`src/train_svm.py`)**: `Pipeline(StandardScaler + SVC)` dengan `class_weight="balanced"` dan kalibrasi probabilitas **Platt Scaling** (`probability=True`).
  - *Best Hyperparameters:* `C=10.0`, `gamma=scale`, `kernel=rbf`
  - *Best CV Macro F1:* **94.09%**
- **HOG + Random Forest (`src/train_random_forest.py`)**: `RandomForestClassifier` dengan `max_features="sqrt"` dan `class_weight="balanced"`.
  - *Best Hyperparameters:* `max_depth=None`, `min_samples_split=2`, `n_estimators=250`
  - *Best CV Macro F1:* **89.31%**

---

## Hasil Evaluasi Aktual pada Test Set (1,050 Citra)

### Perbandingan Metrik Keseluruhan & Efisiensi Komputasi

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Waktu Training Final | Rerata Waktu Prediksi | Ukuran Model |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HOG + SVM** | **93.43%** | 93.42% | 93.45% | **93.41%** | 85.58 dtk | 5.35 ms/citra | 22.85 MB |
| **HOG + Random Forest** | **87.43%** | 87.85% | 87.49% | **87.49%** | 12.82 dtk | 0.07 ms/citra | 4.26 MB |

**Kesimpulan Benchmark:** Model terbaik berdasarkan metrik utama **Macro F1-Score** pada *Test Set* adalah **HOG + SVM** dengan Macro F1 sebesar **93.41%** dan Accuracy sebesar **93.43%** (unggul **+5.92%** Macro F1 dan **+6.00%** Accuracy dibanding HOG + Random Forest).

### Rincian Performa per Kelas (Test Set)

| Kelas | SVM Precision | SVM Recall | SVM F1 | RF Precision | RF Recall | RF F1 | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Glioma** | 96.14% | 93.26% | **94.68%** | 95.28% | 83.15% | **88.80%** | 267 |
| **Meningioma** | 91.05% | 87.97% | **89.48%** | 80.83% | 80.83% | **80.83%** | 266 |
| **No Tumor** | 93.00% | 94.84% | **93.91%** | 91.67% | 91.67% | **91.67%** | 252 |
| **Pituitary** | 93.50% | 97.74% | **95.57%** | 83.61% | 94.34% | **88.65%** | 265 |

### Visualisasi Perbandingan & Confusion Matrix

| Perbandingan Metrik Macro | Perbandingan Efisiensi Waktu |
| :---: | :---: |
| ![Metrics Comparison](results/charts/metrics_comparison.png) | ![Time Comparison](results/charts/time_comparison.png) |

| Confusion Matrix — HOG + SVM | Confusion Matrix — HOG + Random Forest |
| :---: | :---: |
| ![SVM Confusion Matrix](results/confusion_matrix/svm_confusion_matrix.png) | ![RF Confusion Matrix](results/confusion_matrix/rf_confusion_matrix.png) |

---

## Struktur Direktori Proyek

```text
neuroscan-ai/
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema Dark Navy Streamlit
├── data/
│   └── README.md                   # Dokumentasi sumber dataset Kaggle
├── models/
│   ├── svm_model.pkl               # Model HOG + SVM terlatih (Joblib)
│   └── random_forest_model.pkl     # Model HOG + Random Forest terlatih (Joblib)
├── results/
│   ├── charts/                     # Grafik evaluasi & visualisasi HOG
│   ├── confusion_matrix/           # Gambar Confusion Matrix kedua model
│   ├── dataset_summary.json        # Laporan audit dataset & split aktual
│   ├── evaluation_summary.json     # Hasil evaluasi Test Set aktual
│   ├── hog_config.json             # Metadata konfigurasi fitur HOG
│   ├── metrics.csv                 # Tabel ringkasan metrik evaluasi
│   ├── svm_training_info.json      # Log CV & training HOG-SVM
│   └── rf_training_info.json       # Log CV & training HOG-Random Forest
├── src/
│   ├── views/
│   │   ├── classification.py       # Halaman 2: Brain Classification
│   │   ├── comparison.py           # Halaman 3: Model Comparison
│   │   ├── history.py              # Halaman 4: Prediction History
│   │   └── about.py                # Halaman 5: About Project
│   ├── preprocessing.py            # Audit data, leakage check, & preprocessing
│   ├── feature_extraction.py       # Ekstraksi fitur HOG (1.764 dimensi)
│   ├── train_svm.py                # Tuning & training HOG + SVM
│   ├── train_random_forest.py      # Tuning & training HOG + Random Forest
│   ├── evaluation.py               # Evaluasi Test Set & generator grafik
│   ├── prediction.py               # Pipeline inferensi & riwayat prediksi
│   ├── ui_styles.py                # Sistem desain Futuristic Glassmorphism
│   └── generate_readme.py          # Generator otomatis README.md
├── app.py                          # Entry point utama Streamlit (Dashboard + Routing)
├── requirements.txt                # Daftar dependensi Python
└── README.md                       # Dokumentasi utama proyek

## Catatan Medis & Etika (Disclaimer)

> PERINGATAN EDUKASI: NeuroScan AI dikembangkan semata-mata untuk tujuan edukasi, penelitian akademik, dan demonstrasi klasifikasi citra Machine Learning klasik (HOG-SVM & Random Forest). Hasil klasifikasi sistem ini BUKAN merupakan diagnosis medis dan tidak dapat menggantikan evaluasi dokter spesialis radiologi atau tenaga medis profesional.
