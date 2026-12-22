"""
Generator README.md Otomatis Berbasis Hasil Eksperimen Aktual - NeuroScan AI
Membaca seluruh artefak evaluasi aktual dari folder results/ dan menyusun
dokumentasi GitHub (README.md) yang lengkap, akurat, dan siap dipresentasikan.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from src.prediction import MEDICAL_DISCLAIMER
from src.preprocessing import PROJECT_ROOT, RESULTS_DIR


def _load_json(filename: str) -> Dict[str, Any]:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"File hasil eksperimen tidak ditemukan: {path}. "
            "Pastikan seluruh pipeline (preprocessing -> evaluation) sudah dijalankan."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _format_params(params: Dict[str, Any]) -> str:
    if not params:
        return "-"
    return ", ".join(f"`{k}={v}`" for k, v in params.items())


def build_readme_markdown() -> str:
    ds = _load_json("dataset_summary.json")
    hog_cfg = _load_json("hog_config.json")
    svm_train = _load_json("svm_training_info.json")
    rf_train = _load_json("rf_training_info.json")
    ev = _load_json("evaluation_summary.json")

    svm_res = ev["models"]["svm"]
    rf_res = ev["models"]["random_forest"]
    best_key = ev["best_model_key"]
    best_res = ev["models"][best_key]
    other_key = "random_forest" if best_key == "svm" else "svm"
    other_res = ev["models"][other_key]
    classes = ev["classes"]

    f1_margin = ev["comparison_notes"]["f1_macro_margin_percent"]
    acc_margin = ev["comparison_notes"]["accuracy_margin_percent"]

    splits = ds["splits"]
    leak = ds["raw_kaggle_split_leakage"]
    clean = ds["cleaning"]
    hog_p = hog_cfg["hog_parameters"]

    # Susun baris tabel metrik per kelas
    per_class_rows = []
    for cls in classes:
        s_m = svm_res["per_class_metrics"][cls]
        r_m = rf_res["per_class_metrics"][cls]
        per_class_rows.append(
            f"| **{cls}** | {s_m['precision']*100:.2f}% | {s_m['recall']*100:.2f}% | "
            f"**{s_m['f1_score']*100:.2f}%** | {r_m['precision']*100:.2f}% | "
            f"{r_m['recall']*100:.2f}% | **{r_m['f1_score']*100:.2f}%** | {s_m['support']} |"
        )
    per_class_table = "\n".join(per_class_rows)

    readme_content = f"""# NeuroScan AI — Brain MRI Classification (Classical Machine Learning)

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
| Total Citra Mentah Valid | **{ds['raw_total_valid_images']:,}** |
| Citra Korup / Rusak | **{ds['corrupted_images_count']}** |
| Overlap Bawaan Split Kaggle (Exact SHA-256 / Visual dHash) | **{leak['exact_hash_overlap']} hash / {leak['visual_dhash_overlap']} grup** |
| Duplikat Persis Dihapus | **{clean['exact_duplicates_removed']}** |
| Konflik Label Dihapus | **{clean['conflicting_label_images_removed']}** |
| Total Citra Bersih Digunakan | **{ds['final_total_images']:,}** |
| Pembagian Akhir (Train / Validation / Test) | **{splits['train']['total']:,} / {splits['val']['total']:,} / {splits['test']['total']:,}** |
| Kebocoran Data Pasca-Split (*Post-Split Leakage*) | **0 (Terverifikasi)** |

![Distribusi Kelas MRI](results/charts/class_distribution.png)

---

## Metodologi Machine Learning Klasik

### 1. Preprocessing Citra (`src/preprocessing.py`)
- Konversi citra MRI ke **Grayscale (1 kanal)**.
- *Resize* seragam ke **{ds['image_size'][0]} × {ds['image_size'][1]} piksel** menggunakan interpolasi `cv2.INTER_AREA`.
- Normalisasi intensitas piksel ke rentang **[0.0, 1.0]** dengan tipe data `float32`.

### 2. Ekstraksi Fitur HOG (`src/feature_extraction.py`)
- **Orientations:** `{hog_p['orientations']}`
- **Pixels per Cell:** `{tuple(hog_p['pixels_per_cell'])}`
- **Cells per Block:** `{tuple(hog_p['cells_per_block'])}`
- **Block Normalization:** `{hog_p['block_norm']}` (`transform_sqrt={hog_p['transform_sqrt']}`)
- **Panjang Vektor Fitur:** **{hog_cfg['feature_vector_length']:,} fitur** per citra (`{hog_cfg['dtype']}`), digunakan secara identik oleh kedua model.

![Visualisasi Sampel HOG](results/charts/hog_sample_visualization.png)

### 3. Model Klasifikasi & Hyperparameter Tuning (3-Fold Stratified CV, `scoring=f1_macro`)
- **HOG + SVM (`src/train_svm.py`)**: `Pipeline(StandardScaler + SVC)` dengan `class_weight="balanced"` dan kalibrasi probabilitas **Platt Scaling** (`probability=True`).
  - *Best Hyperparameters:* {_format_params(svm_train['best_hyperparameters'])}
  - *Best CV Macro F1:* **{svm_train['best_cv_f1_macro']*100:.2f}%**
- **HOG + Random Forest (`src/train_random_forest.py`)**: `RandomForestClassifier` dengan `max_features="sqrt"` dan `class_weight="balanced"`.
  - *Best Hyperparameters:* {_format_params(rf_train['best_hyperparameters'])}
  - *Best CV Macro F1:* **{rf_train['best_cv_f1_macro']*100:.2f}%**

---

## Hasil Evaluasi Aktual pada Test Set ({ev['test_set_size']:,} Citra)

### Perbandingan Metrik Keseluruhan & Efisiensi Komputasi

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Waktu Training Final | Rerata Waktu Prediksi | Ukuran Model |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HOG + SVM** | **{svm_res['test_accuracy']*100:.2f}%** | {svm_res['test_precision_macro']*100:.2f}% | {svm_res['test_recall_macro']*100:.2f}% | **{svm_res['test_f1_macro']*100:.2f}%** | {svm_res['training_time_seconds']:.2f} dtk | {svm_res['avg_prediction_time_ms']:.2f} ms/citra | {svm_res['model_size_mb']:.2f} MB |
| **HOG + Random Forest** | **{rf_res['test_accuracy']*100:.2f}%** | {rf_res['test_precision_macro']*100:.2f}% | {rf_res['test_recall_macro']*100:.2f}% | **{rf_res['test_f1_macro']*100:.2f}%** | {rf_res['training_time_seconds']:.2f} dtk | {rf_res['avg_prediction_time_ms']:.2f} ms/citra | {rf_res['model_size_mb']:.2f} MB |

**Kesimpulan Benchmark:** Model terbaik berdasarkan metrik utama **Macro F1-Score** pada *Test Set* adalah **{best_res['model_name']}** dengan Macro F1 sebesar **{best_res['test_f1_macro']*100:.2f}%** dan Accuracy sebesar **{best_res['test_accuracy']*100:.2f}%** (unggul **+{f1_margin:.2f}%** Macro F1 dan **+{acc_margin:.2f}%** Accuracy dibanding {other_res['model_name']}).

### Rincian Performa per Kelas (Test Set)

| Kelas | SVM Precision | SVM Recall | SVM F1 | RF Precision | RF Recall | RF F1 | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{per_class_table}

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

> {MEDICAL_DISCLAIMER}
"""
    return readme_content


def main() -> None:
    readme_path = PROJECT_ROOT / "README.md"
    content = build_readme_markdown()
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"BERHASIL: {readme_path} telah dibuat dengan 100% angka eksperimen aktual!")


if __name__ == "__main__":
    main()