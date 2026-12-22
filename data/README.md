# Dataset Documentation - NeuroScan AI

## Sumber Dataset
- **Nama Dataset:** Brain Tumor MRI Dataset
- **Pemilik / Kurator:** Masoud Nickparvar
- **Sumber:** [Kaggle - Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

## Kelas Target
Dataset citra MRI otak ini terdiri dari 4 kelas klasifikasi:
1. `glioma` (Glioma)
2. `meningioma` (Meningioma)
3. `notumor` (No Tumor)
4. `pituitary` (Pituitary)

## Struktur Folder Lokal
Dataset mentah tidak diunggah ke repositori GitHub karena ukuran file yang besar dan telah diabaikan melalui `.gitignore`. Untuk menjalankan ulang proses *training* secara lokal, unduh dataset dari tautan Kaggle di atas lalu ekstrak ke dalam direktori berikut:

```text
data/
└── raw/
    ├── Training/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── notumor/
    │   └── pituitary/
    └── Testing/
        ├── glioma/
        ├── meningioma/
        ├── notumor/
        └── pituitary/