"""
Modul Ekstraksi Fitur HOG (Histogram of Oriented Gradients) - NeuroScan AI
Bertanggung jawab untuk:
1. Mendefinisikan parameter HOG yang optimal untuk citra MRI 128x128.
2. Mengekstrak fitur HOG satu gambar (digunakan saat training dan prediksi web).
3. Mengekstrak fitur seluruh split (train, val, test) secara hemat RAM (float32).
4. Menyimpan fitur terkompresi (.npz), konfigurasi JSON, dan visualisasi sampel HOG.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage import exposure
from skimage.feature import hog

from src.preprocessing import (
    CHARTS_DIR,
    CLASS_NAMES,
    IMG_SIZE,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    preprocess_image,
)

# ==============================================================================
# KONFIGURASI PARAMETER HOG UNTUK CITRA MRI (128x128)
# ==============================================================================
# Penjelasan dimensi vektor fitur:
# - Ukuran gambar  : 128 x 128 piksel
# - pixels_per_cell: (16, 16) -> menghasilkan grid 8 x 8 sel (habis dibagi tanpa sisa)
# - cells_per_block: (2, 2)   -> menghasilkan (8-2+1) x (8-2+1) = 7 x 7 = 49 blok
# - orientations   : 9 bin sudut gradien (0-180 derajat)
# - Total fitur    : 49 blok * 4 sel/blok * 9 orientasi = 1.764 fitur per gambar
HOG_PARAMS: Dict = {
    "orientations": 9,
    "pixels_per_cell": (16, 16),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": True,
}


def extract_hog_features(
    preprocessed_image: np.ndarray,
    visualize: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """
    Mengekstrak vektor fitur HOG dari citra grayscale hasil preprocess_image().
    Mengembalikan array 1D bertipe float32 (hemat memori).
    Jika visualize=True, mengembalikan tuple (features, hog_image_rescaled).
    """
    if preprocessed_image.ndim != 2:
        raise ValueError(
            f"Input HOG harus citra 2D grayscale, diterima shape: {preprocessed_image.shape}"
        )

    if visualize:
        features, hog_image = hog(
            preprocessed_image,
            orientations=HOG_PARAMS["orientations"],
            pixels_per_cell=HOG_PARAMS["pixels_per_cell"],
            cells_per_block=HOG_PARAMS["cells_per_block"],
            block_norm=HOG_PARAMS["block_norm"],
            transform_sqrt=HOG_PARAMS["transform_sqrt"],
            feature_vector=True,
            visualize=True,
            channel_axis=None,
        )
        hog_image_rescaled = exposure.rescale_intensity(
            hog_image, in_range=(0, 10)
        )
        return features.astype(np.float32), hog_image_rescaled.astype(np.float32)

    features = hog(
        preprocessed_image,
        orientations=HOG_PARAMS["orientations"],
        pixels_per_cell=HOG_PARAMS["pixels_per_cell"],
        cells_per_block=HOG_PARAMS["cells_per_block"],
        block_norm=HOG_PARAMS["block_norm"],
        transform_sqrt=HOG_PARAMS["transform_sqrt"],
        feature_vector=True,
        visualize=False,
        channel_axis=None,
    )
    return features.astype(np.float32)


def extract_split_features(
    df_split: pd.DataFrame, split_name: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mengekstrak fitur HOG untuk satu subset data (train / val / test) secara streaming.
    Citra dibaca dan diproses satu per satu agar tidak menumpuk di RAM.
    """
    n_samples = len(df_split)
    if n_samples == 0:
        raise ValueError(f"Subset '{split_name}' kosong!")

    # Ambil 1 sampel pertama untuk mengetahui panjang vektor fitur secara dinamis
    first_path = PROJECT_ROOT / df_split.iloc[0]["filepath"]
    first_img = preprocess_image(first_path)
    first_feat = extract_hog_features(first_img, visualize=False)
    n_features = first_feat.shape[0]

    # Pre-alokasi array float32 agar efisien di memori (tanpa list append raksasa)
    X = np.empty((n_samples, n_features), dtype=np.float32)
    y = df_split["label_id"].to_numpy(dtype=np.int32)
    X[0] = first_feat

    start_time = time.perf_counter()
    for idx in range(1, n_samples):
        img_path = PROJECT_ROOT / df_split.iloc[idx]["filepath"]
        img_arr = preprocess_image(img_path)
        X[idx] = extract_hog_features(img_arr, visualize=False)

        if (idx + 1) % 1000 == 0 or (idx + 1) == n_samples:
            elapsed = time.perf_counter() - start_time
            print(
                f"      [{split_name.upper():<5}] {idx + 1:>5}/{n_samples} gambar "
                f"selesai ({elapsed:.1f} detik)"
            )

    # Validasi numerik: pastikan tidak ada NaN atau Inf
    if not np.isfinite(X).all():
        raise ValueError(
            f"Ditemukan nilai NaN atau Inf pada fitur HOG subset '{split_name}'!"
        )

    return X, y


def save_hog_sample_visualization(
    df_splits: pd.DataFrame, output_path: Path
) -> None:
    """
    Membuat gambar perbandingan citra MRI asli (grayscale 128x128) dan
    visualisasi gradien HOG untuk 1 contoh dari masing-masing 4 kelas.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, len(CLASS_NAMES), figsize=(13, 6.5), dpi=150)
    fig.patch.set_facecolor("#0A1128")

    for col_idx, class_name in enumerate(CLASS_NAMES):
        sample_row = df_splits[df_splits["label"] == class_name].iloc[0]
        img_path = PROJECT_ROOT / sample_row["filepath"]
        img_arr = preprocess_image(img_path)
        _, hog_vis = extract_hog_features(img_arr, visualize=True)

        # Baris atas: Citra MRI setelah preprocessing
        ax_top = axes[0, col_idx]
        ax_top.imshow(img_arr, cmap="gray")
        ax_top.set_title(
            f"{class_name}\n(MRI Grayscale 128x128)",
            color="#F8FAFC",
            fontsize=10,
            fontweight="bold",
            pad=8,
        )
        ax_top.axis("off")

        # Baris bawah: Peta orientasi gradien HOG
        ax_bot = axes[1, col_idx]
        ax_bot.imshow(hog_vis, cmap="inferno")
        ax_bot.set_title(
            "Representasi Fitur HOG",
            color="#00D4FF",
            fontsize=9.5,
            pad=6,
        )
        ax_bot.axis("off")

    fig.suptitle(
        "Visualisasi Ekstraksi Fitur Histogram of Oriented Gradients (HOG) per Kelas",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    print("=" * 65)
    print("NEUROSCAN AI - EKSTRAKSI FITUR HOG (HISTOGRAM OF ORIENTED GRADIENTS)")
    print("=" * 65)

    splits_csv_path = PROCESSED_DATA_DIR / "dataset_splits.csv"
    if not splits_csv_path.exists():
        raise FileNotFoundError(
            f"File {splits_csv_path} tidak ditemukan. "
            "Jalankan 'python -m src.preprocessing' terlebih dahulu!"
        )

    df_splits = pd.read_csv(splits_csv_path)
    print(f"[1/4] Metadata split dimuat: {len(df_splits)} gambar total.")

    total_start = time.perf_counter()

    print("[2/4] Mengekstrak fitur HOG per split (streaming float32)...")
    X_train, y_train = extract_split_features(
        df_splits[df_splits["split"] == "train"].reset_index(drop=True), "train"
    )
    X_val, y_val = extract_split_features(
        df_splits[df_splits["split"] == "val"].reset_index(drop=True), "val"
    )
    X_test, y_test = extract_split_features(
        df_splits[df_splits["split"] == "test"].reset_index(drop=True), "test"
    )

    total_elapsed = time.perf_counter() - total_start
    total_ram_mb = (X_train.nbytes + X_val.nbytes + X_test.nbytes) / (1024 * 1024)

    # Simpan matriks fitur terkompresi (.npz)
    features_path = PROCESSED_DATA_DIR / "hog_features.npz"
    print(f"\n[3/4] Menyimpan matriks fitur HOG ke: {features_path.relative_to(PROJECT_ROOT)}")
    np.savez_compressed(
        features_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    file_size_mb = features_path.stat().st_size / (1024 * 1024)

    # Simpan metadata konfigurasi HOG aktual
    hog_config_summary = {
        "image_size": list(IMG_SIZE),
        "hog_parameters": {
            "orientations": HOG_PARAMS["orientations"],
            "pixels_per_cell": list(HOG_PARAMS["pixels_per_cell"]),
            "cells_per_block": list(HOG_PARAMS["cells_per_block"]),
            "block_norm": HOG_PARAMS["block_norm"],
            "transform_sqrt": HOG_PARAMS["transform_sqrt"],
        },
        "feature_vector_length": int(X_train.shape[1]),
        "dtype": str(X_train.dtype),
        "shapes": {
            "X_train": list(X_train.shape),
            "X_val": list(X_val.shape),
            "X_test": list(X_test.shape),
        },
        "memory_in_ram_mb": round(total_ram_mb, 2),
        "compressed_file_mb": round(file_size_mb, 2),
        "extraction_time_seconds": round(total_elapsed, 2),
    }

    config_path = RESULTS_DIR / "hog_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(hog_config_summary, f, indent=4)

    # Buat visualisasi sampel HOG per kelas
    vis_path = CHARTS_DIR / "hog_sample_visualization.png"
    print(f"[4/4] Membuat visualisasi sampel HOG ke: {vis_path.relative_to(PROJECT_ROOT)}")
    save_hog_sample_visualization(df_splits, vis_path)

    print("\n--- RINGKASAN EKSTRAKSI FITUR HOG ---")
    print(f"Panjang vektor fitur per gambar : {X_train.shape[1]} fitur ({X_train.dtype})")
    print(f"Shape X_train                   : {X_train.shape}")
    print(f"Shape X_val                     : {X_val.shape}")
    print(f"Shape X_test                    : {X_test.shape}")
    print(f"Total penggunaan RAM fitur      : {total_ram_mb:.2f} MB")
    print(f"Ukuran file hog_features.npz    : {file_size_mb:.2f} MB")
    print(f"Total waktu ekstraksi           : {total_elapsed:.2f} detik")
    print("=" * 65)
    print("SELESAI: Fitur HOG siap digunakan untuk SVM dan Random Forest!")
    print("=" * 65)


if __name__ == "__main__":
    main()