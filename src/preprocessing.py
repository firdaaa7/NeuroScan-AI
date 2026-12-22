"""
Modul Preprocessing dan Audit Dataset - NeuroScan AI
Bertanggung jawab untuk:
1. Validasi struktur folder & deteksi gambar korup.
2. Deteksi duplikat persis (SHA-256) dan kembar visual (Perceptual dHash).
3. Audit kebocoran data (data leakage) pada split bawaan dataset.
4. Pembagian Stratified Group Split (70% Train, 15% Validation, 15% Test).
5. Fungsi standar preprocessing citra MRI untuk training dan inferensi web.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

# ==============================================================================
# KONFIGURASI GLOBAL PROYEK
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

# Ukuran citra standar untuk ekstraksi fitur HOG (optimal antara detail & RAM)
IMG_SIZE: Tuple[int, int] = (128, 128)
RANDOM_STATE: int = 42

# Urutan kelas kanonis yang digunakan di seluruh pipeline dan aplikasi web
CLASS_NAMES: List[str] = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
LABEL_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_LABEL: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

FOLDER_NORMALIZATION_MAP: Dict[str, str] = {
    "glioma": "Glioma",
    "glioma_tumor": "Glioma",
    "meningioma": "Meningioma",
    "meningioma_tumor": "Meningioma",
    "notumor": "No Tumor",
    "no_tumor": "No Tumor",
    "no tumor": "No Tumor",
    "pituitary": "Pituitary",
    "pituitary_tumor": "Pituitary",
}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ==============================================================================
# FUNGSI UTILITAS HASHING & PREPROCESSING CITRA
# ==============================================================================
def compute_sha256(file_path: Path) -> str:
    """Menghitung hash SHA-256 dari byte mentah file untuk deteksi exact duplicate."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(pil_image: Image.Image, hash_size: int = 8) -> str:
    """
    Menghitung perceptual difference hash (dHash 64-bit).
    Mendeteksi gambar yang secara visual identik atau hanya berbeda kompresi/ukuran.
    """
    gray = pil_image.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bit_string = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bit_string, 2):0{hash_size * hash_size // 4}x}"


def preprocess_image(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    img_size: Tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """
    Tahapan preprocessing standar citra MRI untuk training maupun prediksi web:
    1. Membaca gambar dari path, objek PIL Image, atau array NumPy.
    2. Konversi ke Grayscale (citra MRI pada dasarnya intensitas keabuan 1 kanal).
    3. Resize ke ukuran seragam (128x128) menggunakan INTER_AREA agar detail tetap tajam.
    4. Normalisasi intensitas piksel ke rentang [0.0, 1.0] dengan tipe float32 (hemat RAM).
    """
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            gray = np.asarray(img.convert("L"), dtype=np.uint8)
    elif isinstance(image_input, Image.Image):
        gray = np.asarray(image_input.convert("L"), dtype=np.uint8)
    elif isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                gray = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
            elif arr.shape[2] == 3:
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            else:
                gray = arr[:, :, 0]
        elif arr.ndim == 2:
            gray = arr
        else:
            raise ValueError(f"Dimensi citra tidak valid: {arr.shape}")
        if gray.dtype != np.uint8:
            if gray.max() <= 1.0:
                gray = (gray * 255.0).clip(0, 255).astype(np.uint8)
            else:
                gray = gray.clip(0, 255).astype(np.uint8)
    else:
        raise TypeError(f"Tipe input gambar tidak didukung: {type(image_input)}")

    resized = cv2.resize(gray, img_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


# ==============================================================================
# AUDIT DATASET & STRATIFIED GROUP SPLIT
# ==============================================================================
def scan_raw_dataset(raw_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    """
    Memindai seluruh gambar di data/raw/, memeriksa validitas setiap file,
    dan menghitung hash SHA-256 serta dHash secara streaming (hemat RAM).
    """
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Folder dataset mentah tidak ditemukan di: {raw_dir}. "
            "Pastikan dataset Kaggle sudah diekstrak ke data/raw/."
        )

    records = []
    corrupted_files = []

    all_files = sorted(raw_dir.rglob("*"))
    for file_path in all_files:
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in VALID_EXTENSIONS:
            continue

        folder_name = file_path.parent.name.strip().lower()
        if folder_name not in FOLDER_NORMALIZATION_MAP:
            continue

        canonical_label = FOLDER_NORMALIZATION_MAP[folder_name]

        # Menentukan asal folder bawaan (Training / Testing / Unknown)
        parts_lower = [p.lower() for p in file_path.parts]
        if "training" in parts_lower:
            original_split = "Training"
        elif "testing" in parts_lower:
            original_split = "Testing"
        else:
            original_split = "Other"

        # Validasi file gambar (deteksi file korup) + hitung hash
        try:
            with Image.open(file_path) as img:
                img.load()  # Memaksa decode seluruh piksel untuk deteksi file korup
                width, height = img.size
                if width == 0 or height == 0:
                    raise ValueError("Dimensi gambar nol")
                dhash = compute_dhash(img)
            file_hash = compute_sha256(file_path)

            rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
            records.append(
                {
                    "filepath": rel_path,
                    "filename": file_path.name,
                    "original_split": original_split,
                    "label": canonical_label,
                    "label_id": LABEL_TO_ID[canonical_label],
                    "width": width,
                    "height": height,
                    "file_hash": file_hash,
                    "dhash": dhash,
                }
            )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            corrupted_files.append(f"{file_path.as_posix()} ({exc})")

    df = pd.DataFrame(records)
    return df, corrupted_files


def audit_and_split_dataset(
    df_raw: pd.DataFrame, corrupted_files: List[str]
) -> Tuple[pd.DataFrame, Dict]:
    """
    Melakukan audit duplikat & leakage bawaan, membersihkan duplikat persis serta
    konflik label, lalu membagi data dengan StratifiedGroupKFold (70/15/15).
    """
    if df_raw.empty:
        raise RuntimeError(
            "Tidak ada gambar MRI valid yang ditemukan di data/raw/. "
            "Periksa kembali struktur folder hasil ekstrak."
        )

    total_raw_valid = len(df_raw)
    raw_class_counts = (
        df_raw["label"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
    )
    raw_split_counts = df_raw["original_split"].value_counts().to_dict()

    # 1. Audit kebocoran (leakage) pada split bawaan Kaggle (Training vs Testing)
    train_orig = df_raw[df_raw["original_split"] == "Training"]
    test_orig = df_raw[df_raw["original_split"] == "Testing"]

    raw_exact_leakage = len(
        set(train_orig["file_hash"]).intersection(set(test_orig["file_hash"]))
    )
    raw_visual_leakage = len(
        set(train_orig["dhash"]).intersection(set(test_orig["dhash"]))
    )

    # 2. Hapus duplikat persis (exact byte duplicates berdasarkan SHA-256)
    exact_dup_count = int(df_raw.duplicated(subset=["file_hash"], keep="first").sum())
    df_clean = df_raw.drop_duplicates(subset=["file_hash"], keep="first").copy()

    # 3. Periksa konflik label pada gambar yang memiliki dHash identik
    dhash_label_nunique = df_clean.groupby("dhash")["label"].nunique()
    conflicting_dhashes = set(dhash_label_nunique[dhash_label_nunique > 1].index)
    conflicting_rows_removed = int(df_clean["dhash"].isin(conflicting_dhashes).sum())
    if conflicting_rows_removed > 0:
        df_clean = df_clean[~df_clean["dhash"].isin(conflicting_dhashes)].copy()

    # Hitung berapa banyak gambar kembar visual (dHash sama, file berbeda) yang dikelompokkan
    unique_dhash_groups = int(df_clean["dhash"].nunique())
    visual_near_dup_images = len(df_clean) - unique_dhash_groups

    df_clean = df_clean.reset_index(drop=True)

    # 4. Stratified Group Split: 20 fold -> 14 Train (70%), 3 Val (15%), 3 Test (15%)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=RANDOM_STATE)
    df_clean["split"] = ""

    for fold_idx, (_, fold_test_idx) in enumerate(
        sgkf.split(df_clean, df_clean["label_id"], groups=df_clean["dhash"])
    ):
        if fold_idx < 14:
            split_name = "train"
        elif fold_idx < 17:
            split_name = "val"
        else:
            split_name = "test"
        df_clean.loc[fold_test_idx, "split"] = split_name

    # 5. Verifikasi ketat (Assertions): 0 kebocoran antar split
    assert (df_clean["split"] != "").all(), "Ada sampel yang belum mendapat label split!"

    train_df = df_clean[df_clean["split"] == "train"]
    val_df = df_clean[df_clean["split"] == "val"]
    test_df = df_clean[df_clean["split"] == "test"]

    assert len(set(train_df["file_hash"]) & set(val_df["file_hash"])) == 0
    assert len(set(train_df["file_hash"]) & set(test_df["file_hash"])) == 0
    assert len(set(val_df["file_hash"]) & set(test_df["file_hash"])) == 0

    assert len(set(train_df["dhash"]) & set(val_df["dhash"])) == 0
    assert len(set(train_df["dhash"]) & set(test_df["dhash"])) == 0
    assert len(set(val_df["dhash"]) & set(test_df["dhash"])) == 0

    # Susun ringkasan statistik aktual
    split_distribution = {}
    for split_name in ["train", "val", "test"]:
        subset = df_clean[df_clean["split"] == split_name]
        split_distribution[split_name] = {
            "total": int(len(subset)),
            "per_class": subset["label"]
            .value_counts()
            .reindex(CLASS_NAMES, fill_value=0)
            .to_dict(),
        }

    final_class_counts = (
        df_clean["label"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
    )

    summary = {
        "image_size": list(IMG_SIZE),
        "color_mode": "Grayscale (1 channel)",
        "normalization": "Min-Max [0.0, 1.0] float32",
        "classes": CLASS_NAMES,
        "raw_total_valid_images": int(total_raw_valid),
        "corrupted_images_count": int(len(corrupted_files)),
        "raw_original_splits": raw_split_counts,
        "raw_class_counts": raw_class_counts,
        "raw_kaggle_split_leakage": {
            "exact_hash_overlap": int(raw_exact_leakage),
            "visual_dhash_overlap": int(raw_visual_leakage),
        },
        "cleaning": {
            "exact_duplicates_removed": int(exact_dup_count),
            "conflicting_label_images_removed": int(conflicting_rows_removed),
            "unique_visual_groups_dhash": int(unique_dhash_groups),
            "grouped_near_duplicate_images": int(visual_near_dup_images),
        },
        "final_total_images": int(len(df_clean)),
        "final_class_counts": final_class_counts,
        "splits": split_distribution,
        "post_split_leakage_verified_zero": True,
    }

    return df_clean, summary


def save_class_distribution_chart(df_clean: pd.DataFrame, output_path: Path) -> None:
    """Menyimpan grafik distribusi jumlah gambar per kelas pada Train, Val, dan Test."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = (
        df_clean.groupby(["label", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=CLASS_NAMES, columns=["train", "val", "test"], fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    fig.patch.set_facecolor("#0A1128")
    ax.set_facecolor("#0F1B3D")

    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    bars_train = ax.bar(
        x - width, counts["train"], width, label="Train (70%)", color="#00D4FF"
    )
    bars_val = ax.bar(
        x, counts["val"], width, label="Validation (15%)", color="#3B82F6"
    )
    bars_test = ax.bar(
        x + width, counts["test"], width, label="Test (15%)", color="#818CF8"
    )

    for bars in (bars_train, bars_val, bars_test):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{int(height)}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="#E2E8F0",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_title(
        "Distribusi Citra MRI per Kelas (Stratified Group Split)",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Kelas Target", color="#CBD5E1", fontsize=11)
    ax.set_ylabel("Jumlah Citra", color="#CBD5E1", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, color="#F8FAFC", fontsize=10)
    ax.tick_params(axis="y", colors="#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="#94A3B8")
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#334155")

    legend = ax.legend(
        frameon=True, facecolor="#0A1128", edgecolor="#334155", labelcolor="#F8FAFC"
    )
    legend.get_frame().set_alpha(0.85)

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    print("=" * 65)
    print("NEUROSCAN AI - AUDIT DATASET & PREPROCESSING PIPELINE")
    print("=" * 65)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Memindai folder dataset mentah di: {RAW_DATA_DIR}")
    df_raw, corrupted_files = scan_raw_dataset(RAW_DATA_DIR)
    print(f"      - Gambar valid terbaca : {len(df_raw)}")
    print(f"      - Gambar korup/rusak   : {len(corrupted_files)}")

    print("[2/4] Melakukan audit duplikat, leakage, dan Stratified Group Split...")
    df_clean, summary = audit_and_split_dataset(df_raw, corrupted_files)

    print("\n--- HASIL AUDIT DATASET AKTUAL ---")
    print(f"Total gambar mentah valid            : {summary['raw_total_valid_images']}")
    print(f"Distribusi split bawaan Kaggle       : {summary['raw_original_splits']}")
    print(
        f"Overlap bawaan Kaggle (Exact SHA256) : "
        f"{summary['raw_kaggle_split_leakage']['exact_hash_overlap']} hash"
    )
    print(
        f"Overlap bawaan Kaggle (Visual dHash) : "
        f"{summary['raw_kaggle_split_leakage']['visual_dhash_overlap']} grup"
    )
    print(
        f"Duplikat persis dihapus              : "
        f"{summary['cleaning']['exact_duplicates_removed']}"
    )
    print(
        f"Konflik label dihapus                : "
        f"{summary['cleaning']['conflicting_label_images_removed']}"
    )
    print(f"Total gambar bersih siap dipakai     : {summary['final_total_images']}")
    print(f"Distribusi kelas akhir               : {summary['final_class_counts']}")
    print("\nPembagian Stratified Group Split (Zero Leakage Verified):")
    for sp in ("train", "val", "test"):
        info = summary["splits"][sp]
        print(f"  - {sp.upper():<5}: {info['total']:>4} gambar | {info['per_class']}")

    # Simpan dataset splits & summary JSON
    splits_csv_path = PROCESSED_DATA_DIR / "dataset_splits.csv"
    summary_json_path = RESULTS_DIR / "dataset_summary.json"
    chart_path = CHARTS_DIR / "class_distribution.png"

    print(f"\n[3/4] Menyimpan metadata split ke: {splits_csv_path.relative_to(PROJECT_ROOT)}")
    df_clean.to_csv(splits_csv_path, index=False)

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"      Menyimpan ringkasan JSON ke: {summary_json_path.relative_to(PROJECT_ROOT)}")

    print(f"[4/4] Membuat grafik distribusi kelas ke: {chart_path.relative_to(PROJECT_ROOT)}")
    save_class_distribution_chart(df_clean, chart_path)

    # Uji cepat fungsi preprocess_image pada 1 gambar sampel
    sample_path = PROJECT_ROOT / df_clean.iloc[0]["filepath"]
    sample_arr = preprocess_image(sample_path)
    print(
        f"\nVerifikasi preprocess_image() -> shape: {sample_arr.shape}, "
        f"dtype: {sample_arr.dtype}, min: {sample_arr.min():.3f}, max: {sample_arr.max():.3f}"
    )
    print("=" * 65)
    print("SELESAI: Audit dataset & split tanpa data leakage berhasil dibuat!")
    print("=" * 65)


if __name__ == "__main__":
    main()