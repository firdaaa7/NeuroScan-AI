"""
Modul Pelatihan & Hyperparameter Tuning Model HOG-SVM - NeuroScan AI
Bertanggung jawab untuk:
1. Memuat matriks fitur HOG hasil ekstraksi (X_train, y_train, X_val, y_val).
2. Menjalankan GridSearchCV (StratifiedKFold) dalam Pipeline (StandardScaler + SVC)
   untuk mencegah data leakage saat cross-validation.
3. Menguji kernel Linear dan RBF dengan variasi parameter C.
4. Melatih model SVM final dengan probability=True dan mencatat waktu training aktual.
5. Menyimpan model terkompresi (Joblib) ke models/svm_model.pkl serta log hasil ke JSON.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessing import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RESULTS_DIR,
)

MODELS_DIR = PROJECT_ROOT / "models"


def load_hog_features() -> Dict[str, np.ndarray]:
    """Memuat fitur HOG dari file .npz terkompresi."""
    features_path = PROCESSED_DATA_DIR / "hog_features.npz"
    if not features_path.exists():
        raise FileNotFoundError(
            f"File {features_path} tidak ditemukan. "
            "Jalankan 'python -m src.feature_extraction' terlebih dahulu!"
        )
    data = np.load(features_path)
    return {
        "X_train": data["X_train"],
        "y_train": data["y_train"],
        "X_val": data["X_val"],
        "y_val": data["y_val"],
    }


def main() -> None:
    print("=" * 68)
    print("NEUROSCAN AI - TRAINING & HYPERPARAMETER TUNING MODEL HOG-SVM")
    print("=" * 68)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat fitur HOG
    print("[1/4] Memuat matriks fitur HOG (X_train & X_val)...")
    data = load_hog_features()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    print(f"      - X_train : {X_train.shape} ({X_train.dtype})")
    print(f"      - X_val   : {X_val.shape} ({X_val.dtype})")

    # Batasi jumlah worker paralel maksimal 4 agar penggunaan RAM tetap aman di laptop
    n_jobs = max(1, min(4, (os.cpu_count() or 2) - 1))
    print(f"      - CPU worker paralel yang dipakai: {n_jobs}")

    # 2. Bangun Pipeline (StandardScaler wajib untuk SVM agar skala fitur seimbang)
    # Catatan: Saat GridSearchCV, probability=False agar proses tuning ~5x lebih cepat.
    base_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    class_weight="balanced",
                    cache_size=500,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # Ruang pencarian hyperparameter: membandingkan kernel Linear dan RBF
    param_grid: List[Dict] = [
        {
            "svm__kernel": ["linear"],
            "svm__C": [0.1, 1.0],
        },
        {
            "svm__kernel": ["rbf"],
            "svm__C": [1.0, 10.0],
            "svm__gamma": ["scale"],
        },
    ]

    cv_strategy = StratifiedKFold(
        n_splits=3, shuffle=True, random_state=RANDOM_STATE
    )

    print(
        "\n[2/4] Menjalankan GridSearchCV (3-Fold Stratified CV, scoring=f1_macro)..."
    )
    print("      Menguji 4 kombinasi kernel (Linear & RBF) x 3 fold = 12 fitting.")
    print("      Mohon tunggu, progres akan ditampilkan langsung di bawah:")

    tuning_start = time.perf_counter()
    grid_search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        cv=cv_strategy,
        scoring="f1_macro",
        n_jobs=n_jobs,
        verbose=2,
        refit=False,  # Kita akan melatih ulang model terbaik dengan probability=True
        return_train_score=False,
    )
    grid_search.fit(X_train, y_train)
    tuning_time_sec = time.perf_counter() - tuning_start

    # Kumpulkan hasil setiap kombinasi hyperparameter untuk dokumentasi eksperimen
    cv_summary = []
    for params, mean_score, std_score, mean_fit_time in zip(
        grid_search.cv_results_["params"],
        grid_search.cv_results_["mean_test_score"],
        grid_search.cv_results_["std_test_score"],
        grid_search.cv_results_["mean_fit_time"],
    ):
        clean_params = {k.replace("svm__", ""): v for k, v in params.items()}
        cv_summary.append(
            {
                "params": clean_params,
                "cv_f1_macro_mean": round(float(mean_score), 4),
                "cv_f1_macro_std": round(float(std_score), 4),
                "mean_fold_fit_seconds": round(float(mean_fit_time), 2),
            }
        )

    cv_summary.sort(key=lambda item: item["cv_f1_macro_mean"], reverse=True)
    best_params_raw = grid_search.best_params_
    best_svm_params = {
        k.replace("svm__", ""): v for k, v in best_params_raw.items()
    }

    print("\n--- HASIL CROSS-VALIDATION PER KOMBINASI KERNEL ---")
    for idx, row in enumerate(cv_summary, start=1):
        print(
            f"  #{idx} {row['params']} -> "
            f"CV Macro F1: {row['cv_f1_macro_mean']:.4f} (+/- {row['cv_f1_macro_std']:.4f}) "
            f"| Rerata waktu/fold: {row['mean_fold_fit_seconds']:.2f} dtk"
        )

    # 3. Latih model final dengan hyperparameter terbaik + probability=True (Platt Scaling)
    print(
        f"\n[3/4] Melatih model SVM final terbaik ({best_svm_params}) "
        "dengan probability=True pada seluruh X_train..."
    )
    final_svm_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    **best_svm_params,
                    class_weight="balanced",
                    probability=True,
                    cache_size=500,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    train_start = time.perf_counter()
    final_svm_pipeline.fit(X_train, y_train)
    final_train_time_sec = time.perf_counter() - train_start

    # Cek performa pada Validation Set (Test Set tetap dikunci untuk src/evaluation.py)
    val_preds = final_svm_pipeline.predict(X_val)
    val_metrics = {
        "accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
        "precision_macro": round(
            float(precision_score(y_val, val_preds, average="macro", zero_division=0)),
            4,
        ),
        "recall_macro": round(
            float(recall_score(y_val, val_preds, average="macro", zero_division=0)),
            4,
        ),
        "f1_macro": round(
            float(f1_score(y_val, val_preds, average="macro", zero_division=0)),
            4,
        ),
    }

    # 4. Simpan model dengan kompresi Joblib agar ramah GitHub & Streamlit Cloud
    model_path = MODELS_DIR / "svm_model.pkl"
    print(f"\n[4/4] Menyimpan model ke: {model_path.relative_to(PROJECT_ROOT)}")
    joblib.dump(final_svm_pipeline, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    # Simpan informasi training & tuning aktual ke JSON
    svm_training_info = {
        "model_name": "HOG + SVM",
        "best_hyperparameters": best_svm_params,
        "cv_folds": 3,
        "cv_scoring": "f1_macro",
        "best_cv_f1_macro": round(float(grid_search.best_score_), 4),
        "cv_results": cv_summary,
        "validation_metrics": val_metrics,
        "tuning_time_seconds": round(float(tuning_time_sec), 2),
        "final_training_time_seconds": round(float(final_train_time_sec), 2),
        "model_file": model_path.relative_to(PROJECT_ROOT).as_posix(),
        "model_size_mb": round(float(model_size_mb), 2),
        "n_support_vectors_total": int(
            final_svm_pipeline.named_steps["svm"].n_support_.sum()
        ),
    }

    info_path = RESULTS_DIR / "svm_training_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(svm_training_info, f, indent=4)

    print("\n--- RINGKASAN TRAINING MODEL HOG-SVM ---")
    print(f"Hyperparameter terbaik      : {best_svm_params}")
    print(f"Best CV Macro F1-Score      : {svm_training_info['best_cv_f1_macro']:.4f}")
    print(f"Validation Accuracy         : {val_metrics['accuracy']:.4f}")
    print(f"Validation Macro Precision  : {val_metrics['precision_macro']:.4f}")
    print(f"Validation Macro Recall     : {val_metrics['recall_macro']:.4f}")
    print(f"Validation Macro F1-Score   : {val_metrics['f1_macro']:.4f}")
    print(f"Waktu Hyperparameter Tuning : {tuning_time_sec:.2f} detik")
    print(f"Waktu Training Model Final  : {final_train_time_sec:.2f} detik")
    print(f"Total Support Vectors       : {svm_training_info['n_support_vectors_total']}")
    print(f"Ukuran file svm_model.pkl   : {model_size_mb:.2f} MB")
    print("=" * 68)
    print("SELESAI: Model HOG-SVM berhasil dilatih dan disimpan!")
    print("=" * 68)


if __name__ == "__main__":
    main()