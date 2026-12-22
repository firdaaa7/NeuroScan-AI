"""
Modul Pelatihan & Hyperparameter Tuning Model HOG-Random Forest - NeuroScan AI
Bertanggung jawab untuk:
1. Memuat matriks fitur HOG yang sama dengan model SVM (X_train, y_train, X_val, y_val).
2. Menjalankan GridSearchCV (3-Fold Stratified CV, scoring=f1_macro) untuk mencari
   kombinasi n_estimators, max_depth, dan min_samples_split terbaik.
3. Melatih model Random Forest final dan mencatat waktu training aktual.
4. Menyimpan model terkompresi (Joblib) ke models/random_forest_model.pkl
   serta log hasil eksperimen ke results/rf_training_info.json.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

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
    print("NEUROSCAN AI - TRAINING & HYPERPARAMETER TUNING HOG-RANDOM FOREST")
    print("=" * 68)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat fitur HOG yang sama persis dengan SVM
    print("[1/4] Memuat matriks fitur HOG (X_train & X_val)...")
    data = load_hog_features()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    print(f"      - X_train : {X_train.shape} ({X_train.dtype})")
    print(f"      - X_val   : {X_val.shape} ({X_val.dtype})")

    # Batasi jumlah worker paralel maksimal 4 agar RAM laptop tetap aman
    n_jobs = max(1, min(4, (os.cpu_count() or 2) - 1))
    print(f"      - CPU worker paralel yang dipakai: {n_jobs}")

    # 2. Konfigurasi GridSearchCV (skema 3-Fold Stratified CV yang sama dengan SVM)
    # Catatan: Random Forest berbasis pohon keputusan (scale-invariant), sehingga
    # tidak memerlukan StandardScaler.
    base_rf = RandomForestClassifier(
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,  # Paralelisme ditangani di level GridSearchCV agar RAM tidak membengkak
    )

    param_grid = {
        "n_estimators": [150, 250],
        "max_depth": [20, None],
        "min_samples_split": [2, 5],
    }

    cv_strategy = StratifiedKFold(
        n_splits=3, shuffle=True, random_state=RANDOM_STATE
    )

    print(
        "\n[2/4] Menjalankan GridSearchCV (3-Fold Stratified CV, scoring=f1_macro)..."
    )
    print("      Menguji 8 kombinasi hyperparameter x 3 fold = 24 fitting.")
    print("      Mohon tunggu, progres akan ditampilkan langsung di bawah:")

    tuning_start = time.perf_counter()
    grid_search = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        cv=cv_strategy,
        scoring="f1_macro",
        n_jobs=n_jobs,
        verbose=2,
        refit=False,
        return_train_score=False,
    )
    grid_search.fit(X_train, y_train)
    tuning_time_sec = time.perf_counter() - tuning_start

    # Kumpulkan hasil setiap kombinasi hyperparameter untuk dokumentasi
    cv_summary = []
    for params, mean_score, std_score, mean_fit_time in zip(
        grid_search.cv_results_["params"],
        grid_search.cv_results_["mean_test_score"],
        grid_search.cv_results_["std_test_score"],
        grid_search.cv_results_["mean_fit_time"],
    ):
        cv_summary.append(
            {
                "params": params,
                "cv_f1_macro_mean": round(float(mean_score), 4),
                "cv_f1_macro_std": round(float(std_score), 4),
                "mean_fold_fit_seconds": round(float(mean_fit_time), 2),
            }
        )

    cv_summary.sort(key=lambda item: item["cv_f1_macro_mean"], reverse=True)
    best_rf_params = dict(grid_search.best_params_)

    print("\n--- HASIL CROSS-VALIDATION PER KOMBINASI HYPERPARAMETER ---")
    for idx, row in enumerate(cv_summary, start=1):
        print(
            f"  #{idx} {row['params']} -> "
            f"CV Macro F1: {row['cv_f1_macro_mean']:.4f} (+/- {row['cv_f1_macro_std']:.4f}) "
            f"| Rerata waktu/fold: {row['mean_fold_fit_seconds']:.2f} dtk"
        )

    # 3. Latih model Random Forest final dengan hyperparameter terbaik pada seluruh X_train
    print(
        f"\n[3/4] Melatih model Random Forest final terbaik ({best_rf_params}) "
        "pada seluruh X_train..."
    )
    final_rf = RandomForestClassifier(
        **best_rf_params,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )

    train_start = time.perf_counter()
    final_rf.fit(X_train, y_train)
    final_train_time_sec = time.perf_counter() - train_start

    # Ubah n_jobs=1 setelah training selesai agar prediksi 1 gambar di web cepat
    # tanpa overhead membuat thread baru di Streamlit Cloud
    final_rf.set_params(n_jobs=1)

    # Evaluasi pada Validation Set (Test Set tetap dikunci untuk src/evaluation.py)
    val_preds = final_rf.predict(X_val)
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

    # 4. Simpan model dengan kompresi Joblib agar ringan untuk GitHub & Streamlit Cloud
    model_path = MODELS_DIR / "random_forest_model.pkl"
    print(f"\n[4/4] Menyimpan model ke: {model_path.relative_to(PROJECT_ROOT)}")
    joblib.dump(final_rf, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    # Catat statistik struktur pohon aktual
    avg_tree_depth = float(
        np.mean([est.get_depth() for est in final_rf.estimators_])
    )
    total_nodes = int(
        np.sum([est.tree_.node_count for est in final_rf.estimators_])
    )

    rf_training_info = {
        "model_name": "HOG + Random Forest",
        "best_hyperparameters": best_rf_params,
        "cv_folds": 3,
        "cv_scoring": "f1_macro",
        "best_cv_f1_macro": round(float(grid_search.best_score_), 4),
        "cv_results": cv_summary,
        "validation_metrics": val_metrics,
        "tuning_time_seconds": round(float(tuning_time_sec), 2),
        "final_training_time_seconds": round(float(final_train_time_sec), 2),
        "model_file": model_path.relative_to(PROJECT_ROOT).as_posix(),
        "model_size_mb": round(float(model_size_mb), 2),
        "average_tree_depth": round(avg_tree_depth, 2),
        "total_tree_nodes": total_nodes,
    }

    info_path = RESULTS_DIR / "rf_training_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(rf_training_info, f, indent=4)

    print("\n--- RINGKASAN TRAINING MODEL HOG-RANDOM FOREST ---")
    print(f"Hyperparameter terbaik          : {best_rf_params}")
    print(f"Best CV Macro F1-Score          : {rf_training_info['best_cv_f1_macro']:.4f}")
    print(f"Validation Accuracy             : {val_metrics['accuracy']:.4f}")
    print(f"Validation Macro Precision      : {val_metrics['precision_macro']:.4f}")
    print(f"Validation Macro Recall         : {val_metrics['recall_macro']:.4f}")
    print(f"Validation Macro F1-Score       : {val_metrics['f1_macro']:.4f}")
    print(f"Waktu Hyperparameter Tuning     : {tuning_time_sec:.2f} detik")
    print(f"Waktu Training Model Final      : {final_train_time_sec:.2f} detik")
    print(f"Rata-rata Kedalaman Pohon       : {avg_tree_depth:.2f}")
    print(f"Ukuran file random_forest.pkl   : {model_size_mb:.2f} MB")
    print("=" * 68)
    print("SELESAI: Model HOG-Random Forest berhasil dilatih dan disimpan!")
    print("=" * 68)


if __name__ == "__main__":
    main()