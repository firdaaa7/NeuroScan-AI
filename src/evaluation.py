"""
Modul Evaluasi & Perbandingan Model - NeuroScan AI
Bertanggung jawab untuk:
1. Mengevaluasi model HOG-SVM dan HOG-Random Forest pada Test Set (X_test, y_test).
2. Menghitung Accuracy, Macro Precision, Macro Recall, Macro F1-Score,
   Classification Report per kelas, Confusion Matrix, serta waktu prediksi aktual.
3. Menyimpan tabel metrik ke results/metrics.csv dan ringkasan lengkap ke
   results/evaluation_summary.json (sumber data asli untuk dashboard Streamlit).
4. Menghasilkan grafik perbandingan akurasi, metrik, waktu komputasi, dan
   Confusion Matrix bertema Dark Navy untuk keperluan web & presentasi UAS.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.preprocessing import (
    CHARTS_DIR,
    CLASS_NAMES,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
)

MODELS_DIR = PROJECT_ROOT / "models"
CM_DIR = RESULTS_DIR / "confusion_matrix"


def load_test_data() -> Tuple[np.ndarray, np.ndarray]:
    """Memuat Test Set (X_test, y_test) dari matriks fitur HOG."""
    features_path = PROCESSED_DATA_DIR / "hog_features.npz"
    if not features_path.exists():
        raise FileNotFoundError(
            f"File {features_path} tidak ditemukan. "
            "Jalankan 'python -m src.feature_extraction' terlebih dahulu!"
        )
    data = np.load(features_path)
    return data["X_test"], data["y_test"]


def load_json_if_exists(path: Path) -> Dict[str, Any]:
    """Membaca file JSON metadata training jika tersedia."""
    if not path.exists():
        raise FileNotFoundError(
            f"File metadata training tidak ditemukan di: {path}. "
            "Pastikan script training kedua model sudah dijalankan."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_single_model(
    model_key: str,
    display_name: str,
    model_path: Path,
    training_info: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray, str]:
    """
    Mengevaluasi satu model pada X_test dan mengembalikan:
    - Dictionary metrik lengkap
    - Matriks Confusion Matrix (numpy array)
    - String Classification Report untuk dicetak di terminal
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di: {model_path}. "
            "Jalankan script training terlebih dahulu!"
        )

    model = joblib.load(model_path)

    # Ukur waktu prediksi aktual pada seluruh Test Set
    pred_start = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_elapsed_sec = time.perf_counter() - pred_start
    avg_pred_ms = (pred_elapsed_sec / len(X_test)) * 1000.0

    # Hitung metrik evaluasi multiclass (Macro Average)
    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(
        precision_score(y_test, y_pred, average="macro", zero_division=0)
    )
    rec_macro = float(
        recall_score(y_test, y_pred, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_test, y_pred, average="macro", zero_division=0)
    )

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(CLASS_NAMES))))
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    # Ringkas metrik per kelas untuk kemudahan visualisasi di web
    per_class_metrics = {}
    for cls in CLASS_NAMES:
        cls_data = report_dict[cls]
        per_class_metrics[cls] = {
            "precision": round(float(cls_data["precision"]), 4),
            "recall": round(float(cls_data["recall"]), 4),
            "f1_score": round(float(cls_data["f1-score"]), 4),
            "support": int(cls_data["support"]),
        }

    result = {
        "model_key": model_key,
        "model_name": display_name,
        "best_hyperparameters": training_info.get("best_hyperparameters", {}),
        "test_accuracy": round(acc, 4),
        "test_precision_macro": round(prec_macro, 4),
        "test_recall_macro": round(rec_macro, 4),
        "test_f1_macro": round(f1_macro, 4),
        "training_time_seconds": round(
            float(training_info.get("final_training_time_seconds", 0.0)), 2
        ),
        "tuning_time_seconds": round(
            float(training_info.get("tuning_time_seconds", 0.0)), 2
        ),
        "prediction_time_test_seconds": round(float(pred_elapsed_sec), 4),
        "avg_prediction_time_ms": round(float(avg_pred_ms), 4),
        "model_size_mb": round(float(training_info.get("model_size_mb", 0.0)), 2),
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
    }

    return result, cm, report_text


def save_confusion_matrix_plot(
    cm: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Menyimpan visualisasi Confusion Matrix bertema Dark Navy."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    fig.patch.set_facecolor("#0A1128")
    ax.set_facecolor("#0F1B3D")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.8,
        linecolor="#1E293B",
        cbar_kws={"shrink": 0.85},
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )

    ax.set_title(
        f"Confusion Matrix - {model_name} (Test Set)",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Prediksi Model", color="#CBD5E1", fontsize=11, labelpad=10)
    ax.set_ylabel("Label Sebenarnya (Aktual)", color="#CBD5E1", fontsize=11, labelpad=10)
    ax.tick_params(axis="x", colors="#F8FAFC", labelsize=10)
    ax.tick_params(axis="y", colors="#F8FAFC", labelsize=10, rotation=0)

    # Ubah warna angka pada colorbar agar terbaca jelas di latar gelap
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#CBD5E1")

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_accuracy_comparison_chart(
    svm_res: Dict[str, Any],
    rf_res: Dict[str, Any],
    output_path: Path,
) -> None:
    """Menyimpan grafik batang perbandingan Accuracy kedua model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    models = [svm_res["model_name"], rf_res["model_name"]]
    accuracies = [svm_res["test_accuracy"] * 100.0, rf_res["test_accuracy"] * 100.0]
    colors = ["#00D4FF", "#3B82F6"]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    fig.patch.set_facecolor("#0A1128")
    ax.set_facecolor("#0F1B3D")

    bars = ax.bar(models, accuracies, width=0.45, color=colors, edgecolor="#E2E8F0", linewidth=0.6)

    for bar, val in zip(bars, accuracies):
        ax.annotate(
            f"{val:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="#F8FAFC",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_ylim(0, 108)
    ax.set_title(
        "Perbandingan Accuracy Model pada Test Set",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Accuracy (%)", color="#CBD5E1", fontsize=11)
    ax.tick_params(axis="x", colors="#F8FAFC", labelsize=11)
    ax.tick_params(axis="y", colors="#CBD5E1", labelsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="#94A3B8")
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#334155")

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_macro_metrics_chart(
    svm_res: Dict[str, Any],
    rf_res: Dict[str, Any],
    output_path: Path,
) -> None:
    """Menyimpan grafik perbandingan Macro Precision, Recall, dan F1-Score."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_labels = ["Macro Precision", "Macro Recall", "Macro F1-Score"]
    svm_vals = [
        svm_res["test_precision_macro"] * 100.0,
        svm_res["test_recall_macro"] * 100.0,
        svm_res["test_f1_macro"] * 100.0,
    ]
    rf_vals = [
        rf_res["test_precision_macro"] * 100.0,
        rf_res["test_recall_macro"] * 100.0,
        rf_res["test_f1_macro"] * 100.0,
    ]

    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    fig.patch.set_facecolor("#0A1128")
    ax.set_facecolor("#0F1B3D")

    bars1 = ax.bar(
        x - width / 2, svm_vals, width, label=svm_res["model_name"], color="#00D4FF"
    )
    bars2 = ax.bar(
        x + width / 2, rf_vals, width, label=rf_res["model_name"], color="#3B82F6"
    )

    for bars in (bars1, bars2):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="#F8FAFC",
                fontsize=10,
                fontweight="bold",
            )

    ax.set_ylim(0, 108)
    ax.set_title(
        "Perbandingan Macro Precision, Recall, dan F1-Score (Test Set)",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Skor (%)", color="#CBD5E1", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, color="#F8FAFC", fontsize=11)
    ax.tick_params(axis="y", colors="#CBD5E1", labelsize=10)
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


def save_time_comparison_chart(
    svm_res: Dict[str, Any],
    rf_res: Dict[str, Any],
    output_path: Path,
) -> None:
    """Menyimpan grafik perbandingan waktu training dan waktu prediksi."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    models = [svm_res["model_name"], rf_res["model_name"]]
    train_times = [svm_res["training_time_seconds"], rf_res["training_time_seconds"]]
    pred_times_ms = [svm_res["avg_prediction_time_ms"], rf_res["avg_prediction_time_ms"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    fig.patch.set_facecolor("#0A1128")

    # Subplot 1: Waktu Training Final (detik)
    ax1.set_facecolor("#0F1B3D")
    b1 = ax1.bar(models, train_times, width=0.45, color=["#00D4FF", "#3B82F6"])
    for bar, val in zip(b1, train_times):
        ax1.annotate(
            f"{val:.2f} dtk",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="#F8FAFC",
            fontsize=10,
            fontweight="bold",
        )
    ax1.set_title("Waktu Training Model Final (Detik)", color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_ylabel("Detik (lebih kecil lebih cepat)", color="#CBD5E1", fontsize=10)
    ax1.set_ylim(0, max(train_times) * 1.22 if max(train_times) > 0 else 1)

    # Subplot 2: Rata-rata Waktu Prediksi per 1 Citra (milidetik)
    ax2.set_facecolor("#0F1B3D")
    b2 = ax2.bar(models, pred_times_ms, width=0.45, color=["#00D4FF", "#3B82F6"])
    for bar, val in zip(b2, pred_times_ms):
        ax2.annotate(
            f"{val:.2f} ms",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="#F8FAFC",
            fontsize=10,
            fontweight="bold",
        )
    ax2.set_title("Rata-rata Waktu Prediksi per Citra (ms)", color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_ylabel("Milidetik / gambar (lebih kecil lebih cepat)", color="#CBD5E1", fontsize=10)
    ax2.set_ylim(0, max(pred_times_ms) * 1.25 if max(pred_times_ms) > 0 else 1)

    for ax in (ax1, ax2):
        ax.tick_params(axis="x", colors="#F8FAFC", labelsize=10)
        ax.tick_params(axis="y", colors="#CBD5E1", labelsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.2, color="#94A3B8")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#334155")

    fig.suptitle(
        "Perbandingan Efisiensi Komputasi: HOG-SVM vs HOG-Random Forest",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("NEUROSCAN AI - EVALUASI AKHIR & PERBANDINGAN MODEL (TEST SET)")
    print("=" * 72)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat Test Set dan metadata training kedua model
    print("[1/4] Memuat Test Set dan metadata hasil training...")
    X_test, y_test = load_test_data()
    svm_train_info = load_json_if_exists(RESULTS_DIR / "svm_training_info.json")
    rf_train_info = load_json_if_exists(RESULTS_DIR / "rf_training_info.json")
    print(f"      - Jumlah sampel Test Set: {len(y_test)} citra MRI ({X_test.shape[1]} fitur HOG)")

    # 2. Evaluasi kedua model pada Test Set yang persis sama
    print("[2/4] Mengevaluasi HOG + SVM pada Test Set...")
    svm_res, svm_cm, svm_report_txt = evaluate_single_model(
        model_key="svm",
        display_name="HOG + SVM",
        model_path=MODELS_DIR / "svm_model.pkl",
        training_info=svm_train_info,
        X_test=X_test,
        y_test=y_test,
    )

    print("      Mengevaluasi HOG + Random Forest pada Test Set...")
    rf_res, rf_cm, rf_report_txt = evaluate_single_model(
        model_key="random_forest",
        display_name="HOG + Random Forest",
        model_path=MODELS_DIR / "random_forest_model.pkl",
        training_info=rf_train_info,
        X_test=X_test,
        y_test=y_test,
    )

    # Tentukan model terbaik berdasarkan Macro F1-Score aktual (tie-breaker: Accuracy)
    if (svm_res["test_f1_macro"], svm_res["test_accuracy"]) >= (
        rf_res["test_f1_macro"],
        rf_res["test_accuracy"],
    ):
        best_model = svm_res
        other_model = rf_res
    else:
        best_model = rf_res
        other_model = svm_res

    f1_diff_pct = (best_model["test_f1_macro"] - other_model["test_f1_macro"]) * 100.0
    acc_diff_pct = (best_model["test_accuracy"] - other_model["test_accuracy"]) * 100.0

    # 3. Simpan results/metrics.csv dan results/evaluation_summary.json
    print("[3/4] Menyimpan tabel metrics.csv dan evaluation_summary.json...")
    metrics_rows = []
    for res in (svm_res, rf_res):
        metrics_rows.append(
            {
                "model": res["model_name"],
                "accuracy": res["test_accuracy"],
                "precision_macro": res["test_precision_macro"],
                "recall_macro": res["test_recall_macro"],
                "f1_macro": res["test_f1_macro"],
                "training_time_seconds": res["training_time_seconds"],
                "prediction_time_test_seconds": res["prediction_time_test_seconds"],
                "avg_prediction_time_ms": res["avg_prediction_time_ms"],
                "model_size_mb": res["model_size_mb"],
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_csv_path = RESULTS_DIR / "metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)

    evaluation_summary = {
        "test_set_size": int(len(y_test)),
        "classes": CLASS_NAMES,
        "best_model_key": best_model["model_key"],
        "best_model_name": best_model["model_name"],
        "comparison_notes": {
            "f1_macro_margin_percent": round(float(f1_diff_pct), 2),
            "accuracy_margin_percent": round(float(acc_diff_pct), 2),
        },
        "models": {
            "svm": svm_res,
            "random_forest": rf_res,
        },
    }

    summary_json_path = RESULTS_DIR / "evaluation_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=4)

    # 4. Buat seluruh visualisasi evaluasi
    print("[4/4] Membuat visualisasi Confusion Matrix & grafik perbandingan...")
    save_confusion_matrix_plot(
        svm_cm, "HOG + SVM", CM_DIR / "svm_confusion_matrix.png"
    )
    save_confusion_matrix_plot(
        rf_cm, "HOG + Random Forest", CM_DIR / "rf_confusion_matrix.png"
    )
    save_accuracy_comparison_chart(
        svm_res, rf_res, CHARTS_DIR / "accuracy_comparison.png"
    )
    save_macro_metrics_chart(
        svm_res, rf_res, CHARTS_DIR / "metrics_comparison.png"
    )
    save_time_comparison_chart(
        svm_res, rf_res, CHARTS_DIR / "time_comparison.png"
    )

    # Cetak laporan hasil aktual ke terminal
    print("\n" + "=" * 72)
    print("HASIL EVALUASI AKTUAL PADA TEST SET")
    print("=" * 72)
    print(metrics_df.to_string(index=False))

    print("\n--- CLASSIFICATION REPORT: HOG + SVM ---")
    print(svm_report_txt)

    print("--- CLASSIFICATION REPORT: HOG + RANDOM FOREST ---")
    print(rf_report_txt)

    print("=" * 72)
    print(
        f"MODEL TERBAIK (berdasarkan Macro F1-Score): {best_model['model_name']} "
        f"(F1-Macro: {best_model['test_f1_macro']*100:.2f}%, "
        f"Accuracy: {best_model['test_accuracy']*100:.2f}%)"
    )
    print(
        f"Selisih terhadap {other_model['model_name']}: "
        f"+{f1_diff_pct:.2f}% Macro F1 | +{acc_diff_pct:.2f}% Accuracy"
    )
    print("=" * 72)
    print("SELESAI: Seluruh metrik dan grafik evaluasi berhasil disimpan!")


if __name__ == "__main__":
    main()