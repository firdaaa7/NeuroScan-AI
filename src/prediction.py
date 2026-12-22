"""
Modul Inferensi & Prediksi Citra MRI - NeuroScan AI
Bertanggung jawab untuk:
1. Memuat model terlatih (HOG-SVM dan HOG-Random Forest) serta data evaluasi aktual.
2. Menjalankan pipeline prediksi end-to-end (Preprocessing -> HOG -> Klasifikasi)
   untuk gambar MRI tunggal yang diunggah pengguna.
3. Menyajikan skor probabilitas/confidence dengan penjelasan metodologis yang akurat
   (Platt Scaling untuk SVM, Proporsi Voting Pohon untuk Random Forest).
4. Menyediakan manajemen catatan riwayat prediksi dan deskripsi edukatif non-medis.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Union

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from src.feature_extraction import HOG_PARAMS, extract_hog_features
from src.preprocessing import (
    CLASS_NAMES,
    ID_TO_LABEL,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    preprocess_image,
)

MODELS_DIR = PROJECT_ROOT / "models"
HISTORY_FILE = RESULTS_DIR / "prediction_history.json"

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "svm": {
        "display_name": "HOG + SVM",
        "path": MODELS_DIR / "svm_model.pkl",
        "score_method": "Kalibrasi Probabilitas Platt Scaling (SVC)",
        "score_explanation": (
            "Skor confidence SVM dihitung menggunakan kalibrasi Platt Scaling "
            "terhadap jarak sampel ke hyperplane pemisah (decision boundary). "
            "Nilai ini menunjukkan tingkat keyakinan matematis model berdasarkan "
            "pola fitur HOG, bukan kepastian klinis."
        ),
    },
    "random_forest": {
        "display_name": "HOG + Random Forest",
        "path": MODELS_DIR / "random_forest_model.pkl",
        "score_method": "Proporsi Voting Ensemble Pohon Keputusan",
        "score_explanation": (
            "Skor confidence Random Forest dihitung langsung dari rata-rata "
            "proporsi suara (voting) seluruh pohon keputusan dalam ensemble. "
            "Semakin tinggi nilainya, semakin konsensus keputusan antar-pohon "
            "terhadap pola fitur HOG citra tersebut."
        ),
    },
}

CLASS_EDUCATIONAL_INFO: Dict[str, Dict[str, str]] = {
    "Glioma": {
        "category": "Terdeteksi Pola Kelas Glioma",
        "summary": (
            "Dalam literatur radiologi, glioma adalah kelompok tumor yang berasal "
            "dari sel glial pada otak atau sumsum tulang belakang. Pada citra MRI, "
            "pola tekstur dan tepi jaringan abnormalnya sering tampak heterogen."
        ),
        "accent": "#F43F5E",
    },
    "Meningioma": {
        "category": "Terdeteksi Pola Kelas Meningioma",
        "summary": (
            "Meningioma secara umum merujuk pada tumor yang tumbuh pada meninges "
            "(selaput pelindung otak dan sumsum tulang belakang). Pada citra MRI, "
            "sering memiliki batas tepi yang lebih tegas di dekat permukaan otak."
        ),
        "accent": "#F59E0B",
    },
    "Pituitary": {
        "category": "Terdeteksi Pola Kelas Pituitary",
        "summary": (
            "Tumor pituitari berkembang di area kelenjar hipofisis (pituitary) di "
            "bagian dasar otak. Model mengidentifikasi pola struktur lokal khas "
            "pada wilayah sentral-basal citra MRI."
        ),
        "accent": "#A855F7",
    },
    "No Tumor": {
        "category": "Terdeteksi Pola Kelas No Tumor",
        "summary": (
            "Citra MRI diklasifikasikan menyerupai pola struktur otak normal tanpa "
            "indikasi massa tumor pada dataset pelatihan. Tetap diperlukan "
            "pemeriksaan radiolog profesional untuk penilaian medis."
        ),
        "accent": "#10B981",
    },
}

MEDICAL_DISCLAIMER: str = (
    "PERINGATAN EDUKASI: NeuroScan AI dikembangkan semata-mata untuk tujuan "
    "edukasi, penelitian akademik, dan demonstrasi klasifikasi citra Machine Learning "
    "klasik (HOG-SVM & Random Forest). Hasil klasifikasi sistem ini BUKAN merupakan "
    "diagnosis medis dan tidak dapat menggantikan evaluasi dokter spesialis radiologi "
    "atau tenaga medis profesional."
)


# ==============================================================================
# FUNGSI PEMUATAN MODEL & HASIL EKSPERIMEN AKTUAL
# ==============================================================================
def load_trained_model(model_key: str) -> Any:
    """Memuat file model .pkl berdasarkan kunci ('svm' atau 'random_forest')."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{model_key}' tidak dikenal. Pilih: {list(MODEL_REGISTRY.keys())}"
        )

    model_path = MODEL_REGISTRY[model_key]["path"]
    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di: {model_path}. "
            "Pastikan proses training model sudah dijalankan."
        )
    return joblib.load(model_path)


def load_experiment_artifacts() -> Dict[str, Any]:
    """
    Memuat seluruh file metadata eksperimen aktual dari folder results/
    agar dashboard web selalu menampilkan 100% angka asli.
    """
    artifacts: Dict[str, Any] = {}
    file_map = {
        "dataset_summary": RESULTS_DIR / "dataset_summary.json",
        "hog_config": RESULTS_DIR / "hog_config.json",
        "svm_training": RESULTS_DIR / "svm_training_info.json",
        "rf_training": RESULTS_DIR / "rf_training_info.json",
        "evaluation": RESULTS_DIR / "evaluation_summary.json",
    }
    for key, path in file_map.items():
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                artifacts[key] = json.load(f)
        else:
            artifacts[key] = None
    return artifacts


# ==============================================================================
# PIPELINE PREDIKSI TUNGGAL
# ==============================================================================
def _normalize_for_display(image_2d: np.ndarray) -> np.ndarray:
    """Mengonversi array 2D float ke uint8 [0, 255] agar aman ditampilkan di Streamlit."""
    arr = np.asarray(image_2d, dtype=np.float32)
    min_val, max_val = float(arr.min()), float(arr.max())
    if max_val > min_val:
        arr = (arr - min_val) / (max_val - min_val)
    else:
        arr = np.zeros_like(arr)
    return (arr * 255.0).clip(0, 255).astype(np.uint8)


def predict_mri_image(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    model_key: str = "svm",
    loaded_model: Any = None,
) -> Dict[str, Any]:
    """
    Menjalankan prediksi lengkap untuk satu citra MRI:
    1. Preprocessing (grayscale, resize 128x128, normalisasi [0, 1] float32).
    2. Ekstraksi fitur HOG + peta visualisasi gradien HOG.
    3. Inferensi dengan model terpilih (SVM atau Random Forest).
    4. Menghitung probabilitas semua kelas, confidence, dan durasi inferensi (ms).
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{model_key}' tidak valid. Pilih salah satu dari: "
            f"{list(MODEL_REGISTRY.keys())}"
        )

    model = loaded_model if loaded_model is not None else load_trained_model(model_key)
    meta = MODEL_REGISTRY[model_key]

    t_start = time.perf_counter()

    # Tahap 1: Preprocessing identik dengan training
    preprocessed_img = preprocess_image(image_input)

    # Tahap 2: Ekstraksi fitur HOG + gambar visualisasi HOG
    hog_vector, hog_vis = extract_hog_features(preprocessed_img, visualize=True)
    X_single = hog_vector.reshape(1, -1)

    # Tahap 3: Prediksi kelas dan probabilitas
    pred_id = int(model.predict(X_single)[0])
    predicted_label = ID_TO_LABEL[pred_id]

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_single)[0]
        model_classes = list(model.classes_)
        probabilities = {
            ID_TO_LABEL[int(cls_id)]: round(float(prob), 4)
            for cls_id, prob in zip(model_classes, probs)
        }
        # Pastikan urutan sesuai CLASS_NAMES
        probabilities = {cls: probabilities.get(cls, 0.0) for cls in CLASS_NAMES}
        confidence = float(probabilities[predicted_label])
    else:
        probabilities = {
            cls: (1.0 if cls == predicted_label else 0.0) for cls in CLASS_NAMES
        }
        confidence = 1.0

    # Skor tambahan khusus SVM: nilai margin decision_function
    decision_scores: Dict[str, float] | None = None
    if model_key == "svm" and hasattr(model, "decision_function"):
        raw_scores = model.decision_function(X_single)
        if raw_scores.ndim == 2 and raw_scores.shape[1] == len(CLASS_NAMES):
            decision_scores = {
                CLASS_NAMES[i]: round(float(raw_scores[0, i]), 4)
                for i in range(len(CLASS_NAMES))
            }

    inference_time_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "model_key": model_key,
        "model_name": meta["display_name"],
        "predicted_class": predicted_label,
        "predicted_id": pred_id,
        "confidence": round(confidence, 4),
        "confidence_percent": round(confidence * 100.0, 2),
        "probabilities": probabilities,
        "decision_scores": decision_scores,
        "score_method": meta["score_method"],
        "score_explanation": meta["score_explanation"],
        "inference_time_ms": round(float(inference_time_ms), 2),
        "feature_length": int(hog_vector.shape[0]),
        "hog_params": HOG_PARAMS,
        "preprocessed_display": _normalize_for_display(preprocessed_img),
        "hog_display": _normalize_for_display(hog_vis),
        "class_info": CLASS_EDUCATIONAL_INFO[predicted_label],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ==============================================================================
# MANAJEMEN RIWAYAT PREDIKSI (PREDICTION HISTORY)
# ==============================================================================
def load_prediction_history() -> List[Dict[str, Any]]:
    """Membaca riwayat prediksi tersimpan dari JSON (jika ada)."""
    if not HISTORY_FILE.exists():
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_prediction_record(
    filename: str, prediction_result: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Membuat entri riwayat prediksi dan menyimpannya ke results/prediction_history.json.
    Dilengkapi try/except agar tetap aman saat berjalan di lingkungan cloud read-only.
    """
    record = {
        "timestamp": prediction_result["timestamp"],
        "filename": filename,
        "model": prediction_result["model_name"],
        "predicted_class": prediction_result["predicted_class"],
        "confidence_percent": prediction_result["confidence_percent"],
        "inference_time_ms": prediction_result["inference_time_ms"],
    }

    history = load_prediction_history()
    history.insert(0, record)
    history = history[:200]  # Batasi maks 200 entri terbaru agar ringan

    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
    except OSError:
        # Di Streamlit Cloud tertentu penyimpanan lokal bersifat sementara
        pass

    return record


def clear_prediction_history() -> None:
    """Menghapus file riwayat prediksi lokal."""
    try:
        if HISTORY_FILE.exists():
            HISTORY_FILE.unlink()
    except OSError:
        pass


# ==============================================================================
# PENGUJIAN CLI MANDIRI PADA SAMPEL ASLI TEST SET
# ==============================================================================
def main() -> None:
    print("=" * 70)
    print("NEUROSCAN AI - PENGUJIAN MODUL INFERENSI (src/prediction.py)")
    print("=" * 70)

    splits_path = PROCESSED_DATA_DIR / "dataset_splits.csv"
    if not splits_path.exists():
        raise FileNotFoundError(
            f"File {splits_path} tidak ditemukan. Jalankan preprocessing terlebih dahulu."
        )

    df_splits = pd.read_csv(splits_path)
    test_df = df_splits[df_splits["split"] == "test"].reset_index(drop=True)

    # Uji pada 1 gambar pertama dari masing-masing 4 kelas di Test Set
    print("Menguji prediksi real-time pada 4 sampel nyata dari Test Set (1 per kelas):\n")
    for cls_name in CLASS_NAMES:
        sample = test_df[test_df["label"] == cls_name].iloc[0]
        img_path = PROJECT_ROOT / sample["filepath"]
        print(f"File Uji : {sample['filename']} | Label Asli: {cls_name}")

        for m_key in ("svm", "random_forest"):
            res = predict_mri_image(img_path, model_key=m_key)
            status = "COCOK" if res["predicted_class"] == cls_name else "MELESET"
            print(
                f"  -> {res['model_name']:<20} | Prediksi: {res['predicted_class']:<11} "
                f"| Confidence: {res['confidence_percent']:>6.2f}% "
                f"| Waktu: {res['inference_time_ms']:>6.2f} ms [{status}]"
            )
        print("-" * 70)

    print("SELESAI: Modul inferensi siap diintegrasikan ke website Streamlit!")


if __name__ == "__main__":
    main()