"""
Halaman 5: About Project - NeuroScan AI
Menyajikan dokumentasi lengkap proyek untuk kebutuhan akademik & presentasi:
1. Profil proyek & tujuan pendekatan Machine Learning klasik (non-Deep Learning).
2. Alur end-to-end pipeline (Audit Data -> Preprocessing -> HOG -> SVM/RF -> Web).
3. Referensi dataset Kaggle dan ringkasan 4 kelas MRI aktual.
4. Stack teknologi, struktur kode modular, serta batasan teknis & etika medis.
"""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from src.prediction import CLASS_EDUCATIONAL_INFO, MEDICAL_DISCLAIMER

ABOUT_CSS = """
<style>
.ns-about-hero {
    background: linear-gradient(135deg, rgba(13, 27, 58, 0.80) 0%, rgba(7, 16, 36, 0.72) 100%);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(0, 212, 255, 0.25);
    border-radius: 20px;
    padding: 1.7rem 1.9rem;
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.34);
    margin-bottom: 1.5rem;
}

.ns-about-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.85rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0.45rem 0 0.65rem 0;
}

.ns-about-lead {
    color: #CBD5E1;
    font-size: 0.94rem;
    line-height: 1.68;
    margin: 0;
    max-width: 960px;
}

.ns-pipeline-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.85rem;
    margin-top: 0.5rem;
    margin-bottom: 1.4rem;
}

.ns-pipe-card {
    background: rgba(13, 25, 52, 0.58);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 16px;
    padding: 1.1rem 1.05rem;
    transition: transform 0.22s ease, border-color 0.22s ease;
}

.ns-pipe-card:hover {
    transform: translateY(-3px);
    border-color: rgba(0, 212, 255, 0.45);
}

.ns-pipe-step {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    color: #00D4FF;
    letter-spacing: 0.08em;
    margin-bottom: 0.45rem;
}

.ns-pipe-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.98rem;
    font-weight: 600;
    color: #F8FAFC;
    margin-bottom: 0.45rem;
}

.ns-pipe-desc {
    font-size: 0.81rem;
    color: #94A3B8;
    line-height: 1.55;
}

.ns-tech-chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin-top: 0.75rem;
}

.ns-tech-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: #BAE6FD;
    background: rgba(0, 212, 255, 0.09);
    border: 1px solid rgba(0, 212, 255, 0.28);
    border-radius: 999px;
    padding: 0.3rem 0.75rem;
}

.ns-class-card {
    background: rgba(13, 25, 52, 0.56);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    border: 1px solid rgba(255, 255, 255, 0.09);
    height: 100%;
}

.ns-limit-list {
    margin: 0.55rem 0 0 0;
    padding-left: 1.15rem;
    color: #CBD5E1;
    font-size: 0.87rem;
    line-height: 1.68;
}

.ns-limit-list li {
    margin-bottom: 0.42rem;
}

@media (max-width: 1080px) {
    .ns-pipeline-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 640px) {
    .ns-pipeline-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def _format_dict_inline(params: Dict[str, Any]) -> str:
    """Memformat dictionary hyperparameter ke teks ringkas."""
    if not params:
        return "-"
    return ", ".join(f"{k}={v}" for k, v in params.items())


def render_about_page(artifacts: Dict[str, Any]) -> None:
    """Merender halaman About Project NeuroScan AI."""
    st.markdown(ABOUT_CSS, unsafe_allow_html=True)

    ds = artifacts.get("dataset_summary") or {}
    hog_cfg = artifacts.get("hog_config") or {}
    svm_info = artifacts.get("svm_training") or {}
    rf_info = artifacts.get("rf_training") or {}
    ev = artifacts.get("evaluation") or {}

    total_clean = ds.get("final_total_images", "-")
    img_size = ds.get("image_size", [128, 128])
    n_features = hog_cfg.get("feature_vector_length", 1764)
    best_model_name = ev.get("best_model_name", "HOG + SVM / Random Forest")

    # ==========================================================================
    # 1. HERO RINGKASAN PROYEK
    # ==========================================================================
    st.markdown(
        '<div class="ns-about-hero">'
        '<div class="ns-pill">Academic Documentation // Classical Machine Learning</div>'
        '<div class="ns-about-title">About NeuroScan AI</div>'
        '<p class="ns-about-lead">'
        '<strong>NeuroScan AI</strong> adalah aplikasi web klasifikasi citra MRI otak berbasis '
        '<strong>Machine Learning klasik</strong> yang dirancang untuk demonstrasi dan evaluasi akademik '
        'pada mata kuliah Pembelajaran Mesin. Proyek ini secara sengaja tidak menggunakan Deep Learning '
        '(seperti CNN atau ResNet), melainkan membuktikan efektivitas kombinasi ekstraksi fitur gradien '
        '<strong>Histogram of Oriented Gradients (HOG)</strong> dengan dua pengklasifikasi klasik '
        'unggulan—<strong>Support Vector Machine (SVM)</strong> dan <strong>Random Forest</strong>—yang '
        'dievaluasi secara objektif di atas dataset bersih bebas kebocoran data (<em>zero data leakage</em>).'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ==========================================================================
    # 2. END-TO-END CLASSICAL ML PIPELINE
    # ==========================================================================
    st.markdown(
        '<div class="ns-section-title">End-to-End Classical ML Pipeline</div>'
        '<div class="ns-section-sub">Lima tahapan terstruktur yang dijalankan secara lokal dan identik antara fase eksperimen dan inferensi web.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="ns-pipeline-grid">'
        '<div class="ns-pipe-card">'
        '<div class="ns-pipe-step">STAGE 01</div>'
        '<div class="ns-pipe-title">Data Audit &amp; Split</div>'
        '<div class="ns-pipe-desc">'
        f'Deteksi file korup, penghapusan duplikat persis (SHA-256), pengelompokan kembar visual (dHash), '
        f'dan Stratified Group Split 70/15/15 menghasilkan {total_clean} citra bersih bebas leakage.'
        '</div></div>'
        '<div class="ns-pipe-card">'
        '<div class="ns-pipe-step">STAGE 02</div>'
        '<div class="ns-pipe-title">Preprocessing</div>'
        '<div class="ns-pipe-desc">'
        f'Konversi ke grayscale 1 kanal, resize seragam {img_size[0]}x{img_size[1]} piksel (INTER_AREA), '
        'dan normalisasi intensitas [0.0, 1.0] bertipe float32 agar hemat memori.'
        '</div></div>'
        '<div class="ns-pipe-card">'
        '<div class="ns-pipe-step">STAGE 03</div>'
        '<div class="ns-pipe-title">HOG Extraction</div>'
        '<div class="ns-pipe-desc">'
        f'Ekstraksi orientasi gradien lokal (9 orientasi, sel 16x16, blok 2x2, normalisasi L2-Hys) '
        f'membentuk {n_features:,} fitur numerik yang dipakai bersama oleh kedua model.'
        '</div></div>'
        '<div class="ns-pipe-card">'
        '<div class="ns-pipe-step">STAGE 04</div>'
        '<div class="ns-pipe-title">Tuning &amp; Training</div>'
        '<div class="ns-pipe-desc">'
        '3-Fold Stratified Cross-Validation (scoring Macro F1) untuk StandardScaler + SVM '
        '(kalibrasi Platt Scaling) dan Random Forest berbasis ensemble pohon keputusan.'
        '</div></div>'
        '<div class="ns-pipe-card">'
        '<div class="ns-pipe-step">STAGE 05</div>'
        '<div class="ns-pipe-title">Evaluation &amp; Web</div>'
        '<div class="ns-pipe-desc">'
        f'Pengujian steril pada Test Set (benchmark terbaik: {best_model_name}), penyimpanan model '
        'terkompresi Joblib, dan antarmuka interaktif Streamlit.'
        '</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ==========================================================================
    # 3. SUMBER DATASET & KONFIGURASI EKSPERIMEN AKTUAL
    # ==========================================================================
    st.markdown(
        '<div class="ns-section-title">Dataset Reference &amp; Experimental Configuration</div>'
        '<div class="ns-section-sub">Ringkasan sumber data publik serta parameter hasil eksekusi aktual yang tersimpan pada repositori.</div>',
        unsafe_allow_html=True,
    )

    col_ds, col_cfg = st.columns(2, gap="medium")
    with col_ds:
        splits = ds.get("splits", {})
        train_n = splits.get("train", {}).get("total", "-")
        val_n = splits.get("val", {}).get("total", "-")
        test_n = splits.get("test", {}).get("total", "-")
        raw_n = ds.get("raw_total_valid_images", "-")
        dup_removed = ds.get("cleaning", {}).get("exact_duplicates_removed", 0)
        leak_dhash = ds.get("raw_kaggle_split_leakage", {}).get(
            "visual_dhash_overlap", 0
        )

        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.75rem;">Dataset Source &amp; Provenance</div>'
            '<div class="ns-status-row"><span>Nama Dataset</span><span style="color:#F8FAFC;font-weight:500;">Brain Tumor MRI Dataset</span></div>'
            '<div class="ns-status-row"><span>Kurator / Sumber</span><span style="color:#7DD3FC;">Masoud Nickparvar (Kaggle)</span></div>'
            f'<div class="ns-status-row"><span>Total Citra Mentah Valid</span><span class="ns-mono">{raw_n}</span></div>'
            f'<div class="ns-status-row"><span>Duplikat Persis Dihapus</span><span class="ns-mono">{dup_removed}</span></div>'
            f'<div class="ns-status-row"><span>Overlap Bawaan Terdeteksi</span><span class="ns-mono" style="color:#F59E0B;">{leak_dhash} grup dHash</span></div>'
            f'<div class="ns-status-row"><span>Split Akhir (Train / Val / Test)</span><span class="ns-mono" style="color:#00D4FF;">{train_n} / {val_n} / {test_n}</span></div>'
            '<div style="margin-top:0.85rem;font-size:0.82rem;color:#94A3B8;line-height:1.55;">'
            'Tautan dataset resmi: '
            '<a href="https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset" '
            'target="_blank" style="color:#38BDF8;text-decoration:none;">'
            'kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset</a>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    with col_cfg:
        hog_p = hog_cfg.get("hog_parameters", {})
        svm_best_p = _format_dict_inline(svm_info.get("best_hyperparameters", {}))
        rf_best_p = _format_dict_inline(rf_info.get("best_hyperparameters", {}))
        svm_size = svm_info.get("model_size_mb", "-")
        rf_size = rf_info.get("model_size_mb", "-")

        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.75rem;">Active Model &amp; Feature Specs</div>'
            f'<div class="ns-status-row"><span>Resolusi &amp; Kanal Input</span><span class="ns-mono">{img_size[0]}x{img_size[1]} Grayscale</span></div>'
            f'<div class="ns-status-row"><span>Parameter HOG</span><span class="ns-mono">orient={hog_p.get("orientations", 9)}, cell={tuple(hog_p.get("pixels_per_cell", [16, 16]))}, block={tuple(hog_p.get("cells_per_block", [2, 2]))}</span></div>'
            f'<div class="ns-status-row"><span>Dimensi Vektor Fitur</span><span class="ns-mono" style="color:#00D4FF;">{n_features:,} ({hog_cfg.get("dtype", "float32")})</span></div>'
            f'<div class="ns-status-row"><span>Best SVM Params</span><span class="ns-mono">{svm_best_p}</span></div>'
            f'<div class="ns-status-row"><span>Best RF Params</span><span class="ns-mono">{rf_best_p}</span></div>'
            f'<div class="ns-status-row"><span>Ukuran Model (SVM / RF)</span><span class="ns-mono">{svm_size} MB / {rf_size} MB</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # ==========================================================================
    # 4. RINGKASAN 4 KELAS TARGET
    # ==========================================================================
    st.markdown(
        '<div class="ns-section-title">Target Classification Categories</div>'
        '<div class="ns-section-sub">Deskripsi edukatif singkat untuk keempat kelas yang dipelajari oleh kedua model klasifikasi.</div>',
        unsafe_allow_html=True,
    )

    final_counts = ds.get("final_class_counts", {})
    class_cols = st.columns(4, gap="medium")
    for col, (cls_name, info) in zip(class_cols, CLASS_EDUCATIONAL_INFO.items()):
        count_val = final_counts.get(cls_name, "-")
        accent = info["accent"]
        with col:
            st.markdown(
                f'<div class="ns-class-card" style="border-top: 3px solid {accent};">'
                f'<div class="ns-kpi-label" style="color:{accent};">Class // {count_val} scans</div>'
                f'<h4 style="margin:0.4rem 0 0.5rem 0;font-size:1.08rem;color:#F8FAFC;">{cls_name}</h4>'
                f'<p style="color:#94A3B8;font-size:0.82rem;line-height:1.58;margin:0;">{info["summary"]}</p>'
                '</div>',
                unsafe_allow_html=True,
            )

    # ==========================================================================
    # 5. TECH STACK, ARSITEKTUR MODULAR, DAN BATASAN SISTEM
    # ==========================================================================
    st.markdown(
        '<div class="ns-section-title">Technology Stack, Modularity &amp; Limitations</div>'
        '<div class="ns-section-sub">Rincian teknologi yang digunakan serta transparansi keterbatasan metode Machine Learning klasik.</div>',
        unsafe_allow_html=True,
    )

    b_left, b_right = st.columns(2, gap="medium")
    with b_left:
        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label" style="color:#00D4FF;">Technology Stack &amp; Codebase Structure</div>'
            '<div class="ns-tech-chip-wrap">'
            '<span class="ns-tech-chip">Python 3.11</span>'
            '<span class="ns-tech-chip">Streamlit</span>'
            '<span class="ns-tech-chip">Scikit-learn</span>'
            '<span class="ns-tech-chip">Scikit-image (HOG)</span>'
            '<span class="ns-tech-chip">OpenCV</span>'
            '<span class="ns-tech-chip">NumPy &amp; Pandas</span>'
            '<span class="ns-tech-chip">Plotly</span>'
            '<span class="ns-tech-chip">Matplotlib &amp; Seaborn</span>'
            '<span class="ns-tech-chip">Joblib</span>'
            '</div>'
            '<div style="margin-top:1.05rem;font-size:0.83rem;color:#CBD5E1;line-height:1.65;">'
            '<strong>Arsitektur Modular:</strong><br/>'
            '<span class="ns-mono" style="color:#7DD3FC;">src/preprocessing.py</span> &mdash; Audit data, deteksi leakage, split &amp; preprocessing.<br/>'
            '<span class="ns-mono" style="color:#7DD3FC;">src/feature_extraction.py</span> &mdash; Ekstraksi vektor fitur &amp; visualisasi HOG.<br/>'
            '<span class="ns-mono" style="color:#7DD3FC;">src/train_svm.py &amp; train_random_forest.py</span> &mdash; Tuning CV &amp; serialisasi model.<br/>'
            '<span class="ns-mono" style="color:#7DD3FC;">src/evaluation.py</span> &mdash; Evaluasi Test Set, Confusion Matrix, &amp; grafik.<br/>'
            '<span class="ns-mono" style="color:#7DD3FC;">src/prediction.py &amp; app.py + src/views/</span> &mdash; Inferensi real-time &amp; UI 5 halaman.'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    with b_right:
        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label" style="color:#F59E0B;">System Limitations &amp; Responsible AI</div>'
            '<ul class="ns-limit-list">'
            '<li><strong>Sensitivitas Fitur HOG:</strong> HOG memodelkan pola kontur dan gradien lokal 2D, '
            'sehingga performanya dapat menurun pada citra dengan rotasi ekstrem, artefak noise berat, atau '
            'pencahayaan/kontras yang sangat berbeda dari distribusi dataset latih.</li>'
            '<li><strong>Cakupan 4 Kelas Tertutup:</strong> Model selalu memetakan setiap gambar yang diunggah '
            'ke salah satu dari 4 kelas latih (Glioma, Meningioma, Pituitary, No Tumor). Mengunggah gambar '
            'non-MRI akan tetap menghasilkan prediksi kelas secara paksa (<em>out-of-distribution input</em>).</li>'
            '<li><strong>Makna Skor Confidence:</strong> Persentase confidence merupakan keluaran matematis '
            '(Platt Scaling pada SVM / proporsi voting pada Random Forest), bukan tingkat kepastian klinis.</li>'
            '<li><strong>Penggunaan Akademik:</strong> Sistem belum melalui uji validasi klinis maupun '
            'sertifikasi perangkat medis sehingga dilarang dipakai sebagai dasar pengambilan keputusan terapi.</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Disclaimer Medis Resmi
    st.markdown(
        f'<div class="ns-disclaimer"><strong>CATATAN NON-DIAGNOSTIK:</strong> {MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )