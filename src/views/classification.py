"""
Halaman 2: Brain Classification - NeuroScan AI
Menyediakan antarmuka upload citra MRI bergaya Glassmorphism, pemilihan model
(HOG + SVM atau HOG + Random Forest), inferensi real-time, visualisasi probabilitas
4 kelas, inspeksi fitur HOG, dan pencatatan otomatis ke Prediction History.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

import plotly.graph_objects as go
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.prediction import (
    MEDICAL_DISCLAIMER,
    MODEL_REGISTRY,
    load_prediction_history,
    predict_mri_image,
    save_prediction_record,
)
from src.preprocessing import CLASS_NAMES

CLASSIFICATION_CSS = """
<style>
/* Glassmorphism Dropzone untuk Upload Citra MRI */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(13, 27, 58, 0.52) !important;
    border: 1.5px dashed rgba(0, 212, 255, 0.45) !important;
    border-radius: 16px !important;
    padding: 1.35rem 1.2rem !important;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    transition: border-color 0.25s ease, background 0.25s ease, box-shadow 0.25s ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(0, 212, 255, 0.85) !important;
    background: rgba(15, 34, 72, 0.68) !important;
    box-shadow: 0 0 22px rgba(0, 212, 255, 0.14);
}

[data-testid="stFileUploaderDropzone"] small {
    color: #94A3B8 !important;
}

/* Styling Radio Pemilihan Model agar tampak modern */
div[role="radiogroup"] {
    gap: 0.6rem;
}

div[role="radiogroup"] > label {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 12px;
    padding: 0.55rem 0.9rem;
    transition: all 0.2s ease;
}

div[role="radiogroup"] > label:hover {
    border-color: rgba(0, 212, 255, 0.45);
    background: rgba(0, 212, 255, 0.08);
}

/* Kartu hasil prediksi utama */
.ns-result-banner {
    background: linear-gradient(135deg, rgba(13, 27, 58, 0.82) 0%, rgba(9, 19, 42, 0.72) 100%);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-radius: 18px;
    padding: 1.45rem 1.55rem;
    box-shadow: 0 16px 38px rgba(0, 0, 0, 0.34);
    margin-bottom: 1.1rem;
}

.ns-pred-class {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.05rem;
    font-weight: 700;
    line-height: 1.15;
    margin: 0.3rem 0 0.45rem 0;
}

.ns-meta-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 1rem;
}

.ns-meta-box {
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 0.65rem 0.8rem;
}

.ns-meta-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
}

.ns-meta-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.95rem;
    font-weight: 600;
    color: #F8FAFC;
    margin-top: 0.2rem;
}

.ns-explain-box {
    background: rgba(0, 212, 255, 0.06);
    border: 1px solid rgba(0, 212, 255, 0.22);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    margin-top: 0.9rem;
    font-size: 0.84rem;
    color: #CBD5E1;
    line-height: 1.58;
}

.ns-empty-state {
    background: rgba(13, 25, 52, 0.46);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 18px;
    padding: 2rem 1.7rem;
    backdrop-filter: blur(16px);
}

.ns-step-item {
    display: flex;
    gap: 12px;
    align-items: flex-start;
    padding: 0.75rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}

.ns-step-item:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.ns-step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    color: #00D4FF;
    background: rgba(0, 212, 255, 0.12);
    border: 1px solid rgba(0, 212, 255, 0.3);
    border-radius: 8px;
    padding: 0.22rem 0.5rem;
    flex-shrink: 0;
}

@media (max-width: 768px) {
    .ns-meta-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def _build_probability_chart(
    probabilities: Dict[str, float],
    predicted_class: str,
    accent_color: str,
) -> go.Figure:
    """Membuat grafik batang horizontal interaktif untuk distribusi probabilitas 4 kelas."""
    # Urutkan dari probabilitas tertinggi ke terendah
    sorted_items = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    labels = [item[0] for item in sorted_items][::-1]
    values_pct = [round(item[1] * 100.0, 2) for item in sorted_items][::-1]

    bar_colors = [
        accent_color if lbl == predicted_class else "rgba(59, 130, 246, 0.55)"
        for lbl in labels
    ]

    fig = go.Figure(
        go.Bar(
            x=values_pct,
            y=labels,
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(color="rgba(255,255,255,0.18)", width=1),
            ),
            text=[f"{v:.2f}%" for v in values_pct],
            textposition="outside",
            textfont=dict(color="#F8FAFC", size=12, family="JetBrains Mono, monospace"),
            hovertemplate="<b>%{y}</b><br>Probabilitas: %{x:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 29, 60, 0.35)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        margin=dict(l=12, r=55, t=14, b=16),
        height=235,
        xaxis=dict(
            range=[0, 112],
            title="Skor Probabilitas (%)",
            gridcolor="rgba(148, 163, 184, 0.14)",
            zeroline=False,
            tickfont=dict(color="#94A3B8", size=10),
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(color="#F8FAFC", size=12),
        ),
    )
    return fig


def _sync_session_history(new_record: Dict[str, Any]) -> None:
    """Menyinkronkan riwayat prediksi ke session_state agar selalu tampil instan."""
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = load_prediction_history()

    existing = st.session_state["prediction_history"]
    # Hindari duplikasi jika record teratas sudah identik persis
    if not existing or existing[0] != new_record:
        existing.insert(0, new_record)
        st.session_state["prediction_history"] = existing[:200]


def render_classification_page(
    get_cached_model: Callable[[str], Any],
    model_status: Dict[str, bool],
) -> None:
    """Merender halaman klasifikasi citra MRI NeuroScan AI."""
    st.markdown(CLASSIFICATION_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="ns-section-title" style="margin-top:0.2rem;">Brain MRI Classification Engine</div>'
        '<div class="ns-section-sub">'
        'Unggah citra MRI otak, pilih algoritma Machine Learning klasik (HOG + SVM atau HOG + Random Forest), '
        'lalu jalankan analisis untuk melihat hasil klasifikasi beserta visualisasi gradien HOG.'
        '</div>',
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.0, 1.32], gap="large")

    # ==========================================================================
    # KOLOM KIRI: PEMILIHAN MODEL, UPLOAD PANEL, PREVIEW, TOMBOL ANALYZE
    # ==========================================================================
    with col_left:
        st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.55rem;">'
            '01 // Select Classification Model</div>',
            unsafe_allow_html=True,
        )

        model_options = {
            "HOG + SVM": "svm",
            "HOG + Random Forest": "random_forest",
        }
        selected_label = st.radio(
            "Pilih model klasifikasi",
            options=list(model_options.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )
        selected_model_key = model_options[selected_label]
        is_model_ready = model_status.get(selected_model_key, False)
        selected_meta = MODEL_REGISTRY[selected_model_key]

        status_dot = "ns-dot-ok" if is_model_ready else "ns-dot-warn"
        status_text = "Model siap digunakan" if is_model_ready else "File model belum ditemukan"
        st.markdown(
            f'<div style="font-size:0.78rem;color:#94A3B8;margin:0.35rem 0 1.1rem 0;">'
            f'<span class="{status_dot}"></span><strong>{selected_label}</strong> &mdash; '
            f'{status_text} ({selected_meta["score_method"]})</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.55rem;">'
            '02 // Upload Brain MRI Scan</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Drag and drop citra MRI (JPG, PNG, BMP, TIFF, WEBP)",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
            label_visibility="collapsed",
            help="Unggah satu citra MRI otak potongan aksial, koronal, atau sagital.",
        )

        pil_image: Image.Image | None = None
        if uploaded_file is not None:
            try:
                pil_image = Image.open(uploaded_file)
                pil_image.load()
            except (UnidentifiedImageError, OSError):
                st.error(
                    "File yang diunggah tidak dapat dibaca sebagai gambar valid. "
                    "Silakan unggah file citra MRI berformat JPG atau PNG yang tidak rusak."
                )
                pil_image = None

        if pil_image is not None:
            st.markdown(
                '<div class="ns-kpi-label" style="color:#94A3B8;margin:0.95rem 0 0.5rem 0;">'
                'Uploaded MRI Preview</div>',
                unsafe_allow_html=True,
            )
            st.image(
                pil_image,
                caption=f"{uploaded_file.name} ({pil_image.size[0]} x {pil_image.size[1]} px | {pil_image.mode})",
                use_container_width=True,
            )

            st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
            analyze_clicked = st.button(
                "Analyze Image",
                key="btn_analyze_mri",
                type="primary",
                use_container_width=True,
                disabled=not is_model_ready,
            )

            if analyze_clicked:
                with st.spinner(
                    f"Mengekstrak 1.764 fitur HOG dan menjalankan inferensi {selected_label}..."
                ):
                    try:
                        model_obj = get_cached_model(selected_model_key)
                        result = predict_mri_image(
                            image_input=pil_image,
                            model_key=selected_model_key,
                            loaded_model=model_obj,
                        )
                        record = save_prediction_record(uploaded_file.name, result)
                        _sync_session_history(record)

                        st.session_state["last_prediction"] = {
                            "filename": uploaded_file.name,
                            "file_size": uploaded_file.size,
                            "result": result,
                        }
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat memproses prediksi: {exc}")
        else:
            st.markdown(
                '<div style="font-size:0.82rem;color:#64748B;margin-top:0.8rem;line-height:1.55;">'
                'Tips pengujian lokal: Anda dapat mengambil contoh gambar MRI dari folder '
                '<span class="ns-mono" style="color:#7DD3FC;">data/raw/Testing/</span> '
                'pada komputer Anda untuk menguji 4 kategori kelas.'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # ==========================================================================
    # KOLOM KANAN: HASIL KLASIFIKASI, PROBABILITAS, & INSPEKSI FITUR HOG
    # ==========================================================================
    with col_right:
        last_pred_bundle = st.session_state.get("last_prediction")
        show_result = (
            uploaded_file is not None
            and last_pred_bundle is not None
            and last_pred_bundle.get("filename") == uploaded_file.name
            and last_pred_bundle.get("file_size") == uploaded_file.size
        )

        if not show_result:
            st.markdown(
                '<div class="ns-empty-state">'
                '<div class="ns-pill" style="margin-bottom:0.9rem;">Awaiting MRI Input</div>'
                '<h3 style="margin:0 0 0.45rem 0;font-size:1.35rem;color:#F8FAFC;">'
                'Ready to Classify Brain MRI Scan</h3>'
                '<p style="color:#94A3B8;font-size:0.9rem;line-height:1.6;margin-bottom:1.25rem;">'
                'Unggah citra MRI di panel sebelah kiri lalu klik tombol <strong>Analyze Image</strong>. '
                'Sistem akan menjalankan alur Machine Learning klasik secara berurutan:'
                '</p>'
                '<div class="ns-step-item">'
                '<div class="ns-step-num">STEP 01</div>'
                '<div><strong style="color:#F8FAFC;font-size:0.9rem;">Standardized Preprocessing</strong>'
                '<div style="color:#94A3B8;font-size:0.83rem;margin-top:2px;">Konversi citra ke grayscale 1 kanal, '
                'resize seragam 128x128 piksel (INTER_AREA), dan normalisasi intensitas [0.0, 1.0].</div></div>'
                '</div>'
                '<div class="ns-step-item">'
                '<div class="ns-step-num">STEP 02</div>'
                '<div><strong style="color:#F8FAFC;font-size:0.9rem;">HOG Feature Extraction</strong>'
                '<div style="color:#94A3B8;font-size:0.83rem;margin-top:2px;">Menghitung orientasi gradien lokal '
                '(9 orientasi, sel 16x16, blok 2x2, normalisasi L2-Hys) menjadi 1.764 vektor fitur numerik.</div></div>'
                '</div>'
                '<div class="ns-step-item">'
                '<div class="ns-step-num">STEP 03</div>'
                '<div><strong style="color:#F8FAFC;font-size:0.9rem;">Classical ML Inference & Confidence</strong>'
                '<div style="color:#94A3B8;font-size:0.83rem;margin-top:2px;">Mengklasifikasikan citra ke salah satu dari '
                '4 kelas (Glioma, Meningioma, Pituitary, No Tumor) disertai distribusi probabilitas terkalibrasi.</div></div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            res = last_pred_bundle["result"]
            cls_info = res["class_info"]
            accent = cls_info["accent"]

            # 1. Banner Hasil Prediksi Utama
            st.markdown(
                f'<div class="ns-result-banner" style="border: 1px solid {accent}88;">'
                f'<div class="ns-kpi-label" style="color:{accent};">Classification Result // {res["model_name"]}</div>'
                f'<div class="ns-pred-class" style="color:#F8FAFC;">{res["predicted_class"]}</div>'
                f'<div style="color:#CBD5E1;font-size:0.88rem;line-height:1.58;">{cls_info["summary"]}</div>'
                '<div class="ns-meta-grid">'
                '<div class="ns-meta-box">'
                '<div class="ns-meta-label">Confidence Score</div>'
                f'<div class="ns-meta-val" style="color:{accent};">{res["confidence_percent"]:.2f}%</div>'
                '</div>'
                '<div class="ns-meta-box">'
                '<div class="ns-meta-label">Inference Latency</div>'
                f'<div class="ns-meta-val">{res["inference_time_ms"]:.2f} ms</div>'
                '</div>'
                '<div class="ns-meta-box">'
                '<div class="ns-meta-label">HOG Features</div>'
                f'<div class="ns-meta-val">{res["feature_length"]:,} dims</div>'
                '</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            # 2. Grafik Probabilitas 4 Kelas + Penjelasan Metodologi Confidence
            st.markdown('<div class="ns-glass-card" style="margin-bottom:1.1rem;">', unsafe_allow_html=True)
            st.markdown(
                '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.3rem;">'
                'Class Probability Distribution</div>',
                unsafe_allow_html=True,
            )
            prob_fig = _build_probability_chart(
                res["probabilities"], res["predicted_class"], accent
            )
            st.plotly_chart(
                prob_fig,
                use_container_width=True,
                config={"displayModeBar": False},
            )

            st.markdown(
                '<div class="ns-explain-box">'
                f'<strong style="color:#7DD3FC;">Metodologi Skor ({res["score_method"]}):</strong><br/>'
                f'{res["score_explanation"]}'
                '</div>',
                unsafe_allow_html=True,
            )

            # Tampilkan skor margin mentah khusus SVM dalam expander teknis
            if res.get("decision_scores"):
                with st.expander("Lihat Skor Margin Mentah SVM (Decision Function)"):
                    score_cols = st.columns(len(CLASS_NAMES))
                    for idx, cls_name in enumerate(CLASS_NAMES):
                        val = res["decision_scores"].get(cls_name, 0.0)
                        score_cols[idx].metric(label=cls_name, value=f"{val:.4f}")
                    st.caption(
                        "Nilai decision_function menunjukkan skor jarak relatif terhadap hyperplane pemisah "
                        "multiclass SVM sebelum dikalibrasi menjadi probabilitas."
                    )

            st.markdown("</div>", unsafe_allow_html=True)

            # 3. Inspeksi Visual Preprocessing & Gradien HOG
            st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
            st.markdown(
                '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.75rem;">'
                'Feature Extraction Inspector (Apa yang Dilihat Model)</div>',
                unsafe_allow_html=True,
            )
            v1, v2 = st.columns(2)
            with v1:
                st.image(
                    res["preprocessed_display"],
                    caption="1. Input Grayscale (128x128)",
                    use_container_width=True,
                )
            with v2:
                st.image(
                    res["hog_display"],
                    caption="2. Representasi Gradien HOG (1.764 fitur)",
                    use_container_width=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

    # Disclaimer Medis di bagian bawah halaman
    st.markdown(
        f'<div class="ns-disclaimer"><strong>CATATAN NON-DIAGNOSTIK:</strong> {MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )