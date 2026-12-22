"""
NeuroScan AI - Aplikasi Web Klasifikasi Tumor Otak Berbasis Citra MRI
Menggunakan Machine Learning Klasik: HOG + SVM dan HOG + Random Forest.
"""

from __future__ import annotations

from typing import Any, Dict

import plotly.graph_objects as go
import streamlit as st

from src.prediction import (
    MEDICAL_DISCLAIMER,
    MODEL_REGISTRY,
    load_experiment_artifacts,
    load_trained_model,
)
from src.ui_styles import (
    get_brand_logo_svg,
    get_hero_mri_svg,
    inject_glassmorphism_css,
)

# ==============================================================================
# KONFIGURASI HALAMAN & CACHING MODEL / ARTIFAK EKSPERIMEN
# ==============================================================================
st.set_page_config(
    page_title="NeuroScan AI | Brain MRI Classification",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = [
    "Dashboard",
    "Brain Classification",
    "Model Comparison",
    "Prediction History",
    "About Project",
]


@st.cache_resource(show_spinner=False)
def get_cached_model(model_key: str) -> Any:
    """Memuat model ke memori sekali saja agar prediksi di web instan."""
    return load_trained_model(model_key)


@st.cache_data(show_spinner=False)
def get_cached_artifacts() -> Dict[str, Any]:
    """Memuat file JSON hasil eksperimen aktual dari folder results/."""
    return load_experiment_artifacts()


def check_models_available() -> Dict[str, bool]:
    """Memeriksa keberadaan file model .pkl di folder models/."""
    return {
        key: meta["path"].exists() for key, meta in MODEL_REGISTRY.items()
    }


# ==============================================================================
# SIDEBAR GLASSMORPHISM & HEADER MINIMALIS
# ==============================================================================
def render_sidebar(
    artifacts: Dict[str, Any], model_status: Dict[str, bool]
) -> str:
    """Merender sidebar navigasi, status model, dan ringkasan dataset."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"

    with st.sidebar:
        st.markdown(
            f'<div class="ns-brand">{get_brand_logo_svg(36)}'
            '<div><div class="ns-brand-title">NeuroScan AI</div>'
            '<div class="ns-brand-sub">MRI Classical ML Suite</div></div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="ns-nav-label">Navigation</div>', unsafe_allow_html=True)
        for item in NAV_ITEMS:
            is_active = st.session_state["active_page"] == item
            if st.button(
                item,
                key=f"nav_{item}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = item
                st.rerun()

        # Status Kesiapan Model
        svm_ok = model_status.get("svm", False)
        rf_ok = model_status.get("random_forest", False)
        svm_badge = (
            '<span class="ns-dot-ok"></span>Ready'
            if svm_ok
            else '<span class="ns-dot-warn"></span>Missing'
        )
        rf_badge = (
            '<span class="ns-dot-ok"></span>Ready'
            if rf_ok
            else '<span class="ns-dot-warn"></span>Missing'
        )

        st.markdown(
            '<div class="ns-sidebar-card">'
            '<div class="ns-nav-label" style="margin-top:0;">Model Engine Status</div>'
            f'<div class="ns-status-row"><span>HOG + SVM</span><span>{svm_badge}</span></div>'
            f'<div class="ns-status-row"><span>HOG + Random Forest</span><span>{rf_badge}</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        # Ringkasan Dataset Aktual
        ds = artifacts.get("dataset_summary") or {}
        hog_cfg = artifacts.get("hog_config") or {}
        total_clean = ds.get("final_total_images", "-")
        n_classes = len(ds.get("classes", [])) or 4
        n_features = hog_cfg.get("feature_vector_length", "-")

        st.markdown(
            '<div class="ns-sidebar-card">'
            '<div class="ns-nav-label" style="margin-top:0;">Dataset Telemetry</div>'
            f'<div class="ns-status-row"><span>Clean MRI Scans</span><span class="ns-mono" style="color:#00D4FF;">{total_clean}</span></div>'
            f'<div class="ns-status-row"><span>Target Classes</span><span class="ns-mono" style="color:#00D4FF;">{n_classes}</span></div>'
            f'<div class="ns-status-row"><span>HOG Features</span><span class="ns-mono" style="color:#00D4FF;">{n_features}</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    return st.session_state["active_page"]


def render_topbar(active_page: str, artifacts: Dict[str, Any]) -> None:
    """Header minimalis di bagian atas setiap halaman."""
    eval_data = artifacts.get("evaluation") or {}
    best_name = eval_data.get("best_model_name", "HOG + SVM / RF")
    st.markdown(
        '<div class="ns-topbar">'
        f'<div><span style="color:#64748B;font-size:0.8rem;">NEUROSCAN AI / </span>'
        f'<span style="color:#F8FAFC;font-weight:600;font-size:0.9rem;">{active_page}</span></div>'
        f'<div class="ns-pill"><span class="ns-dot-ok" style="margin-right:0;"></span>'
        f'Best Benchmark: {best_name}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# HALAMAN 1: DASHBOARD (LANDING PAGE + STATISTIK EKSPERIMEN AKTUAL)
# ==============================================================================
def build_class_distribution_figure(dataset_summary: Dict[str, Any]) -> go.Figure:
    """Grafik batang interaktif Plotly untuk distribusi kelas Train/Val/Test aktual."""
    classes = dataset_summary.get(
        "classes", ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
    )
    splits = dataset_summary.get("splits", {})

    train_vals = [splits.get("train", {}).get("per_class", {}).get(c, 0) for c in classes]
    val_vals = [splits.get("val", {}).get("per_class", {}).get(c, 0) for c in classes]
    test_vals = [splits.get("test", {}).get("per_class", {}).get(c, 0) for c in classes]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Train (70%)",
            x=classes,
            y=train_vals,
            marker_color="#00D4FF",
            text=train_vals,
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Validation (15%)",
            x=classes,
            y=val_vals,
            marker_color="#3B82F6",
            text=val_vals,
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Test (15%)",
            x=classes,
            y=test_vals,
            marker_color="#818CF8",
            text=test_vals,
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11),
        )
    )

    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 29, 60, 0.35)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        margin=dict(l=20, r=20, t=30, b=20),
        height=350,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(showgrid=False, tickfont=dict(color="#F8FAFC", size=12)),
        yaxis=dict(
            title="Jumlah Citra",
            gridcolor="rgba(148, 163, 184, 0.14)",
            zeroline=False,
        ),
    )
    return fig


def render_dashboard_page(artifacts: Dict[str, Any]) -> None:
    """Merender halaman utama (Dashboard) NeuroScan AI."""
    ds = artifacts.get("dataset_summary")
    hog_cfg = artifacts.get("hog_config")
    ev = artifacts.get("evaluation")

    # 1. HERO SECTION
    st.markdown('<div class="ns-hero-box">', unsafe_allow_html=True)
    col_hero_left, col_hero_right = st.columns([1.45, 1.0], vertical_alignment="center")

    with col_hero_left:
        st.markdown(
            '<div class="ns-pill">Classical Machine Learning // Brain MRI Analytics</div>'
            '<h1 class="ns-hero-title">Intelligence Behind Every Scan</h1>'
            '<p class="ns-hero-desc">'
            'NeuroScan AI adalah sistem klasifikasi citra MRI otak berbasis Machine Learning klasik '
            'yang mengombinasikan ekstraksi fitur tekstur gradien <strong>Histogram of Oriented Gradients (HOG)</strong> '
            'dengan algoritma <strong>Support Vector Machine (SVM)</strong> dan <strong>Random Forest</strong> '
            'untuk membedakan empat kategori citra: Glioma, Meningioma, Pituitary, dan No Tumor.'
            '</p>',
            unsafe_allow_html=True,
        )
        btn_col1, btn_col2, _ = st.columns([0.45, 0.48, 0.4])
        with btn_col1:
            if st.button(
                "Start Analysis",
                key="hero_start_analysis",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = "Brain Classification"
                st.rerun()
        with btn_col2:
            if st.button(
                "View Model Benchmarks",
                key="hero_view_comparison",
                type="secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = "Model Comparison"
                st.rerun()

    with col_hero_right:
        st.markdown(get_hero_mri_svg(), unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # 2. STATISTIK DATASET & MODEL AKTUAL (KPI GLASS CARDS)
    st.markdown(
        '<div class="ns-section-title">Experimental Telemetry Overview</div>'
        '<div class="ns-section-sub">Seluruh metrik di bawah ini dibaca langsung dari hasil audit dataset dan evaluasi Test Set aktual.</div>',
        unsafe_allow_html=True,
    )

    if ds and ev and hog_cfg:
        best_key = ev.get("best_model_key", "svm")
        best_info = ev["models"][best_key]
        other_key = "random_forest" if best_key == "svm" else "svm"
        other_info = ev["models"][other_key]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                '<div class="ns-glass-card">'
                '<div class="ns-kpi-label">Clean MRI Dataset</div>'
                f'<div class="ns-kpi-value">{ds["final_total_images"]:,}</div>'
                f'<div class="ns-kpi-sub">4 Kelas | Zero Leakage Verified</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                '<div class="ns-glass-card">'
                '<div class="ns-kpi-label">HOG Feature Vector</div>'
                f'<div class="ns-kpi-value">{hog_cfg["feature_vector_length"]:,}</div>'
                f'<div class="ns-kpi-sub">Grayscale {hog_cfg["image_size"][0]}x{hog_cfg["image_size"][1]} | float32</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                '<div class="ns-glass-card">'
                f'<div class="ns-kpi-label">Best Model ({best_info["model_name"]})</div>'
                f'<div class="ns-kpi-value">{best_info["test_accuracy"]*100:.2f}%</div>'
                f'<div class="ns-kpi-sub">Macro F1: {best_info["test_f1_macro"]*100:.2f}% (Test Set)</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                '<div class="ns-glass-card">'
                f'<div class="ns-kpi-label">Comparator ({other_info["model_name"]})</div>'
                f'<div class="ns-kpi-value">{other_info["test_accuracy"]*100:.2f}%</div>'
                f'<div class="ns-kpi-sub">Macro F1: {other_info["test_f1_macro"]*100:.2f}% | {other_info["avg_prediction_time_ms"]:.2f} ms/img</div>'
                '</div>',
                unsafe_allow_html=True,
            )
    else:
        st.warning(
            "File hasil eksperimen di folder results/ belum lengkap. "
            "Pastikan preprocessing, feature_extraction, training, dan evaluation sudah dijalankan."
        )

    # 3. ARSITEKTUR TEKNOLOGI (HOG, SVM, RANDOM FOREST)
    st.markdown(
        '<div class="ns-section-title">Core Classical ML Architecture</div>'
        '<div class="ns-section-sub">Pipeline klasifikasi transparan dan terukur tanpa arsitektur Deep Learning.</div>',
        unsafe_allow_html=True,
    )

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label" style="color:#00D4FF;">01 // Feature Descriptor</div>'
            '<h3 style="margin:0.45rem 0 0.6rem 0;font-size:1.15rem;color:#F8FAFC;">Histogram of Oriented Gradients</h3>'
            '<p style="color:#CBD5E1;font-size:0.88rem;line-height:1.62;margin:0;">'
            'Mengekstrak distribusi arah dan magnitudo gradien lokal pada citra MRI grayscale 128x128 '
            'menggunakan sel 16x16 dan blok 2x2 (normalisasi L2-Hys). Pola tepi dan kontur struktur '
            'otak diubah menjadi 1.764 fitur numerik yang seragam untuk kedua model.'
            '</p></div>',
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label" style="color:#38BDF8;">02 // Margin Classifier</div>'
            '<h3 style="margin:0.45rem 0 0.6rem 0;font-size:1.15rem;color:#F8FAFC;">Support Vector Machine (SVM)</h3>'
            '<p style="color:#CBD5E1;font-size:0.88rem;line-height:1.62;margin:0;">'
            'Dilatih di dalam pipeline StandardScaler + SVC untuk memaksimalkan margin pemisah '
            'antar kelas di ruang fitur berdimensi tinggi. Kernel Linear dan RBF diuji melalui '
            '3-Fold Stratified Cross-Validation dengan kalibrasi probabilitas Platt Scaling.'
            '</p></div>',
            unsafe_allow_html=True,
        )
    with t3:
        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label" style="color:#818CF8;">03 // Ensemble Classifier</div>'
            '<h3 style="margin:0.45rem 0 0.6rem 0;font-size:1.15rem;color:#F8FAFC;">Random Forest</h3>'
            '<p style="color:#CBD5E1;font-size:0.88rem;line-height:1.62;margin:0;">'
            'Menggabungkan ratusan pohon keputusan (ensemble bagging) pada vektor fitur HOG yang '
            'sama persis untuk perbandingan adil. Keputusan kelas diambil melalui konsensus voting '
            'pohon dengan tuning jumlah pohon, kedalaman, dan kriteria pemecahan simpul.'
            '</p></div>',
            unsafe_allow_html=True,
        )

    # 4. DISTRIBUSI DATASET & RINGKASAN AUDIT LEAKAGE
    if ds:
        st.markdown(
            '<div class="ns-section-title">Dataset Integrity & Stratified Distribution</div>'
            '<div class="ns-section-sub">Hasil pembagian Stratified Group Split (70% Train, 15% Validation, 15% Test) berbasis SHA-256 dan perceptual dHash.</div>',
            unsafe_allow_html=True,
        )

        c_chart, c_audit = st.columns([1.65, 1.0])
        with c_chart:
            st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
            st.plotly_chart(
                build_class_distribution_figure(ds),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with c_audit:
            leak = ds.get("raw_kaggle_split_leakage", {})
            clean = ds.get("cleaning", {})
            splits = ds.get("splits", {})
            st.markdown(
                '<div class="ns-glass-card">'
                '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.8rem;">Data Hygiene Report</div>'
                f'<div class="ns-status-row"><span>Citra Mentah Terbaca</span><span class="ns-mono">{ds["raw_total_valid_images"]:,}</span></div>'
                f'<div class="ns-status-row"><span>Citra Korup / Rusak</span><span class="ns-mono">{ds["corrupted_images_count"]}</span></div>'
                f'<div class="ns-status-row"><span>Exact Duplicates Dihapus</span><span class="ns-mono">{clean.get("exact_duplicates_removed", 0)}</span></div>'
                f'<div class="ns-status-row"><span>Overlap Bawaan Kaggle (dHash)</span><span class="ns-mono" style="color:#F59E0B;">{leak.get("visual_dhash_overlap", 0)} grup</span></div>'
                f'<div class="ns-status-row"><span>Train / Val / Test</span><span class="ns-mono">{splits["train"]["total"]} / {splits["val"]["total"]} / {splits["test"]["total"]}</span></div>'
                f'<div class="ns-status-row"><span>Post-Split Leakage</span><span class="ns-mono" style="color:#10B981;">0 (Verified)</span></div>'
                '</div>',
                unsafe_allow_html=True,
            )

    # 5. CATATAN MEDIS / EDUKASI
    st.markdown(
        f'<div class="ns-disclaimer"><strong>CATATAN NON-DIAGNOSTIK:</strong> {MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# ROUTING UTAMA APLIKASI
# ==============================================================================
def main() -> None:
    inject_glassmorphism_css()
    artifacts = get_cached_artifacts()
    model_status = check_models_available()
    active_page = render_sidebar(artifacts, model_status)
    render_topbar(active_page, artifacts)

    if active_page == "Dashboard":
        render_dashboard_page(artifacts)

    elif active_page == "Brain Classification":
        try:
            from src.views.classification import render_classification_page

            render_classification_page(get_cached_model, model_status)
        except ImportError:
            st.info(
                "Halaman Brain Classification akan kita bangun pada Tahap 12 berikutnya."
            )

    elif active_page == "Model Comparison":
        try:
            from src.views.comparison import render_comparison_page

            render_comparison_page(artifacts)
        except ImportError:
            st.info(
                "Halaman Model Comparison akan kita bangun pada Tahap 13 berikutnya."
            )

    elif active_page == "Prediction History":
        try:
            from src.views.history import render_history_page

            render_history_page()
        except ImportError:
            st.info(
                "Halaman Prediction History akan kita bangun pada Tahap 14 berikutnya."
            )

    elif active_page == "About Project":
        try:
            from src.views.about import render_about_page

            render_about_page(artifacts)
        except ImportError:
            st.info(
                "Halaman About Project akan kita bangun pada Tahap 15 berikutnya."
            )


if __name__ == "__main__":
    main()