"""
Halaman 3: Model Comparison - NeuroScan AI
Menampilkan evaluasi komparatif aktual antara HOG + SVM dan HOG + Random Forest
pada Test Set: Accuracy, Macro Precision/Recall/F1, metrik per kelas,
Confusion Matrix interaktif, efisiensi waktu training/prediksi, dan hasil CV tuning.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.prediction import MEDICAL_DISCLAIMER

COMPARISON_CSS = """
<style>
.ns-winner-banner {
    background: linear-gradient(135deg, rgba(0, 212, 255, 0.14) 0%, rgba(37, 99, 235, 0.18) 55%, rgba(11, 20, 44, 0.85) 100%);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(0, 212, 255, 0.42);
    border-radius: 20px;
    padding: 1.55rem 1.75rem;
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.34), 0 0 24px rgba(0, 212, 255, 0.08);
    margin-bottom: 1.5rem;
}

.ns-winner-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.75rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0.4rem 0 0.55rem 0;
}

.ns-winner-text {
    color: #CBD5E1;
    font-size: 0.92rem;
    line-height: 1.65;
    margin: 0;
}

.ns-stat-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-top: 1.15rem;
}

.ns-stat-chip {
    background: rgba(5, 11, 24, 0.52);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 12px;
    padding: 0.72rem 0.9rem;
}

.ns-stat-chip-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
}

.ns-stat-chip-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.08rem;
    font-weight: 600;
    color: #00D4FF;
    margin-top: 0.22rem;
}

.ns-model-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    border: 1px solid rgba(0, 212, 255, 0.35);
    background: rgba(0, 212, 255, 0.10);
    color: #7DD3FC;
    margin-bottom: 0.5rem;
}

.ns-param-box {
    background: rgba(5, 11, 24, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #BAE6FD;
    margin-top: 0.75rem;
}

@media (max-width: 900px) {
    .ns-stat-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""


def _build_macro_metrics_figure(
    svm_res: Dict[str, Any], rf_res: Dict[str, Any]
) -> go.Figure:
    """Grafik batang perbandingan Accuracy, Macro Precision, Macro Recall, Macro F1."""
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"]
    svm_vals = [
        round(svm_res["test_accuracy"] * 100.0, 2),
        round(svm_res["test_precision_macro"] * 100.0, 2),
        round(svm_res["test_recall_macro"] * 100.0, 2),
        round(svm_res["test_f1_macro"] * 100.0, 2),
    ]
    rf_vals = [
        round(rf_res["test_accuracy"] * 100.0, 2),
        round(rf_res["test_precision_macro"] * 100.0, 2),
        round(rf_res["test_recall_macro"] * 100.0, 2),
        round(rf_res["test_f1_macro"] * 100.0, 2),
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="HOG + SVM",
            x=metrics,
            y=svm_vals,
            marker_color="#00D4FF",
            text=[f"{v:.2f}%" for v in svm_vals],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11, family="JetBrains Mono, monospace"),
            hovertemplate="<b>HOG + SVM</b><br>%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="HOG + Random Forest",
            x=metrics,
            y=rf_vals,
            marker_color="#3B82F6",
            text=[f"{v:.2f}%" for v in rf_vals],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11, family="JetBrains Mono, monospace"),
            hovertemplate="<b>HOG + Random Forest</b><br>%{x}: %{y:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 29, 60, 0.35)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        margin=dict(l=18, r=18, t=32, b=18),
        height=355,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(showgrid=False, tickfont=dict(color="#F8FAFC", size=11.5)),
        yaxis=dict(
            title="Skor (%)",
            range=[0, 112],
            gridcolor="rgba(148, 163, 184, 0.14)",
            zeroline=False,
        ),
    )
    return fig


def _build_per_class_f1_figure(
    svm_res: Dict[str, Any], rf_res: Dict[str, Any], classes: List[str]
) -> go.Figure:
    """Grafik perbandingan F1-Score per kelas antara SVM dan Random Forest."""
    svm_f1 = [
        round(svm_res["per_class_metrics"][c]["f1_score"] * 100.0, 2)
        for c in classes
    ]
    rf_f1 = [
        round(rf_res["per_class_metrics"][c]["f1_score"] * 100.0, 2)
        for c in classes
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="HOG + SVM",
            x=classes,
            y=svm_f1,
            marker_color="#00D4FF",
            text=[f"{v:.1f}%" for v in svm_f1],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11, family="JetBrains Mono, monospace"),
            hovertemplate="<b>HOG + SVM</b><br>Kelas %{x}: F1 %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="HOG + Random Forest",
            x=classes,
            y=rf_f1,
            marker_color="#818CF8",
            text=[f"{v:.1f}%" for v in rf_f1],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11, family="JetBrains Mono, monospace"),
            hovertemplate="<b>HOG + Random Forest</b><br>Kelas %{x}: F1 %{y:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 29, 60, 0.35)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        margin=dict(l=18, r=18, t=32, b=18),
        height=355,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(showgrid=False, tickfont=dict(color="#F8FAFC", size=11.5)),
        yaxis=dict(
            title="F1-Score per Kelas (%)",
            range=[0, 112],
            gridcolor="rgba(148, 163, 184, 0.14)",
            zeroline=False,
        ),
    )
    return fig


def _build_confusion_matrix_figure(
    cm_matrix: List[List[int]], classes: List[str], title_suffix: str
) -> go.Figure:
    """Membuat heatmap Confusion Matrix interaktif bertema Dark Navy."""
    cm = np.asarray(cm_matrix, dtype=int)
    row_totals = cm.sum(axis=1, keepdims=True)
    row_pct = np.divide(
        cm * 100.0,
        row_totals,
        out=np.zeros_like(cm, dtype=float),
        where=row_totals != 0,
    )

    # Susun teks sel: angka absolut + persentase baris
    cell_text = [
        [f"{cm[i, j]}<br>({row_pct[i, j]:.1f}%)" for j in range(len(classes))]
        for i in range(len(classes))
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=classes,
            y=classes,
            text=cell_text,
            texttemplate="%{text}",
            textfont=dict(size=11.5, family="JetBrains Mono, monospace"),
            colorscale=[
                [0.0, "#0A142B"],
                [0.25, "#112A54"],
                [0.6, "#1D4ED8"],
                [1.0, "#00D4FF"],
            ],
            showscale=True,
            colorbar=dict(
                title=dict(text="Count", font=dict(color="#CBD5E1", size=11)),
                tickfont=dict(color="#94A3B8", size=10),
                thickness=12,
            ),
            hovertemplate=(
                "<b>Aktual: %{y}</b><br>"
                "Prediksi: %{x}<br>"
                "Jumlah: %{z} citra<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text=title_suffix,
            font=dict(family="Space Grotesk, sans-serif", size=14, color="#F8FAFC"),
            x=0.02,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 29, 60, 0.35)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        margin=dict(l=16, r=16, t=42, b=16),
        height=370,
        xaxis=dict(
            title="Prediksi Model",
            side="bottom",
            tickfont=dict(color="#F8FAFC", size=11),
        ),
        yaxis=dict(
            title="Label Aktual",
            autorange="reversed",
            tickfont=dict(color="#F8FAFC", size=11),
        ),
    )
    return fig


def _build_speed_figure(
    values: List[float],
    labels: List[str],
    unit: str,
    title: str,
    colors: List[str],
) -> go.Figure:
    """Grafik batang perbandingan waktu komputasi (training / prediksi)."""
    max_val = max(values) if values else 1.0
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            width=0.45,
            text=[f"{v:.2f} {unit}" for v in values],
            textposition="outside",
            textfont=dict(color="#F8FAFC", size=12, family="JetBrains Mono, monospace"),
            hovertemplate=f"<b>%{{x}}</b><br>%{{y:.2f}} {unit}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Space Grotesk, sans-serif", size=13.5, color="#F8FAFC"),
            x=0.02,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 29, 60, 0.35)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        margin=dict(l=16, r=16, t=44, b=16),
        height=290,
        xaxis=dict(showgrid=False, tickfont=dict(color="#F8FAFC", size=11.5)),
        yaxis=dict(
            title=unit,
            range=[0, max_val * 1.28 if max_val > 0 else 1.0],
            gridcolor="rgba(148, 163, 184, 0.14)",
            zeroline=False,
        ),
    )
    return fig


def _format_params(params: Dict[str, Any]) -> str:
    """Memformat dictionary hyperparameter menjadi string yang bersih."""
    if not params:
        return "-"
    return " | ".join(f"{k}={v}" for k, v in params.items())


def render_comparison_page(artifacts: Dict[str, Any]) -> None:
    """Merender halaman Model Comparison berbasis hasil eksperimen aktual."""
    st.markdown(COMPARISON_CSS, unsafe_allow_html=True)

    ev = artifacts.get("evaluation")
    svm_train_info = artifacts.get("svm_training") or {}
    rf_train_info = artifacts.get("rf_training") or {}

    st.markdown(
        '<div class="ns-section-title" style="margin-top:0.2rem;">Model Benchmark & Performance Comparison</div>'
        '<div class="ns-section-sub">'
        'Evaluasi adil (apple-to-apple) antara HOG + SVM dan HOG + Random Forest pada vektor fitur HOG (1.764 dimensi) '
        'dan Test Set yang 100% identik serta bebas data leakage.'
        '</div>',
        unsafe_allow_html=True,
    )

    if not ev:
        st.error(
            "File results/evaluation_summary.json belum ditemukan. "
            "Jalankan 'python -m src.evaluation' terlebih dahulu."
        )
        return

    svm_res = ev["models"]["svm"]
    rf_res = ev["models"]["random_forest"]
    classes = ev.get("classes", ["Glioma", "Meningioma", "No Tumor", "Pituitary"])
    test_size = ev.get("test_set_size", 0)

    best_key = ev["best_model_key"]
    best_res = ev["models"][best_key]
    other_key = "random_forest" if best_key == "svm" else "svm"
    other_res = ev["models"][other_key]
    notes = ev.get("comparison_notes", {})
    f1_margin = notes.get("f1_macro_margin_percent", 0.0)
    acc_margin = notes.get("accuracy_margin_percent", 0.0)

    # Tentukan model mana yang lebih cepat saat prediksi & training (dinamis dari hasil aktual)
    faster_pred = (
        svm_res
        if svm_res["avg_prediction_time_ms"] <= rf_res["avg_prediction_time_ms"]
        else rf_res
    )
    faster_train = (
        svm_res
        if svm_res["training_time_seconds"] <= rf_res["training_time_seconds"]
        else rf_res
    )

    # ==========================================================================
    # 1. BANNER MODEL TERBAIK BERDASARKAN HASIL EKSPERIMEN AKTUAL
    # ==========================================================================
    st.markdown(
        '<div class="ns-winner-banner">'
        f'<div class="ns-pill">Best Performing Model // Evaluated on {test_size:,} Test Scans</div>'
        f'<div class="ns-winner-title">{best_res["model_name"]} Mengungguli {other_res["model_name"]}</div>'
        '<p class="ns-winner-text">'
        f'Berdasarkan evaluasi objektif pada <strong>{test_size:,} citra MRI Test Set</strong> menggunakan '
        f'metrik utama <strong>Macro F1-Score</strong>, model <strong>{best_res["model_name"]}</strong> '
        f'mencapai kinerja tertinggi dengan Macro F1 sebesar <strong>{best_res["test_f1_macro"]*100:.2f}%</strong> '
        f'dan Accuracy sebesar <strong>{best_res["test_accuracy"]*100:.2f}%</strong> &mdash; unggul '
        f'<strong>+{f1_margin:.2f}%</strong> pada Macro F1 dan <strong>+{acc_margin:.2f}%</strong> pada Accuracy '
        f'dibanding {other_res["model_name"]}. Dari sisi efisiensi komputasi, '
        f'<strong>{faster_train["model_name"]}</strong> lebih cepat saat training '
        f'({faster_train["training_time_seconds"]:.2f} detik), sedangkan '
        f'<strong>{faster_pred["model_name"]}</strong> mencatat rata-rata waktu prediksi tercepat '
        f'({faster_pred["avg_prediction_time_ms"]:.2f} ms/citra).'
        '</p>'
        '<div class="ns-stat-strip">'
        '<div class="ns-stat-chip">'
        '<div class="ns-stat-chip-label">Best Accuracy</div>'
        f'<div class="ns-stat-chip-val">{best_res["test_accuracy"]*100:.2f}%</div>'
        '</div>'
        '<div class="ns-stat-chip">'
        '<div class="ns-stat-chip-label">Best Macro F1</div>'
        f'<div class="ns-stat-chip-val">{best_res["test_f1_macro"]*100:.2f}%</div>'
        '</div>'
        '<div class="ns-stat-chip">'
        '<div class="ns-stat-chip-label">Macro F1 Margin</div>'
        f'<div class="ns-stat-chip-val">+{f1_margin:.2f}%</div>'
        '</div>'
        '<div class="ns-stat-chip">'
        '<div class="ns-stat-chip-label">Fastest Inference</div>'
        f'<div class="ns-stat-chip-val">{faster_pred["avg_prediction_time_ms"]:.2f} ms</div>'
        '</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ==========================================================================
    # 2. KARTU RINGKASAN HEAD-TO-HEAD & TABEL METRIK LENGKAP
    # ==========================================================================
    m_left, m_right = st.columns(2, gap="medium")
    for col, res in ((m_left, svm_res), (m_right, rf_res)):
        is_best = res["model_key"] == best_key
        badge_txt = "TOP BENCHMARK" if is_best else "COMPARATOR MODEL"
        with col:
            st.markdown(
                '<div class="ns-glass-card">'
                f'<div class="ns-model-badge">{badge_txt}</div>'
                f'<h3 style="margin:0 0 0.75rem 0;font-size:1.28rem;color:#F8FAFC;">{res["model_name"]}</h3>'
                f'<div class="ns-status-row"><span>Test Accuracy</span><span class="ns-mono" style="color:#00D4FF;font-weight:600;">{res["test_accuracy"]*100:.2f}%</span></div>'
                f'<div class="ns-status-row"><span>Macro Precision</span><span class="ns-mono">{res["test_precision_macro"]*100:.2f}%</span></div>'
                f'<div class="ns-status-row"><span>Macro Recall</span><span class="ns-mono">{res["test_recall_macro"]*100:.2f}%</span></div>'
                f'<div class="ns-status-row"><span>Macro F1-Score</span><span class="ns-mono" style="color:#38BDF8;font-weight:600;">{res["test_f1_macro"]*100:.2f}%</span></div>'
                f'<div class="ns-status-row"><span>Waktu Training Final</span><span class="ns-mono">{res["training_time_seconds"]:.2f} detik</span></div>'
                f'<div class="ns-status-row"><span>Waktu Prediksi ({test_size} citra)</span><span class="ns-mono">{res["prediction_time_test_seconds"]:.3f} detik ({res["avg_prediction_time_ms"]:.2f} ms/img)</span></div>'
                f'<div class="ns-status-row"><span>Ukuran File Model</span><span class="ns-mono">{res["model_size_mb"]:.2f} MB</span></div>'
                f'<div class="ns-param-box"><strong>Best Hyperparameters:</strong><br/>{_format_params(res.get("best_hyperparameters", {}))}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    # ==========================================================================
    # 3. GRAFIK PERFORMA UTAMA & F1 PER KELAS
    # ==========================================================================
    st.markdown(
        '<div class="ns-section-title">Classification Metrics Visualization</div>'
        '<div class="ns-section-sub">Perbandingan metrik evaluasi menyeluruh (Macro Average) serta kestabilan F1-Score di setiap kelas tumor.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.35rem;">'
            'Overall & Macro-Averaged Metrics (%)</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _build_macro_metrics_figure(svm_res, rf_res),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.35rem;">'
            'Per-Class F1-Score Breakdown (%)</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _build_per_class_f1_figure(svm_res, rf_res, classes),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # ==========================================================================
    # 4. CONFUSION MATRIX KEDUA MODEL
    # ==========================================================================
    st.markdown(
        '<div class="ns-section-title">Confusion Matrix Analysis (Test Set)</div>'
        '<div class="ns-section-sub">'
        'Diagonal utama menunjukkan prediksi benar (True Positive per kelas). Persentase dalam kurung menunjukkan proporsi Recall pada tiap baris kelas aktual.'
        '</div>',
        unsafe_allow_html=True,
    )

    cm_col1, cm_col2 = st.columns(2, gap="medium")
    with cm_col1:
        st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
        st.plotly_chart(
            _build_confusion_matrix_figure(
                svm_res["confusion_matrix"], classes, "Confusion Matrix — HOG + SVM"
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with cm_col2:
        st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
        st.plotly_chart(
            _build_confusion_matrix_figure(
                rf_res["confusion_matrix"],
                classes,
                "Confusion Matrix — HOG + Random Forest",
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # ==========================================================================
    # 5. EFISIENSI KOMPUTASI (WAKTU TRAINING & PREDIKSI)
    # ==========================================================================
    st.markdown(
        '<div class="ns-section-title">Computational Efficiency Comparison</div>'
        '<div class="ns-section-sub">Perbandingan aktual durasi pelatihan model final dan kecepatan inferensi rata-rata per citra MRI.</div>',
        unsafe_allow_html=True,
    )

    sp1, sp2 = st.columns(2, gap="medium")
    model_names = [svm_res["model_name"], rf_res["model_name"]]
    with sp1:
        st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
        st.plotly_chart(
            _build_speed_figure(
                values=[
                    svm_res["training_time_seconds"],
                    rf_res["training_time_seconds"],
                ],
                labels=model_names,
                unit="dtk",
                title="Waktu Training Model Final (Lebih Kecil Lebih Cepat)",
                colors=["#00D4FF", "#3B82F6"],
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with sp2:
        st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
        st.plotly_chart(
            _build_speed_figure(
                values=[
                    svm_res["avg_prediction_time_ms"],
                    rf_res["avg_prediction_time_ms"],
                ],
                labels=model_names,
                unit="ms",
                title="Rata-rata Waktu Prediksi per Citra (Lebih Kecil Lebih Cepat)",
                colors=["#00D4FF", "#818CF8"],
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # ==========================================================================
    # 6. DETAIL TABEL CLASSIFICATION REPORT & HASIL CROSS-VALIDATION TUNING
    # ==========================================================================
    st.markdown(
        '<div class="ns-section-title">Detailed Reports & Cross-Validation Logs</div>'
        '<div class="ns-section-sub">Rincian metrik tiap kelas serta log pencarian hyperparameter GridSearchCV (3-Fold Stratified CV).</div>',
        unsafe_allow_html=True,
    )

    tab_cls, tab_cv = st.tabs(
        ["Per-Class Classification Report", "GridSearchCV Tuning Results"]
    )

    with tab_cls:
        r1, r2 = st.columns(2, gap="medium")
        for col, res in ((r1, svm_res), (r2, rf_res)):
            rows = []
            for cls_name in classes:
                c_m = res["per_class_metrics"][cls_name]
                rows.append(
                    {
                        "Kelas": cls_name,
                        "Precision": f"{c_m['precision']*100:.2f}%",
                        "Recall": f"{c_m['recall']*100:.2f}%",
                        "F1-Score": f"{c_m['f1_score']*100:.2f}%",
                        "Support": c_m["support"],
                    }
                )
            with col:
                st.markdown(
                    f'<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.45rem;">'
                    f'{res["model_name"]} — Test Set Report</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                )

    with tab_cv:
        cv1, cv2 = st.columns(2, gap="medium")
        for col, title, t_info in (
            (cv1, "HOG + SVM (3-Fold CV)", svm_train_info),
            (cv2, "HOG + Random Forest (3-Fold CV)", rf_train_info),
        ):
            cv_rows = []
            for idx, entry in enumerate(t_info.get("cv_results", []), start=1):
                cv_rows.append(
                    {
                        "Rank": f"#{idx}",
                        "Hyperparameters": _format_params(entry.get("params", {})),
                        "CV Macro F1": f"{entry['cv_f1_macro_mean']*100:.2f}%",
                        "Std (+/-)": f"{entry['cv_f1_macro_std']*100:.2f}%",
                        "Avg Fit (dtk)": entry["mean_fold_fit_seconds"],
                    }
                )
            with col:
                st.markdown(
                    f'<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.45rem;">{title}</div>',
                    unsafe_allow_html=True,
                )
                if cv_rows:
                    st.dataframe(
                        pd.DataFrame(cv_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Log Cross-Validation tidak tersedia.")

    # Disclaimer Medis
    st.markdown(
        f'<div class="ns-disclaimer"><strong>CATATAN NON-DIAGNOSTIK:</strong> {MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )