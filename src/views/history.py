"""
Halaman 4: Prediction History - NeuroScan AI
Menampilkan catatan riwayat prediksi citra MRI aktual secara terstruktur,
dilengkapi ringkasan statistik, filter model/kelas, visualisasi distribusi,
ekspor ke CSV, dan opsi pembersihan riwayat.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.prediction import (
    MEDICAL_DISCLAIMER,
    clear_prediction_history,
    load_prediction_history,
)
from src.preprocessing import CLASS_NAMES

HISTORY_CSS = """
<style>
.ns-history-empty {
    background: linear-gradient(135deg, rgba(13, 27, 58, 0.70) 0%, rgba(8, 17, 38, 0.65) 100%);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(0, 212, 255, 0.22);
    border-radius: 20px;
    padding: 2.3rem 2rem;
    text-align: center;
    max-width: 680px;
    margin: 1.2rem auto;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.32);
}

.ns-filter-panel {
    background: rgba(13, 25, 52, 0.56);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 16px;
    padding: 1.1rem 1.25rem 0.65rem 1.25rem;
    margin: 1.1rem 0 1.2rem 0;
}
</style>
"""

CLASS_COLORS: Dict[str, str] = {
    "Glioma": "#F43F5E",
    "Meningioma": "#F59E0B",
    "Pituitary": "#A855F7",
    "No Tumor": "#10B981",
}


def _get_history_records() -> List[Dict[str, Any]]:
    """
    Mengambil riwayat prediksi dari session_state (dan memuat dari file JSON lokal
    pada kunjungan pertama agar riwayat tidak hilang saat refresh).
    """
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = load_prediction_history()
    return st.session_state["prediction_history"]


def _build_history_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Membuat grafik donut distribusi kelas hasil prediksi pada riwayat."""
    counts = df["predicted_class"].value_counts()
    labels = counts.index.tolist()
    values = counts.values.tolist()
    colors = [CLASS_COLORS.get(lbl, "#00D4FF") for lbl in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(
                    colors=colors,
                    line=dict(color="#050B18", width=2),
                ),
                textinfo="label+percent",
                textfont=dict(color="#F8FAFC", size=11.5),
                hovertemplate="<b>%{label}</b><br>Jumlah: %{value} prediksi (%{percent})<extra></extra>",
            )
        ]
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        margin=dict(l=12, r=12, t=20, b=16),
        height=275,
        showlegend=False,
        annotations=[
            dict(
                text=f"<b>{len(df)}</b><br><span style='font-size:11px;color:#94A3B8'>Scans</span>",
                x=0.5,
                y=0.5,
                font=dict(size=20, color="#F8FAFC", family="Space Grotesk, sans-serif"),
                showarrow=False,
            )
        ],
    )
    return fig


def _build_model_usage_chart(df: pd.DataFrame) -> go.Figure:
    """Membuat grafik batang horizontal jumlah penggunaan tiap model pada riwayat."""
    model_counts = df["model"].value_counts()
    models = model_counts.index.tolist()[::-1]
    counts = model_counts.values.tolist()[::-1]
    colors = ["#00D4FF" if "SVM" in m else "#3B82F6" for m in models]

    fig = go.Figure(
        go.Bar(
            x=counts,
            y=models,
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(color="rgba(255,255,255,0.16)", width=1),
            ),
            text=counts,
            textposition="outside",
            textfont=dict(color="#F8FAFC", size=12, family="JetBrains Mono, monospace"),
            hovertemplate="<b>%{y}</b><br>Total Penggunaan: %{x} kali<extra></extra>",
        )
    )

    max_val = max(counts) if counts else 1
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 29, 60, 0.35)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        margin=dict(l=12, r=42, t=20, b=16),
        height=275,
        xaxis=dict(
            title="Jumlah Prediksi",
            range=[0, max_val * 1.28],
            dtick=1 if max_val <= 10 else None,
            gridcolor="rgba(148, 163, 184, 0.14)",
            zeroline=False,
        ),
        yaxis=dict(showgrid=False, tickfont=dict(color="#F8FAFC", size=11.5)),
    )
    return fig


def render_history_page() -> None:
    """Merender halaman Prediction History NeuroScan AI."""
    st.markdown(HISTORY_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="ns-section-title" style="margin-top:0.2rem;">Prediction History & Inference Logs</div>'
        '<div class="ns-section-sub">'
        'Catatan otomatis seluruh analisis citra MRI yang dijalankan melalui halaman Brain Classification, '
        'lengkap dengan timestamp, nama file, algoritma model, hasil klasifikasi, dan skor confidence.'
        '</div>',
        unsafe_allow_html=True,
    )

    records = _get_history_records()

    # ==========================================================================
    # EMPTY STATE JIKA BELUM ADA RIWAYAT PREDIKSI
    # ==========================================================================
    if not records:
        st.markdown(
            '<div class="ns-history-empty">'
            '<div class="ns-pill" style="margin-bottom:0.9rem;">No Records Logged Yet</div>'
            '<h3 style="margin:0 0 0.55rem 0;font-size:1.4rem;color:#F8FAFC;">'
            'Belum Ada Riwayat Prediksi MRI</h3>'
            '<p style="color:#94A3B8;font-size:0.92rem;line-height:1.65;margin-bottom:0.4rem;">'
            'Setiap kali Anda mengunggah citra MRI dan menekan tombol <strong>Analyze Image</strong> '
            'pada halaman Brain Classification, detail hasil klasifikasi akan tercatat secara otomatis di sini.'
            '</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        _, btn_center, _ = st.columns([1.2, 1.0, 1.2])
        with btn_center:
            if st.button(
                "Go to Brain Classification",
                key="history_go_classify",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = "Brain Classification"
                st.rerun()

        st.markdown(
            f'<div class="ns-disclaimer"><strong>CATATAN NON-DIAGNOSTIK:</strong> {MEDICAL_DISCLAIMER}</div>',
            unsafe_allow_html=True,
        )
        return

    df_all = pd.DataFrame(records)

    # ==========================================================================
    # 1. KPI RINGKASAN RIWAYAT PREDIKSI
    # ==========================================================================
    total_scans = len(df_all)
    top_class = df_all["predicted_class"].mode().iloc[0]
    top_class_count = int((df_all["predicted_class"] == top_class).sum())
    avg_conf = float(df_all["confidence_percent"].mean())
    avg_latency = float(df_all["inference_time_ms"].mean())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label">Total Logged Scans</div>'
            f'<div class="ns-kpi-value">{total_scans:,}</div>'
            '<div class="ns-kpi-sub">Maks. 200 log terbaru tersimpan</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label">Most Predicted Class</div>'
            f'<div class="ns-kpi-value" style="font-size:1.55rem;">{top_class}</div>'
            f'<div class="ns-kpi-sub">{top_class_count} dari {total_scans} prediksi</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label">Average Confidence</div>'
            f'<div class="ns-kpi-value">{avg_conf:.2f}%</div>'
            '<div class="ns-kpi-sub">Rerata skor keyakinan model</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            '<div class="ns-glass-card">'
            '<div class="ns-kpi-label">Average Inference Time</div>'
            f'<div class="ns-kpi-value">{avg_latency:.1f} ms</div>'
            '<div class="ns-kpi-sub">Termasuk preprocessing & HOG</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # ==========================================================================
    # 2. FILTER & PENCARIAN RIWAYAT
    # ==========================================================================
    st.markdown('<div class="ns-filter-panel">', unsafe_allow_html=True)
    f1, f2, f3 = st.columns([1.0, 1.0, 1.3])
    with f1:
        model_choices = ["Semua Model"] + sorted(df_all["model"].unique().tolist())
        selected_model = st.selectbox("Filter Model", options=model_choices)
    with f2:
        class_choices = ["Semua Kelas"] + [
            c for c in CLASS_NAMES if c in df_all["predicted_class"].values
        ]
        selected_class = st.selectbox("Filter Hasil Klasifikasi", options=class_choices)
    with f3:
        search_query = st.text_input(
            "Cari Nama File MRI",
            placeholder="Ketik sebagian nama file (mis. Te-gl_0010)...",
        )
    st.markdown("</div>", unsafe_allow_html=True)

    df_filtered = df_all.copy()
    if selected_model != "Semua Model":
        df_filtered = df_filtered[df_filtered["model"] == selected_model]
    if selected_class != "Semua Kelas":
        df_filtered = df_filtered[df_filtered["predicted_class"] == selected_class]
    if search_query.strip():
        df_filtered = df_filtered[
            df_filtered["filename"]
            .astype(str)
            .str.contains(search_query.strip(), case=False, na=False)
        ]

    # ==========================================================================
    # 3. TABEL RIWAYAT PREDIKSI + EKSPOR CSV & HAPUS RIWAYAT
    # ==========================================================================
    st.markdown('<div class="ns-glass-card" style="margin-bottom:1.25rem;">', unsafe_allow_html=True)
    hdr_left, hdr_right = st.columns([1.4, 1.0], vertical_alignment="center")
    with hdr_left:
        st.markdown(
            f'<div class="ns-kpi-label" style="color:#00D4FF;">'
            f'Prediction Log Table ({len(df_filtered)} dari {total_scans} data)</div>',
            unsafe_allow_html=True,
        )

    if df_filtered.empty:
        st.info("Tidak ada entri riwayat yang cocok dengan kriteria filter saat ini.")
    else:
        display_df = df_filtered[
            [
                "timestamp",
                "filename",
                "model",
                "predicted_class",
                "confidence_percent",
                "inference_time_ms",
            ]
        ].rename(
            columns={
                "timestamp": "Waktu Prediksi",
                "filename": "Nama File",
                "model": "Model Digunakan",
                "predicted_class": "Hasil Klasifikasi",
                "confidence_percent": "Confidence (%)",
                "inference_time_ms": "Waktu Inferensi (ms)",
            }
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Confidence (%)": st.column_config.ProgressColumn(
                    "Confidence (%)",
                    format="%.2f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "Waktu Inferensi (ms)": st.column_config.NumberColumn(
                    "Waktu Inferensi (ms)",
                    format="%.2f ms",
                ),
            },
        )

        # Tombol aksi: Download CSV dan Clear History
        act1, act2, _ = st.columns([0.36, 0.34, 0.6])
        with act1:
            csv_bytes = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export History (CSV)",
                data=csv_bytes,
                file_name="neuroscan_prediction_history.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with act2:
            if st.button(
                "Clear All History",
                key="btn_clear_history",
                type="secondary",
                use_container_width=True,
            ):
                clear_prediction_history()
                st.session_state["prediction_history"] = []
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # ==========================================================================
    # 4. VISUALISASI RINGKASAN RIWAYAT
    # ==========================================================================
    if not df_filtered.empty:
        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
            st.markdown(
                '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.25rem;">'
                'Predicted Class Distribution</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _build_history_distribution_chart(df_filtered),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with c_right:
            st.markdown('<div class="ns-glass-card">', unsafe_allow_html=True)
            st.markdown(
                '<div class="ns-kpi-label" style="color:#00D4FF;margin-bottom:0.25rem;">'
                'Model Usage Frequency</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _build_model_usage_chart(df_filtered),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

    # Disclaimer Medis
    st.markdown(
        f'<div class="ns-disclaimer"><strong>CATATAN NON-DIAGNOSTIK:</strong> {MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )