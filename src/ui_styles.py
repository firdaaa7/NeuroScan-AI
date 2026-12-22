"""
Sistem Desain UI/UX Futuristic Glassmorphism - NeuroScan AI
Menyediakan:
1. Custom CSS (Dark Navy ambient gradient, frosted glass panels, backdrop blur,
   subtle glowing borders, smooth hover transitions, dan tipografi modern).
2. Komponen SVG bersih (logo NeuroScan AI & ilustrasi pemindaian MRI futuristik)
   untuk menggantikan penggunaan emoji dekoratif.
"""

from __future__ import annotations

import streamlit as st

GLASSMORPHISM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg-deep: #050B18;
    --bg-navy: #0A142B;
    --glass-bg: rgba(13, 25, 52, 0.56);
    --glass-bg-strong: rgba(15, 29, 60, 0.78);
    --glass-border: rgba(255, 255, 255, 0.11);
    --glass-border-hover: rgba(0, 212, 255, 0.45);
    --cyan: #00D4FF;
    --electric-blue: #3B82F6;
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
}

/* Latar belakang utama dengan ambient lighting lembut */
.stApp {
    background:
        radial-gradient(circle at 12% 14%, rgba(0, 212, 255, 0.11) 0%, transparent 38%),
        radial-gradient(circle at 88% 18%, rgba(59, 130, 246, 0.13) 0%, transparent 42%),
        radial-gradient(circle at 52% 92%, rgba(14, 165, 233, 0.08) 0%, transparent 45%),
        linear-gradient(160deg, #040814 0%, #071126 52%, #050B18 100%);
    background-attachment: fixed;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

/* Header Streamlit dibuat transparan agar tombol sidebar tetap berfungsi di mobile */
[data-testid="stHeader"] {
    background: rgba(5, 11, 24, 0.25);
    backdrop-filter: blur(8px);
}

/* Sembunyikan footer default Streamlit */
footer {
    visibility: hidden;
}

/* Container utama lebih lega */
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Tipografi heading */
h1, h2, h3, .ns-heading {
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    letter-spacing: -0.02em;
}

.ns-mono {
    font-family: 'JetBrains Mono', monospace;
}

/* ==========================================================================
   SIDEBAR GLASSMORPHISM
   ========================================================================== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(7, 15, 34, 0.90) 0%, rgba(5, 11, 24, 0.94) 100%);
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    border-right: 1px solid rgba(255, 255, 255, 0.09);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.25rem;
}

/* Brand header di sidebar */
.ns-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 0.85rem 0.9rem;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(0, 212, 255, 0.18);
    margin-bottom: 1.2rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}

.ns-brand-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.18rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.15;
    margin: 0;
}

.ns-brand-sub {
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #00D4FF;
    margin-top: 2px;
}

.ns-nav-label {
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748B;
    margin: 0.6rem 0 0.55rem 0.25rem;
}

/* Styling tombol navigasi sidebar */
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left;
    justify-content: flex-start;
    padding: 0.68rem 0.95rem;
    border-radius: 12px;
    font-size: 0.9rem;
    font-weight: 500;
    transition: all 0.22s ease;
    border: 1px solid rgba(255, 255, 255, 0.07);
    background: rgba(255, 255, 255, 0.025);
    color: #CBD5E1;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(0, 212, 255, 0.10);
    border-color: rgba(0, 212, 255, 0.42);
    color: #FFFFFF;
    transform: translateX(3px);
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, rgba(0, 212, 255, 0.20) 0%, rgba(59, 130, 246, 0.22) 100%);
    border: 1px solid rgba(0, 212, 255, 0.55);
    color: #FFFFFF;
    font-weight: 600;
    box-shadow: 0 0 18px rgba(0, 212, 255, 0.16);
}

/* Kartu status di sidebar */
.ns-sidebar-card {
    background: rgba(15, 29, 60, 0.52);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-top: 0.9rem;
}

.ns-status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.8rem;
    color: #CBD5E1;
    padding: 0.32rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}

.ns-status-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.ns-dot-ok {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.85);
    margin-right: 6px;
}

.ns-dot-warn {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #F59E0B;
    box-shadow: 0 0 8px rgba(245, 158, 11, 0.85);
    margin-right: 6px;
}

/* ==========================================================================
   GLASS PANELS, HERO, DAN KARTU METRIK
   ========================================================================== */
.ns-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.75rem 1.2rem;
    border-radius: 14px;
    background: rgba(13, 25, 52, 0.52);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.09);
    margin-bottom: 1.5rem;
}

.ns-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 0.34rem 0.82rem;
    border-radius: 999px;
    background: rgba(0, 212, 255, 0.10);
    border: 1px solid rgba(0, 212, 255, 0.32);
    color: #7DD3FC;
    font-size: 0.76rem;
    font-weight: 500;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.ns-glass-card {
    background: var(--glass-bg);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--glass-border);
    border-radius: 18px;
    padding: 1.4rem 1.5rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    height: 100%;
}

.ns-glass-card:hover {
    transform: translateY(-3px);
    border-color: var(--glass-border-hover);
    box-shadow: 0 16px 36px rgba(0, 212, 255, 0.11);
}

.ns-hero-box {
    background: linear-gradient(135deg, rgba(13, 27, 58, 0.76) 0%, rgba(8, 17, 38, 0.68) 100%);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(0, 212, 255, 0.22);
    border-radius: 22px;
    padding: 2.2rem 2.3rem;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    margin-bottom: 1.6rem;
}

.ns-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.65rem;
    font-weight: 700;
    line-height: 1.12;
    margin: 0.85rem 0 0.9rem 0;
    background: linear-gradient(95deg, #FFFFFF 0%, #BAE6FD 52%, #00D4FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.ns-hero-desc {
    color: #CBD5E1;
    font-size: 1rem;
    line-height: 1.68;
    margin-bottom: 1.4rem;
    max-width: 600px;
}

/* KPI Metric Card */
.ns-kpi-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #94A3B8;
    font-weight: 600;
}

.ns-kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0.35rem 0 0.2rem 0;
}

.ns-kpi-sub {
    font-size: 0.8rem;
    color: #38BDF8;
}

.ns-section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.32rem;
    font-weight: 600;
    color: #F8FAFC;
    margin: 1.8rem 0 0.3rem 0;
}

.ns-section-sub {
    font-size: 0.9rem;
    color: #94A3B8;
    margin-bottom: 1rem;
}

/* Tombol CTA utama di area konten */
.main .stButton > button[kind="primary"] {
    background: linear-gradient(95deg, #00B8E6 0%, #2563EB 100%);
    border: 1px solid rgba(125, 211, 252, 0.55);
    color: #FFFFFF;
    font-weight: 600;
    padding: 0.65rem 1.45rem;
    border-radius: 12px;
    box-shadow: 0 8px 24px rgba(0, 184, 230, 0.25);
    transition: all 0.22s ease;
}

.main .stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(0, 212, 255, 0.38);
    border-color: #7DD3FC;
}

/* Banner Disclaimer Medis */
.ns-disclaimer {
    margin-top: 1.8rem;
    padding: 1rem 1.25rem;
    border-radius: 14px;
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.30);
    color: #FDE68A;
    font-size: 0.84rem;
    line-height: 1.58;
}

/* Animasi lembut untuk pemindai SVG */
@keyframes nsPulse {
    0%, 100% { opacity: 0.55; }
    50% { opacity: 1; }
}

.ns-pulse {
    animation: nsPulse 3.2s ease-in-out infinite;
}

/* Responsif untuk layar kecil */
@media (max-width: 768px) {
    .ns-hero-title {
        font-size: 2rem;
    }
    .ns-hero-box {
        padding: 1.4rem;
    }
    .ns-topbar {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.5rem;
    }
}
</style>
"""


def inject_glassmorphism_css() -> None:
    """Menyuntikkan seluruh aturan CSS Glassmorphism ke halaman Streamlit."""
    st.markdown(GLASSMORPHISM_CSS, unsafe_allow_html=True)


def get_brand_logo_svg(size: int = 34) -> str:
    """Logo vektor minimalis NeuroScan AI."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 40 40" fill="none" '
        'xmlns="http://www.w3.org/2000/svg">'
        '<rect width="40" height="40" rx="11" fill="url(#nsLogoGrad)" fill-opacity="0.18" '
        'stroke="#00D4FF" stroke-opacity="0.55" stroke-width="1.3"/>'
        '<path d="M20 9C14.8 9 11 12.6 11 17.4C11 19.8 12 21.8 13.6 23.2V27.5C13.6 29.4 15.1 31 17 31H23'
        'C24.9 31 26.4 29.4 26.4 27.5V23.2C28 21.8 29 19.8 29 17.4C29 12.6 25.2 9 20 9Z" '
        'stroke="#00D4FF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M20 9V31M14.5 16.5H19.8M20.2 21.5H25.5" '
        'stroke="#60A5FA" stroke-width="1.5" stroke-linecap="round"/>'
        '<circle cx="14.5" cy="16.5" r="1.7" fill="#00D4FF"/>'
        '<circle cx="25.5" cy="21.5" r="1.7" fill="#00D4FF"/>'
        '<defs><linearGradient id="nsLogoGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">'
        '<stop stop-color="#00D4FF"/><stop offset="1" stop-color="#2563EB"/>'
        '</linearGradient></defs></svg>'
    )


def get_hero_mri_svg() -> str:
    """Ilustrasi futuristik pemindaian MRI otak + grid gradien HOG berbasis SVG."""
    return (
        '<div style="display:flex;justify-content:center;align-items:center;padding:0.4rem;">'
        '<svg width="290" height="260" viewBox="0 0 320 290" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<radialGradient id="mriGlow" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#00D4FF" stop-opacity="0.28"/>'
        '<stop offset="65%" stop-color="#2563EB" stop-opacity="0.09"/>'
        '<stop offset="100%" stop-color="#050B18" stop-opacity="0"/>'
        '</radialGradient>'
        '<linearGradient id="scanLine" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0%" stop-color="#00D4FF" stop-opacity="0"/>'
        '<stop offset="50%" stop-color="#00D4FF" stop-opacity="0.95"/>'
        '<stop offset="100%" stop-color="#00D4FF" stop-opacity="0"/>'
        '</linearGradient>'
        '</defs>'
        '<circle cx="160" cy="145" r="126" fill="url(#mriGlow)"/>'
        '<circle cx="160" cy="145" r="112" stroke="#00D4FF" stroke-opacity="0.22" stroke-width="1.2" stroke-dasharray="6 6"/>'
        '<circle cx="160" cy="145" r="94" stroke="#3B82F6" stroke-opacity="0.30" stroke-width="1.2"/>'
        '<path d="M58 55H84M58 55V81M262 55H236M262 55V81M58 235H84M58 235V209M262 235H236M262 235V209" '
        'stroke="#00D4FF" stroke-opacity="0.65" stroke-width="2" stroke-linecap="round"/>'
        '<path d="M160 72C123 72 98 99 98 136C98 164 111 186 127 199C135 206 144 214 156 215V72H160Z" '
        'fill="rgba(0,212,255,0.08)" stroke="#38BDF8" stroke-width="2"/>'
        '<path d="M160 72C197 72 222 99 222 136C222 164 209 186 193 199C185 206 176 214 164 215V72H160Z" '
        'fill="rgba(59,130,246,0.10)" stroke="#60A5FA" stroke-width="2"/>'
        '<path d="M118 118C129 109 144 114 148 128C152 141 140 155 125 154M114 158C124 171 142 174 150 185" '
        'stroke="#00D4FF" stroke-opacity="0.72" stroke-width="1.7" stroke-linecap="round"/>'
        '<path d="M202 118C191 109 176 114 172 128C168 141 180 155 195 154M206 158C196 171 178 174 170 185" '
        'stroke="#93C5FD" stroke-opacity="0.72" stroke-width="1.7" stroke-linecap="round"/>'
        '<g class="ns-pulse">'
        '<rect x="76" y="142" width="168" height="2.4" fill="url(#scanLine)"/>'
        '<circle cx="190" cy="126" r="14" stroke="#00D4FF" stroke-width="1.6" stroke-dasharray="4 3"/>'
        '<circle cx="190" cy="126" r="4.5" fill="#00D4FF"/>'
        '</g>'
        '<text x="160" y="264" text-anchor="middle" fill="#7DD3FC" font-family="JetBrains Mono, monospace" font-size="11" letter-spacing="2">'
        'HOG GRADIENT MATRIX // 128x128'
        '</text>'
        '</svg></div>'
    )