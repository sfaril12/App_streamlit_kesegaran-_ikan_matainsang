"""Dashboard Streamlit Klasifikasi Kesegaran Ikan (Citra Mata & Insang)."""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

from pathlib import Path
import streamlit as st

from src.analytics_loader import muat_semua_csv
from src.model_inference import muat_semua_model
from src.ui_analytics import (
    render_halaman_eksperimen,
    render_halaman_evaluasi,
    render_halaman_fitur,
)
from src.ui_testing import render_halaman_pengujian

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"

st.set_page_config(
    page_title="Dashboard Klasifikasi Kesegaran Ikan",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.5rem;
            font-weight: 700;
        }
        /* Sidebar Biru Muda Modern */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #E0F2FE 0%, #BAE6FD 60%, #E0F7FA 100%);
            border-right: 1px solid #7DD3FC;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] .stCaption {
            color: #0C4A6E;
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(2, 132, 199, 0.25);
        }
        [data-testid="stSidebar"] [role="radiogroup"] > label {
            background-color: rgba(255, 255, 255, 0.45);
            border: 1px solid rgba(125, 211, 252, 0.65);
            border-radius: 10px;
            padding: 0.5rem 0.75rem;
            margin-bottom: 0.35rem;
            transition: all 0.2s ease;
        }
        [data-testid="stSidebar"] [role="radiogroup"] > label:hover {
            background-color: rgba(255, 255, 255, 0.8);
            border-color: #38BDF8;
        }
        [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
            background-color: #FFFFFF;
            border-color: #0284C7;
            border-left: 4px solid #0284C7;
            box-shadow: 0 2px 6px rgba(2, 132, 199, 0.14);
            font-weight: 600;
        }
        .sidebar-info-box {
            background-color: rgba(255, 255, 255, 0.78);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            font-size: 0.85rem;
            line-height: 1.5;
            color: #0C4A6E;
            border: 1px solid #7DD3FC;
            box-shadow: 0 2px 6px rgba(14, 116, 144, 0.08);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model SVM, KNN, dan MobileNetV3...")
def load_models_cached():
    return muat_semua_model(MODELS_DIR)


@st.cache_data(show_spinner="Memuat hasil evaluasi & data fitur notebook...")
def load_analytics_cached():
    return muat_semua_csv(ROOT_DIR)


def main() -> None:
    with st.sidebar:
        st.markdown("## Kesegaran Ikan")
        st.caption("Klasifikasi Citra Mata & Insang Ikan")
        halaman = st.radio(
            "Navigasi Dashboard",
            options=[
                "1 Pengujian Data Baru",
                "2 Hasil & Evaluasi Model",
                "3 Eksperimen & Segmentasi",
                "4 Eksplorasi 32 Fitur",
            ],
            index=0,
        )
        st.divider()
        st.markdown(
            """
            <div class="sidebar-info-box">
                <b>Ringkasan Proyek</b><br>
                • Dataset: 1.755 Mata & 1.753 Insang<br>
                • Kelas: Sangat Segar, Segar Biasa, Tidak Segar<br>
                • Validasi: StratifiedGroupKFold 5-Fold<br>
                • Model: MobileNetV3 (Asli & Praproses), SVM, KNN
            </div>
            """,
            unsafe_allow_html=True,
        )

    if halaman == "1 Pengujian Data Baru":
        bundle = load_models_cached()
        render_halaman_pengujian(bundle)
    else:
        data = load_analytics_cached()
        if halaman == "2 Hasil & Evaluasi Model":
            render_halaman_evaluasi(data)
        elif halaman == "3 Eksperimen & Segmentasi":
            render_halaman_eksperimen(data)
        elif halaman == "4 Eksplorasi 32 Fitur":
            render_halaman_fitur(data)


if __name__ == "__main__":
    main()
