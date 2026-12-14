"""Halaman UI untuk pengujian citra baru (Mata & Insang ikan)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.image_pipeline import KOLOM_FITUR_MODEL, NAMA_KELAS
from src.model_inference import (
    AKURASI_CV_MODEL,
    MODEL_KEYS,
    decode_uploaded_image,
    gabungkan_probabilitas_ikan,
    prediksi_organ_lengkap,
)

WARNA_KELAS = {
    "Ikan Sangat Segar": {"bg": "#ECFDF5", "border": "#10B981", "text": "#065F46", "badge": "🟢"},
    "Ikan Segar Biasa": {"bg": "#FFFBEB", "border": "#F59E0B", "text": "#92400E", "badge": "🟡"},
    "Ikan Tidak Segar": {"bg": "#FEF2F2", "border": "#EF4444", "text": "#991B1B", "badge": "🔴"},
}


def _render_verdict_card(kategori: str, kepercayaan: float, subtitle: str) -> None:
    st_clr = WARNA_KELAS[kategori]
    st.markdown(
        f"""
        <div style="
            background-color: {st_clr['bg']};
            border-left: 6px solid {st_clr['border']};
            border-radius: 10px;
            padding: 1.1rem 1.3rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        ">
            <div style="font-size: 0.85rem; font-weight: 600; color: {st_clr['text']}; opacity: 0.85;">
                KEPUTUSAN KESEGARAN IKAN
            </div>
            <div style="font-size: 1.65rem; font-weight: 800; color: {st_clr['text']}; margin: 0.25rem 0;">
                {st_clr['badge']} {kategori}
            </div>
            <div style="font-size: 0.95rem; color: {st_clr['text']};">
                Skor Kepercayaan: <b>{kepercayaan:.2%}</b> &nbsp;|&nbsp; {subtitle}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_organ_prob_card(judul: str, hasil: dict) -> None:
    kat = hasil["kategori"]
    st_clr = WARNA_KELAS[kat]
    st.markdown(
        f"""
        <div style="
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid {st_clr['border']};
            border-radius: 10px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.75rem;
        ">
            <div style="font-size: 0.82rem; color: #64748B; font-weight: 600;">{judul}</div>
            <div style="font-size: 1.25rem; font-weight: 700; color: {st_clr['text']}; margin: 0.2rem 0 0.4rem 0;">
                {st_clr['badge']} {kat} ({hasil['kepercayaan']:.2%})
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for k in NAMA_KELAS:
        p = hasil["probabilitas"][k]
        st.write(f"**{k}**: `{p:.2%}`")
        st.progress(min(max(float(p), 0.0), 1.0))


def _chart_probabilitas_gabungan(
    probs_mata: np.ndarray | None,
    probs_insang: np.ndarray | None,
    probs_gabungan: np.ndarray | None,
) -> go.Figure:
    fig = go.Figure()
    if probs_mata is not None:
        fig.add_trace(
            go.Bar(
                name="Citra Mata",
                x=NAMA_KELAS,
                y=probs_mata * 100.0,
                text=[f"{v:.1f}%" for v in probs_mata * 100.0],
                textposition="outside",
                marker_color="#3B82F6",
            )
        )
    if probs_insang is not None:
        fig.add_trace(
            go.Bar(
                name="Citra Insang",
                x=NAMA_KELAS,
                y=probs_insang * 100.0,
                text=[f"{v:.1f}%" for v in probs_insang * 100.0],
                textposition="outside",
                marker_color="#0F766E",
            )
        )
    if probs_gabungan is not None:
        fig.add_trace(
            go.Bar(
                name="Gabungan (Akhir)",
                x=NAMA_KELAS,
                y=probs_gabungan * 100.0,
                text=[f"{v:.1f}%" for v in probs_gabungan * 100.0],
                textposition="outside",
                marker_color="#F59E0B",
            )
        )

    fig.update_layout(
        barmode="group",
        title="Perbandingan Probabilitas Kesegaran per Kelas (%)",
        yaxis_title="Probabilitas (%)",
        yaxis=dict(range=[0, 115]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=60, b=30, l=40, r=20),
        height=380,
    )
    return fig


def _render_pipeline_organ(organ_label: str, res_organ: dict) -> None:
    art = res_organ["artefak"]
    st.markdown(f"#### Tahapan Pengolahan Citra & Segmentasi  {organ_label}")
    cols = st.columns(5)
    tahap = [
        ("1. Citra Asli", art["img_asli_rgb"]),
        ("2. CLAHE + Median", art["img_prep_rgb"]),
        ("3. Mask Segmentasi", art["mask"]),
        ("4. Overlay ROI", art["overlay"]),
        ("5. Tepi Canny ROI", art["tepi_canny"]),
    ]
    for col, (judul, gbr) in zip(cols, tahap):
        with col:
            st.image(gbr, caption=judul, width='stretch')

    fitur = art["fitur"]
    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.metric("Rasio Area Mask ROI", f"{fitur['rasio_area_mask_pct']:.2f}%")
        st.metric("Fallback Mask Penuh", "Ya" if fitur["fallback_mask"] else "Tidak")
        st.metric("Circularity / Eccentricity", f"{fitur['circularity']:.3f} / {fitur['eccentricity']:.3f}")
    with col_b:
        df_fitur = pd.DataFrame(
            [{"Fitur": k, "Nilai": round(float(fitur[k]), 4)} for k in KOLOM_FITUR_MODEL]
        )
        st.dataframe(df_fitur, width='stretch', height=230, hide_index=True)


def render_halaman_pengujian(bundle: dict) -> None:
    """Merender halaman pengujian data citra baru untuk mata dan insang ikan."""
    st.title(" Pengujian Data Baru Citra Mata & Insang Ikan")
    st.markdown(
        "Unggah citra **mata** dan/atau **insang** ikan untuk menguji probabilitas masing-masing organ "
        "dan menentukan kategori kesegaran akhir (**Ikan Sangat Segar**, **Ikan Segar Biasa**, atau **Ikan Tidak Segar**)."
    )

    with st.container(border=True):
        st.subheader(" Pengaturan Model & Penggabungan Probabilitas")
        c1, c2 = st.columns(2)
        with c1:
            model_key = st.selectbox(
                "Pilih Model Klasifikasi",
                MODEL_KEYS,
                index=0,
                help=(
                    "MobileNetV3 (Citra Asli) memiliki akurasi 5-fold tertinggi rata-rata "
                    "(Mata 62,68%, Insang 96,72%). MobileNetV3 (Praproses) menggunakan citra hasil CLAHE + Median."
                ),
            )
            acc_info = AKURASI_CV_MODEL[model_key]
            st.caption(
                f"Akurasi 5-Fold CV model terpilih  **Mata**: `{acc_info['mata']:.2%}` | **Insang**: `{acc_info['insang']:.2%}`"
            )
        with c2:
            metode_gabung = st.radio(
                "Metode Penggabungan Probabilitas (Mata + Insang)",
                options=["weighted_cv", "equal", "custom"],
                format_func=lambda x: {
                    "weighted_cv": "Pembobotan Akurasi CV (Rekomendasi)",
                    "equal": "Seimbang (50% Mata + 50% Insang)",
                    "custom": "Bobot Kustom",
                }[x],
                horizontal=False,
            )
            bobot_mata_kustom = 0.40
            bobot_insang_kustom = 0.60
            if metode_gabung == "custom":
                bobot_mata_kustom = st.slider("Bobot Mata", 0.0, 1.0, 0.35, 0.05)
                bobot_insang_kustom = 1.0 - bobot_mata_kustom
                st.caption(f"Bobot terpakai: Mata `{bobot_mata_kustom:.0%}` | Insang `{bobot_insang_kustom:.0%}`")

    st.subheader(" Input Citra Pengujian")
    col_mata, col_insang = st.columns(2)
    with col_mata:
        file_mata = st.file_uploader(
            "Unggah Citra Mata Ikan",
            type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
            key="upload_mata",
        )
        img_mata_bgr = None
        if file_mata is not None:
            img_mata_bgr = decode_uploaded_image(file_mata.getvalue())
            if img_mata_bgr is not None:
                st.image(
                    img_mata_bgr[:, :, ::-1],
                    caption=f"Citra Mata: {file_mata.name} ({img_mata_bgr.shape[1]}x{img_mata_bgr.shape[0]} px)",
                    width='stretch',
                )
            else:
                st.error("Gagal membaca file citra mata. Pastikan format gambar valid.")

    with col_insang:
        file_insang = st.file_uploader(
            "Unggah Citra Insang Ikan",
            type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
            key="upload_insang",
        )
        img_insang_bgr = None
        if file_insang is not None:
            img_insang_bgr = decode_uploaded_image(file_insang.getvalue())
            if img_insang_bgr is not None:
                st.image(
                    img_insang_bgr[:, :, ::-1],
                    caption=f"Citra Insang: {file_insang.name} ({img_insang_bgr.shape[1]}x{img_insang_bgr.shape[0]} px)",
                    width='stretch',
                )
            else:
                st.error("Gagal membaca file citra insang. Pastikan format gambar valid.")

    if img_mata_bgr is None and img_insang_bgr is None:
        st.info(
            "Silakan unggah **Citra Mata** dan **Citra Insang** di atas (atau salah satunya) untuk melihat "
            "probabilitas masing-masing organ, segmentasi ROI, dan kategori kesegaran akhir ikan."
        )
        return

    with st.spinner("Menjalankan praproses, segmentasi ROI, ekstraksi 32 fitur, dan inferensi model..."):
        res_mata = prediksi_organ_lengkap(img_mata_bgr, "mata", bundle) if img_mata_bgr is not None else None
        res_insang = prediksi_organ_lengkap(img_insang_bgr, "insang", bundle) if img_insang_bgr is not None else None

    st.divider()
    st.subheader(" Hasil Uji Probabilitas & Kategori Kesegaran")

    probs_mata = res_mata["hasil_model"][model_key]["probs"] if res_mata is not None else None
    probs_insang = res_insang["hasil_model"][model_key]["probs"] if res_insang is not None else None

    if probs_mata is not None and probs_insang is not None:
        gabungan = gabungkan_probabilitas_ikan(
            probs_mata=probs_mata,
            probs_insang=probs_insang,
            metode=metode_gabung,
            model_key=model_key,
            bobot_mata_kustom=bobot_mata_kustom,
            bobot_insang_kustom=bobot_insang_kustom,
        )
        _render_verdict_card(
            kategori=gabungan["kategori"],
            kepercayaan=gabungan["kepercayaan"],
            subtitle=(
                f"Model: <b>{model_key}</b> | Bobot: Mata <b>{gabungan['bobot_mata']:.1%}</b> + "
                f"Insang <b>{gabungan['bobot_insang']:.1%}</b>"
            ),
        )
        if not gabungan["konsisten"]:
            st.warning(
                f"Catatan: Prediksi **Mata** (`{gabungan['kategori_mata']}`) berbeda dengan **Insang** "
                f"(`{gabungan['kategori_insang']}`). Keputusan akhir ditentukan dari probabilitas gabungan berbobot "
                f"di mana citra insang memiliki daya pisah lebih tinggi pada evaluasi 5-fold."
            )

        st.plotly_chart(
            _chart_probabilitas_gabungan(probs_mata, probs_insang, gabungan["probs"]),
            width='stretch',
        )

        c_m, c_i, c_g = st.columns(3)
        with c_m:
            _render_organ_prob_card(" PROBABILITAS MATA", res_mata["hasil_model"][model_key])
        with c_i:
            _render_organ_prob_card(" PROBABILITAS INSANG", res_insang["hasil_model"][model_key])
        with c_g:
            _render_organ_prob_card(" PROBABILITAS GABUNGAN", gabungan)

    elif probs_mata is not None:
        hasil_m = res_mata["hasil_model"][model_key]
        _render_verdict_card(
            kategori=hasil_m["kategori"],
            kepercayaan=hasil_m["kepercayaan"],
            subtitle=f"Berdasarkan Citra Mata saja | Model: <b>{model_key}</b>",
        )
        st.info("Unggah juga **Citra Insang** untuk mendapatkan evaluasi gabungan Mata + Insang.")
        st.plotly_chart(_chart_probabilitas_gabungan(probs_mata, None, None), width='stretch')
        _render_organ_prob_card(" PROBABILITAS MATA", hasil_m)

    else:
        hasil_i = res_insang["hasil_model"][model_key]
        _render_verdict_card(
            kategori=hasil_i["kategori"],
            kepercayaan=hasil_i["kepercayaan"],
            subtitle=f"Berdasarkan Citra Insang saja | Model: <b>{model_key}</b>",
        )
        st.info("Unggah juga **Citra Mata** untuk mendapatkan evaluasi gabungan Mata + Insang.")
        st.plotly_chart(_chart_probabilitas_gabungan(None, probs_insang, None), width='stretch')
        _render_organ_prob_card(" PROBABILITAS INSANG", hasil_i)

    # Tabel perbandingan seluruh 4 model
    with st.expander(" Perbandingan Prediksi Semua Model (MobileNetV3 Asli, Praproses, SVM, KNN)", expanded=True):
        baris_komp = []
        for mk in MODEL_KEYS:
            row = {"Model": mk}
            pm = res_mata["hasil_model"][mk] if res_mata is not None else None
            pi = res_insang["hasil_model"][mk] if res_insang is not None else None
            if pm is not None:
                row["Prediksi Mata"] = pm["kategori"]
                row["Prob. Mata"] = f"{pm['kepercayaan']:.2%}"
            if pi is not None:
                row["Prediksi Insang"] = pi["kategori"]
                row["Prob. Insang"] = f"{pi['kepercayaan']:.2%}"
            if pm is not None and pi is not None:
                gab_k = gabungkan_probabilitas_ikan(
                    pm["probs"],
                    pi["probs"],
                    metode=metode_gabung,
                    model_key=mk,
                    bobot_mata_kustom=bobot_mata_kustom,
                    bobot_insang_kustom=bobot_insang_kustom,
                )
                row["Keputusan Gabungan"] = gab_k["kategori"]
                row["Prob. Gabungan"] = f"{gab_k['kepercayaan']:.2%}"
                row["Sangat Segar"] = f"{gab_k['probabilitas']['Ikan Sangat Segar']:.1%}"
                row["Segar Biasa"] = f"{gab_k['probabilitas']['Ikan Segar Biasa']:.1%}"
                row["Tidak Segar"] = f"{gab_k['probabilitas']['Ikan Tidak Segar']:.1%}"
            baris_komp.append(row)
        st.dataframe(pd.DataFrame(baris_komp), width='stretch', hide_index=True)

    # Visualisasi tahapan pengolahan citra dan fitur
    with st.expander(" Detail Pengolahan Citra, Mask Segmentasi & 32 Fitur Ekstraksi", expanded=False):
        tabs = []
        if res_mata is not None:
            tabs.append(" Citra Mata")
        if res_insang is not None:
            tabs.append(" Citra Insang")
        tab_objs = st.tabs(tabs)
        idx_t = 0
        if res_mata is not None:
            with tab_objs[idx_t]:
                _render_pipeline_organ("Mata", res_mata)
            idx_t += 1
        if res_insang is not None:
            with tab_objs[idx_t]:
                _render_pipeline_organ("Insang", res_insang)
