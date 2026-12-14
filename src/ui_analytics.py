"""Halaman UI visualisasi hasil model, eksperimen praproses, segmentasi, dan analisis fitur."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics_loader import hitung_ablasi_ciri, hitung_metrik_oof
from src.image_pipeline import KOLOM_FITUR_MODEL, NAMA_KELAS, ORGAN


def render_halaman_evaluasi(data: dict) -> None:
    """Menampilkan perbandingan 5-fold CV seluruh model, confusion matrix, dan classification report."""
    st.title(" Hasil & Evaluasi Model Klasifikasi (5-Fold SGKF)")
    st.markdown(
        "Ringkasan performa seluruh model yang dilatih pada notebook menggunakan validasi silang "
        "**StratifiedGroupKFold 5-Fold** (anti kebocoran grup/duplikat)."
    )

    ringkasan = data["ringkasan_model"].copy()
    ringkasan["Organ_Label"] = ringkasan["Organ"].str.capitalize()

    best_insang = ringkasan[ringkasan["Organ"] == "insang"].sort_values("Mean", ascending=False).iloc[0]
    best_mata = ringkasan[ringkasan["Organ"] == "mata"].sort_values("Mean", ascending=False).iloc[0]
    svm_insang = ringkasan[(ringkasan["Organ"] == "insang") & (ringkasan["Model"].str.startswith("SVM"))].iloc[0]
    svm_mata = ringkasan[(ringkasan["Organ"] == "mata") & (ringkasan["Model"].str.startswith("SVM"))].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model Terbaik Insang", f"{best_insang['Mean']:.2%}", f"±{best_insang['Std_pop']:.2%} ({best_insang['Model']})")
    k2.metric("Model Terbaik Mata", f"{best_mata['Mean']:.2%}", f"±{best_mata['Std_pop']:.2%} ({best_mata['Model']})")
    k3.metric("ML Klasik Terbaik Insang", f"{svm_insang['Mean']:.2%}", f"±{svm_insang['Std_pop']:.2%} (SVM RBF)")
    k4.metric("ML Klasik Terbaik Mata", f"{svm_mata['Mean']:.2%}", f"±{svm_mata['Std_pop']:.2%} (SVM RBF)")

    st.divider()
    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        fig_bar = px.bar(
            ringkasan,
            x="Model",
            y=ringkasan["Mean"] * 100,
            color="Organ_Label",
            barmode="group",
            error_y=ringkasan["Std_pop"] * 100,
            text=ringkasan["Mean"].map(lambda v: f"{v:.1%}"),
            title="Perbandingan Akurasi Rata-rata 5-Fold (± Std)",
            labels={"y": "Akurasi (%)", "Organ_Label": "Organ"},
            color_discrete_map={"Mata": "#3B82F6", "Insang": "#0F766E"},
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(yaxis=dict(range=[0, 112], title="Akurasi (%)"), height=420)
        st.plotly_chart(fig_bar, width='stretch')

    with col_right:
        df_fold = data["semua_fold"].copy()
        df_fold["Organ_Label"] = df_fold["Organ"].str.capitalize()
        organ_filter = st.radio("Tampilkan Grafik per Fold untuk:", ["insang", "mata"], format_func=str.capitalize, horizontal=True)
        df_f_sub = df_fold[df_fold["Organ"] == organ_filter]
        fig_line = px.line(
            df_f_sub,
            x="Fold",
            y=df_f_sub["Akurasi"] * 100,
            color="Model",
            markers=True,
            title=f"Dinamika Akurasi per Fold {organ_filter.capitalize()}",
            labels={"y": "Akurasi (%)"},
        )
        fig_line.update_layout(xaxis=dict(dtick=1), yaxis=dict(range=[40, 103], title="Akurasi (%)"), height=365)
        st.plotly_chart(fig_line, width='stretch')

    # Tabel lengkap mean ± std dan pivot per fold
    with st.expander(" Tabel Rekapitulasi Akurasi 5-Fold per Model & Organ", expanded=False):
        tampil = ringkasan.copy()
        tampil["Akurasi (Mean ± Std)"] = tampil.apply(lambda r: f"{r['Mean']:.2%} ± {r['Std_pop']:.2%}", axis=1)
        tampil["Rentang (Min - Max)"] = tampil.apply(lambda r: f"{r['Min']:.2%} - {r['Max']:.2%}", axis=1)
        st.dataframe(
            tampil[["Organ_Label", "Model", "Akurasi (Mean ± Std)", "Rentang (Min - Max)"]].rename(
                columns={"Organ_Label": "Organ"}
            ),
            width='stretch',
            hide_index=True,
        )
        pivot = data["semua_fold"].pivot_table(index=["Organ", "Model"], columns="Fold", values="Akurasi")
        st.dataframe(pivot.style.format("{:.2%}"), width='stretch')

    st.divider()
    st.subheader(" Confusion Matrix & Classification Report (Out-of-Fold 5-Fold)")
    c_sel1, c_sel2 = st.columns(2)
    with c_sel1:
        organ_cm = st.selectbox("Pilih Organ", ORGAN, format_func=str.capitalize, key="cm_organ")
    with c_sel2:
        daftar_model_oof = list(data["oof"][organ_cm].keys())
        model_cm = st.selectbox("Pilih Model", daftar_model_oof, key="cm_model")

    y_true, y_pred = data["oof"][organ_cm][model_cm]
    metrik = hitung_metrik_oof(y_true, y_pred)

    col_cm, col_rep = st.columns([1, 1.15])
    with col_cm:
        cm = metrik["cm"]
        fig_cm = px.imshow(
            cm,
            x=["Sangat Segar", "Segar Biasa", "Tidak Segar"],
            y=["Sangat Segar", "Segar Biasa", "Tidak Segar"],
            text_auto=True,
            color_continuous_scale="Blues",
            title=f"Confusion Matrix OOF: {organ_cm.capitalize()} {model_cm}<br>(Akurasi Gabungan OOF: {metrik['accuracy']:.2%})",
            labels=dict(x="Prediksi Model", y="Label Aktual", color="Jumlah"),
        )
        fig_cm.update_layout(height=420)
        st.plotly_chart(fig_cm, width='stretch')

    with col_rep:
        st.markdown(f"**Classification Report ({organ_cm.capitalize()} {model_cm})**")
        rep_df = metrik["report_df"].copy()
        rep_df.index.name = "Kelas / Rata-rata"
        st.dataframe(
            rep_df.style.format(
                {"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}
            ),
            width='stretch',
            height=265,
        )
        st.caption(
            "Catatan: Confusion matrix Out-of-Fold menggabungkan prediksi seluruh data uji di ke-5 fold "
            "sehingga setiap citra dievaluasi oleh model yang tidak melihatnya saat pelatihan."
        )


def render_halaman_eksperimen(data: dict) -> None:
    """Menampilkan EDA dataset, audit leakage, eksperimen praproses Tahap 1, dan segmentasi."""
    st.title(" Eksperimen Dataset, Praproses & Segmentasi")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1 Dataset & 5-Fold SGKF",
            "2 Audit Kebocoran & Lintas Sumber",
            "3 Praproses (Kontras & PSNR)",
            "4 Segmentasi & Deteksi Tepi",
        ]
    )

    with tab1:
        st.subheader("Ringkasan Persiapan Data")
        st.dataframe(data["ringkasan"], width='stretch', hide_index=True)

        c1, c2 = st.columns(2)
        for col, organ in zip([c1, c2], ORGAN):
            with col:
                m = data["manifest"][organ]
                ct = pd.crosstab(m["category"], m["fold"]).reindex(NAMA_KELAS)
                ct_melt = ct.reset_index().melt(id_vars="category", var_name="Fold", value_name="Jumlah")
                fig = px.bar(
                    ct_melt,
                    x="Fold",
                    y="Jumlah",
                    color="category",
                    barmode="group",
                    title=f"Distribusi Kelas per Fold SGKF {organ.capitalize()} ({len(m)} citra)",
                    labels={"category": "Kategori"},
                )
                fig.update_layout(height=360)
                st.plotly_chart(fig, width='stretch')

        st.subheader("Profil Statistik Citra Asli (Resolusi, Kecerahan, Kontras, Ketajaman)")
        organ_p = st.radio("Organ Profil Citra:", ORGAN, format_func=str.capitalize, horizontal=True, key="prof_org")
        df_p = data["profil"][organ_p]
        df_p = df_p[df_p["rusak"] == False].copy()

        p1, p2, p3 = st.columns(3)
        for col, kol, jud in zip(
            [p1, p2, p3],
            ["kecerahan", "kontras", "ketajaman"],
            ["Kecerahan (0-255)", "Kontras (Std Gray)", "Ketajaman (Var. Laplacian)"],
        ):
            with col:
                fig_b = px.box(df_p, x="category", y=kol, color="category", title=jud, category_orders={"category": NAMA_KELAS})
                fig_b.update_layout(showlegend=False, xaxis_title="", height=340)
                if kol == "ketajaman":
                    fig_b.update_yaxes(type="log")
                st.plotly_chart(fig_b, width='stretch')

        med_tbl = (
            df_p.groupby("category")[["w", "h", "kecerahan", "kontras", "ketajaman", "ukuran_file_kb"]]
            .median()
            .reindex(NAMA_KELAS)
            .round(2)
        )
        st.dataframe(med_tbl, width='stretch')

    with tab2:
        st.subheader("Uji Kebocoran Data (Metadata & Statistik Non-Visual)")
        hl = data["hasil_leakage"].copy()
        hl["Set"] = hl["Set fitur"].str[0]
        b_leak = data["baseline_leakage"]
        c1, c2 = st.columns(2)
        for col, organ in zip([c1, c2], ["Mata", "Insang"]):
            with col:
                sub = hl[hl["Organ"] == organ]
                fig_l = px.bar(
                    sub,
                    x="Set",
                    y=sub["Akurasi"] * 100,
                    color="Model",
                    barmode="group",
                    error_y=sub["Simpangan baku"] * 100,
                    title=f"Uji Kebocoran  {organ} (Maks pasca-normalisasi: {b_leak[organ.lower()]:.1%})",
                    labels={"y": "Akurasi (%)"},
                )
                fig_l.add_hline(y=33.33, line_dash="dash", line_color="gray", annotation_text="Acak (33,3%)")
                fig_l.add_hline(y=40.0, line_dash="dot", line_color="red", annotation_text="Ambang (40%)")
                fig_l.update_layout(yaxis=dict(range=[0, 100], title="Akurasi (%)"), height=380)
                st.plotly_chart(fig_l, width='stretch')

        st.dataframe(
            hl.style.format({"Akurasi": "{:.2%}", "Simpangan baku": "{:.2%}"}),
            width='stretch',
            hide_index=True,
        )

        st.subheader("Uji Dalam-Sumber vs Lintas-Sumber (Insang: Resolusi Kecil vs Besar)")
        hls = data["hasil_lintas_sumber"].copy()
        fig_ls = px.bar(
            hls,
            x="Uji",
            y=hls["Akurasi"] * 100,
            color="Model",
            barmode="group",
            title="Generalisasi Statistik Non-Visual Lintas Sumber Resolusi (Insang)",
            labels={"y": "Akurasi (%)"},
        )
        fig_ls.add_hline(y=50.0, line_dash="dash", line_color="gray", annotation_text="Acak Biner (50%)")
        fig_ls.update_layout(yaxis=dict(range=[0, 105], title="Akurasi (%)"), height=400)
        st.plotly_chart(fig_ls, width='stretch')

    with tab3:
        st.subheader("Perbandingan Metode Perbaikan Kontras (Kanal V HSV)")
        tk = data["tahap1_kontras"].copy()
        c1, c2 = st.columns(2)
        with c1:
            fig_ent = px.bar(
                tk,
                x="Metode",
                y="Entropi V",
                color="Organ",
                barmode="group",
                title="Entropi Kanal V (Lebih Tinggi = Detail Kontras Lebih Kaya)",
            )
            fig_ent.update_layout(height=360)
            st.plotly_chart(fig_ent, width='stretch')
        with c2:
            fig_hue = px.bar(
                tk,
                x="Metode",
                y="Pergeseran hue",
                color="Organ",
                barmode="group",
                title="Pergeseran Hue (Lebih Rendah = Warna Asli Lebih Terjaga)",
            )
            fig_hue.update_layout(height=360)
            st.plotly_chart(fig_hue, width='stretch')
        st.dataframe(
            tk.style.format({"Entropi V": "{:.2f}", "Std V": "{:.1f}", "Piksel jenuh (%)": "{:.2f}", "Pergeseran hue": "{:.2f}"}),
            width='stretch',
            hide_index=True,
        )

        st.subheader("Evaluasi Filter Reduksi Derau (PSNR vs Rasio Ketajaman)")
        tp = data["tahap1_psnr"].copy()
        tp["Filter_k"] = tp.apply(lambda r: "tanpa filter" if r["Filter"] == "tanpa filter" else f"{r['Filter']} (k={r['k']})", axis=1)
        organ_psnr = st.radio("Pilih Organ (PSNR):", ["Mata", "Insang"], horizontal=True, key="psnr_org")
        tp_sub = tp[tp["Organ"] == organ_psnr]
        fig_psnr = px.bar(
            tp_sub,
            x="Filter_k",
            y="PSNR",
            color="Derau",
            barmode="group",
            title=f"PSNR (dB) per Filter & Jenis Derau  {organ_psnr}",
            labels={"Filter_k": "Filter & Ukuran Kernel", "PSNR": "PSNR (dB)"},
        )
        fig_psnr.update_layout(height=380)
        st.plotly_chart(fig_psnr, width='stretch')

        st.info(f"Konfigurasi praproses terpilih otomatis dari notebook (`tahap1_pilihan.json`): `{data['tahap1_pilihan']}`")

    with tab4:
        st.subheader("Analisis Kandidat Mask Otsu (Kanal V & S)")
        ks = data["kandidat_segmentasi"].copy()
        ringkasan_seg = (
            ks.groupby(["Organ", "Metode"], as_index=False)[
                ["Foreground (%)", "Jumlah komponen", "Dominasi komponen terbesar (%)", "Foreground tepi (%)"]
            ]
            .mean()
            .round(2)
        )
        st.dataframe(ringkasan_seg, width='stretch', hide_index=True)

        st.subheader("Rasio Tepi Canny pada ROI Mask")
        cn = data["canny"].copy()
        fig_cn = px.box(
            cn,
            x="Metode mask",
            y="Rasio tepi ROI (%)",
            color="Organ",
            title="Distribusi Rasio Piksel Tepi Canny pada ROI",
        )
        fig_cn.update_layout(height=360)
        st.plotly_chart(fig_cn, width='stretch')

        st.subheader("Pengujian Segmentasi Otomatis Insang (30 Sampel  HSV + Lab a* + GrabCut)")
        u30 = data["uji_insang_30"].copy()
        fig_u30 = px.box(
            u30,
            x="Kelas",
            y="Foreground (%)",
            color="Kelas",
            points="all",
            category_orders={"Kelas": NAMA_KELAS},
            title="Persentase Area Foreground Insang Hasil Segmentasi Otomatis (30 Sampel)",
        )
        fig_u30.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_u30, width='stretch')
        st.dataframe(u30, width='stretch', hide_index=True)


def render_halaman_fitur(data: dict) -> None:
    """Menampilkan analisis ablasi warna vs tekstur dan eksplorasi 32 fitur ekstraksi."""
    st.title(" Eksplorasi Fitur Warna, Tekstur GLCM/LBP & Geometri")

    st.subheader("Ablasi Kelompok Fitur pada SVM 5-Fold (Cell 54)")
    df_abl = hitung_ablasi_ciri(data["fitur"], data["svm_knn_fold"])
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig_abl = px.bar(
            df_abl,
            x="Kelompok Fitur",
            y=df_abl["Akurasi Mean"] * 100,
            color="Organ",
            barmode="group",
            error_y=df_abl["Akurasi Std"] * 100,
            text=df_abl["Akurasi Mean"].map(lambda v: f"{v:.1%}"),
            title="Kontribusi Ciri Warna vs Ciri Tekstur GLCM vs Gabungan",
            labels={"y": "Akurasi 5-Fold (%)"},
            color_discrete_map={"Mata": "#3B82F6", "Insang": "#0F766E"},
        )
        fig_abl.update_traces(textposition="outside")
        fig_abl.update_layout(yaxis=dict(range=[0, 110], title="Akurasi 5-Fold (%)"), height=390)
        st.plotly_chart(fig_abl, width='stretch')
    with c2:
        t_abl = df_abl.copy()
        t_abl["Akurasi (Mean ± Std)"] = t_abl.apply(
            lambda r: f"{r['Akurasi Mean']:.2%} ± {r['Akurasi Std']:.2%}", axis=1
        )
        st.dataframe(
            t_abl[["Organ", "Kelompok Fitur", "Jumlah Fitur", "Akurasi (Mean ± Std)"]],
            width='stretch',
            hide_index=True,
        )
        st.info(
            "Pada citra **Insang**, ciri warna saja sudah menghasilkan akurasi ~89,47% (mendekati gabungan 90,97%), "
            "sedangkan pada **Mata** kombinasi warna dan tekstur memberikan kontribusi seimbang."
        )

    st.divider()
    st.subheader("Distribusi 32 Fitur Ekstraksi per Kelas")
    fc1, fc2 = st.columns([1, 2])
    with fc1:
        organ_f = st.selectbox("Pilih Organ", ORGAN, format_func=str.capitalize, key="feat_organ")
    with fc2:
        fitur_pilihan = st.selectbox(
            "Pilih Fitur untuk Divisualisasikan",
            KOLOM_FITUR_MODEL + ["rasio_area_mask_pct"],
            index=KOLOM_FITUR_MODEL.index("lab_a_mean"),
        )

    df_feat = data["fitur"][organ_f].copy()
    fig_dist = px.violin(
        df_feat,
        x="category",
        y=fitur_pilihan,
        color="category",
        box=True,
        category_orders={"category": NAMA_KELAS},
        title=f"Distribusi Fitur `{fitur_pilihan}` {organ_f.capitalize()}",
        labels={"category": "Kategori"},
    )
    fig_dist.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig_dist, width='stretch')

    st.dataframe(
        df_feat.groupby("category")[fitur_pilihan].agg(["count", "mean", "std", "median", "min", "max"]).reindex(NAMA_KELAS).round(4),
        width='stretch',
    )

    with st.expander(" Matriks Korelasi Fitur Numerik", expanded=False):
        corr = df_feat[KOLOM_FITUR_MODEL].corr().round(2)
        fig_corr = px.imshow(
            corr,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title=f"Korelasi Antar 32 Fitur {organ_f.capitalize()}",
        )
        fig_corr.update_layout(height=680)
        st.plotly_chart(fig_corr, width='stretch')
