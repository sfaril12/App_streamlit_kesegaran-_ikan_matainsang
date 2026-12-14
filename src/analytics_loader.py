"""Modul pemuat hasil eksperimen, metrik evaluasi 5-fold, dan dataset fitur dari notebook."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.image_pipeline import KOLOM_FITUR_MODEL, KOLOM_TEKSTUR, KOLOM_WARNA, NAMA_KELAS, ORGAN

# Parameter terbaik per fold dari output Cell 50 notebook untuk reproduksi OOF confusion matrix secara instan
BEST_PARAMS_OOF_NOTEBOOK = {
    "mata": {
        "SVM": {
            1: {"C": 10, "gamma": 0.01},
            2: {"C": 10, "gamma": 0.01},
            3: {"C": 100, "gamma": 0.01},
            4: {"C": 100, "gamma": 0.01},
            5: {"C": 10, "gamma": 0.01},
        },
        "KNN": {
            1: {"metric": "manhattan", "n_neighbors": 15, "weights": "distance"},
            2: {"metric": "manhattan", "n_neighbors": 15, "weights": "uniform"},
            3: {"metric": "manhattan", "n_neighbors": 5, "weights": "distance"},
            4: {"metric": "manhattan", "n_neighbors": 11, "weights": "distance"},
            5: {"metric": "manhattan", "n_neighbors": 11, "weights": "distance"},
        },
    },
    "insang": {
        "SVM": {
            1: {"C": 100, "gamma": 0.01},
            2: {"C": 100, "gamma": 0.01},
            3: {"C": 10, "gamma": 0.01},
            4: {"C": 10, "gamma": 0.01},
            5: {"C": 10, "gamma": "scale"},
        },
        "KNN": {
            1: {"metric": "manhattan", "n_neighbors": 3, "weights": "uniform"},
            2: {"metric": "euclidean", "n_neighbors": 3, "weights": "distance"},
            3: {"metric": "manhattan", "n_neighbors": 3, "weights": "distance"},
            4: {"metric": "manhattan", "n_neighbors": 3, "weights": "distance"},
            5: {"metric": "manhattan", "n_neighbors": 5, "weights": "distance"},
        },
    },
}


def muat_semua_csv(root_dir: str | Path) -> dict:
    """Membaca seluruh berkas CSV dan JSON hasil notebook dari direktori kerja."""
    root = Path(root_dir)
    data = {
        "ringkasan": pd.read_csv(root / "ringkasan_persiapan_data.csv"),
        "hasil_leakage": pd.read_csv(root / "hasil_leakage.csv"),
        "hasil_lintas_sumber": pd.read_csv(root / "hasil_lintas_sumber.csv"),
        "tahap1_kontras": pd.read_csv(root / "tahap1_kontras.csv"),
        "tahap1_psnr": pd.read_csv(root / "tahap1_psnr.csv"),
        "kandidat_segmentasi": pd.read_csv(root / "analisis_kandidat_segmentasi.csv"),
        "canny": pd.read_csv(root / "hasil_deteksi_tepi_canny.csv"),
        "uji_insang_30": pd.read_csv(root / "pengujian_segmentasi_insang_30_sampel.csv"),
        "svm_knn_fold": pd.read_csv(root / "hasil_5fold_svm_knn.csv"),
        "manifest": {o: pd.read_csv(root / f"manifest_{o}_5fold_sgkf.csv") for o in ORGAN},
        "profil": {o: pd.read_csv(root / f"profil_{o}_8b9ed7bb.csv") for o in ORGAN},
        "fitur": {o: pd.read_csv(root / f"fitur_warna_glcm_{o}.csv") for o in ORGAN},
    }

    with open(root / "baseline_leakage.json", "r", encoding="utf-8") as f:
        data["baseline_leakage"] = json.load(f)
    with open(root / "tahap1_pilihan.json", "r", encoding="utf-8") as f:
        data["tahap1_pilihan"] = json.load(f)

    # Gabungkan akurasi 5-fold seluruh 4 model
    baris_fold = [data["svm_knn_fold"].copy()]
    cnn_map = [
        ("MobileNetV3 (Asli)", "dasar"),
        ("MobileNetV3 (Praproses)", "praproses_dasar"),
    ]
    for label_model, prefix in cnn_map:
        for organ in ORGAN:
            df_c = pd.read_csv(root / f"hasil_5fold_cnn_{prefix}_{organ}.csv")
            df_c["Organ"] = organ
            df_c["Model"] = label_model
            baris_fold.append(df_c[["Organ", "Model", "Fold", "Akurasi"]])

    df_semua_fold = pd.concat(baris_fold, ignore_index=True)
    df_semua_fold["Model"] = df_semua_fold["Model"].replace(
        {"SVM": "SVM (RBF - 32 Fitur)", "KNN": "KNN (32 Fitur)"}
    )
    data["semua_fold"] = df_semua_fold

    # Ringkasan mean ± std per Organ & Model
    data["ringkasan_model"] = (
        df_semua_fold.groupby(["Organ", "Model"], as_index=False)["Akurasi"]
        .agg(Mean="mean", Std="std", Min="min", Max="max")
    )
    # Gunakan std populasi (ddof=0) agar persis sama dengan np.std di notebook
    std_pop = (
        df_semua_fold.groupby(["Organ", "Model"])["Akurasi"]
        .agg(lambda s: float(np.std(s.values, ddof=0)))
        .reset_index(name="Std_pop")
    )
    data["ringkasan_model"] = data["ringkasan_model"].merge(std_pop, on=["Organ", "Model"])

    # Prediksi Out-of-Fold (OOF) untuk CNN dari CSV
    oof = {o: {} for o in ORGAN}
    for organ in ORGAN:
        for label_model, prefix in cnn_map:
            dfs = [pd.read_csv(root / f"cnn_sgkf_{prefix}_{organ}_fold{k}.csv") for k in range(1, 6)]
            df_oof = pd.concat(dfs, ignore_index=True)
            oof[organ][label_model] = (df_oof["label"].values, df_oof["prediksi"].values)

    # Prediksi OOF untuk SVM & KNN dari fitur_warna_glcm + parameter terbaik per fold
    for organ in ORGAN:
        df_f = data["fitur"][organ].copy()
        df_f[KOLOM_FITUR_MODEL] = df_f[KOLOM_FITUR_MODEL].replace([np.inf, -np.inf], np.nan)
        X = df_f[KOLOM_FITUR_MODEL].values
        y = df_f["label"].values
        fold = df_f["fold"].values

        for model_short, label_model in [("SVM", "SVM (RBF - 32 Fitur)"), ("KNN", "KNN (32 Fitur)")]:
            y_pred = np.zeros_like(y)
            for k in range(1, 6):
                latih, uji = fold != k, fold == k
                params = BEST_PARAMS_OOF_NOTEBOOK[organ][model_short][k]
                if model_short == "SVM":
                    clf = SVC(kernel="rbf", probability=True, random_state=42, **params)
                else:
                    clf = KNeighborsClassifier(**params)
                pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", clf)])
                pipe.fit(X[latih], y[latih])
                y_pred[uji] = pipe.predict(X[uji])
            oof[organ][label_model] = (y, y_pred)

    data["oof"] = oof
    return data


def hitung_metrik_oof(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Menghitung confusion matrix dan classification report DataFrame dari prediksi OOF."""
    cm = confusion_matrix(y_true, y_pred)
    rep = classification_report(y_true, y_pred, target_names=NAMA_KELAS, output_dict=True)
    df_rep = pd.DataFrame(rep).T
    return {
        "cm": cm,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "report_df": df_rep,
    }


def hitung_ablasi_ciri(fitur_dict: dict[str, pd.DataFrame], svm_knn_fold: pd.DataFrame) -> pd.DataFrame:
    """Menghitung perbandingan akurasi SVM (5-Fold): Semua Fitur vs Warna vs Tekstur (Cell 54)."""
    baris = []
    for organ in ORGAN:
        df_f = fitur_dict[organ].copy()
        df_f[KOLOM_FITUR_MODEL] = df_f[KOLOM_FITUR_MODEL].replace([np.inf, -np.inf], np.nan)
        X = df_f[KOLOM_FITUR_MODEL].values
        y = df_f["label"].values
        fold = df_f["fold"].values

        idx_warna = [KOLOM_FITUR_MODEL.index(c) for c in KOLOM_WARNA]
        idx_tekstur = [KOLOM_FITUR_MODEL.index(c) for c in KOLOM_TEKSTUR]

        skor_all = svm_knn_fold[(svm_knn_fold["Organ"] == organ) & (svm_knn_fold["Model"] == "SVM")]["Akurasi"].values
        baris.append(
            {
                "Organ": organ.capitalize(),
                "Kelompok Fitur": f"Semua Fitur ({len(KOLOM_FITUR_MODEL)})",
                "Jumlah Fitur": len(KOLOM_FITUR_MODEL),
                "Akurasi Mean": float(np.mean(skor_all)),
                "Akurasi Std": float(np.std(skor_all, ddof=0)),
            }
        )

        for nama, idx in [
            (f"Ciri Warna ({len(idx_warna)})", idx_warna),
            (f"Ciri Tekstur GLCM ({len(idx_tekstur)})", idx_tekstur),
        ]:
            skor = []
            for k in range(1, 6):
                latih, uji = fold != k, fold == k
                pipe = Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("model", SVC(kernel="rbf", random_state=42)),
                    ]
                )
                pipe.fit(X[latih][:, idx], y[latih])
                skor.append(pipe.score(X[uji][:, idx], y[uji]))
            baris.append(
                {
                    "Organ": organ.capitalize(),
                    "Kelompok Fitur": nama,
                    "Jumlah Fitur": len(idx),
                    "Akurasi Mean": float(np.mean(skor)),
                    "Akurasi Std": float(np.std(skor, ddof=0)),
                }
            )
    return pd.DataFrame(baris)
