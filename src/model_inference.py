"""Modul pemuatan model dan inferensi kesegaran ikan (Mata & Insang).

Mendukung 4 jenis model dari notebook untuk masing-masing organ:
1. MobileNetV3 (Citra Asli)
2. MobileNetV3 (Praproses CLAHE + Median)
3. SVM RBF (32 Fitur Warna, Tekstur GLCM/LBP & Geometri)
4. KNN (32 Fitur Warna, Tekstur GLCM/LBP & Geometri)
"""

from __future__ import annotations

from pathlib import Path
import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from src.image_pipeline import NAMA_KELAS, ORGAN, proses_citra_lengkap

MODEL_KEYS = [
    "MobileNetV3 (Citra Asli)",
    "MobileNetV3 (Praproses)",
    "SVM (RBF - 32 Fitur)",
    "KNN (32 Fitur)",
]

# Akurasi rata-rata 5-fold CV dari notebook untuk pembobotan otomatis gabungan Mata + Insang
AKURASI_CV_MODEL = {
    "MobileNetV3 (Citra Asli)": {"mata": 0.6268, "insang": 0.9672},
    "MobileNetV3 (Praproses)": {"mata": 0.6107, "insang": 0.9671},
    "SVM (RBF - 32 Fitur)": {"mata": 0.5605, "insang": 0.9097},
    "KNN (32 Fitur)": {"mata": 0.5077, "insang": 0.8559},
}

TRANSFORM_CNN = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def _buat_mobilenet_eval(path_weights: Path) -> nn.Module:
    model = models.mobilenet_v3_small(weights=None)
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, len(NAMA_KELAS))
    state_dict = torch.load(path_weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def muat_semua_model(models_dir: str | Path) -> dict:
    """Memuat seluruh artifak model (.joblib & .pth) dan scaler dari folder models."""
    base = Path(models_dir)
    bundle: dict[str, dict] = {o: {} for o in ORGAN}
    for organ in ORGAN:
        bundle[organ] = {
            "svm": joblib.load(base / f"best_svm_{organ}.joblib"),
            "knn": joblib.load(base / f"best_knn_{organ}.joblib"),
            "scaler": joblib.load(base / f"scaler_{organ}.joblib"),
            "cnn_asli": _buat_mobilenet_eval(base / f"mobilenetv3_{organ}.pth"),
            "cnn_praproses": _buat_mobilenet_eval(base / f"mobilenetv3_{organ}_praproses.pth"),
        }
    return bundle


def _prediksi_cnn(model: nn.Module, img_rgb: np.ndarray) -> np.ndarray:
    pil_img = Image.fromarray(img_rgb)
    tensor = TRANSFORM_CNN(pil_img).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    return probs.astype(np.float64)


def _format_hasil(probs: np.ndarray, model_key: str) -> dict:
    idx = int(np.argmax(probs))
    return {
        "model": model_key,
        "probs": probs,
        "probabilitas": {NAMA_KELAS[i]: float(probs[i]) for i in range(len(NAMA_KELAS))},
        "prediksi_idx": idx,
        "kategori": NAMA_KELAS[idx],
        "kepercayaan": float(probs[idx]),
    }


def prediksi_organ_lengkap(img_bgr: np.ndarray, organ: str, bundle: dict) -> dict:
    """Menjalankan praproses, segmentasi, ekstraksi fitur, dan inferensi seluruh 4 model untuk 1 citra."""
    artefak = proses_citra_lengkap(img_bgr, organ)
    model_organ = bundle[organ]

    probs_cnn_asli = _prediksi_cnn(model_organ["cnn_asli"], artefak["img_asli_rgb"])
    probs_cnn_prep = _prediksi_cnn(model_organ["cnn_praproses"], artefak["img_prep_rgb"])

    scaled_fitur = model_organ["scaler"].transform(artefak["fitur_vec"])
    probs_svm = model_organ["svm"].predict_proba(scaled_fitur)[0].astype(np.float64)
    probs_knn = model_organ["knn"].predict_proba(scaled_fitur)[0].astype(np.float64)

    hasil_model = {
        "MobileNetV3 (Citra Asli)": _format_hasil(probs_cnn_asli, "MobileNetV3 (Citra Asli)"),
        "MobileNetV3 (Praproses)": _format_hasil(probs_cnn_prep, "MobileNetV3 (Praproses)"),
        "SVM (RBF - 32 Fitur)": _format_hasil(probs_svm, "SVM (RBF - 32 Fitur)"),
        "KNN (32 Fitur)": _format_hasil(probs_knn, "KNN (32 Fitur)"),
    }

    return {
        "organ": organ,
        "artefak": artefak,
        "hasil_model": hasil_model,
    }


def decode_uploaded_image(file_bytes: bytes) -> np.ndarray | None:
    """Mengubah bytes file unggahan menjadi citra BGR OpenCV."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def gabungkan_probabilitas_ikan(
    probs_mata: np.ndarray,
    probs_insang: np.ndarray,
    metode: str = "weighted_cv",
    model_key: str = "MobileNetV3 (Citra Asli)",
    bobot_mata_kustom: float = 0.4,
    bobot_insang_kustom: float = 0.6,
) -> dict:
    """Menggabungkan probabilitas Mata dan Insang untuk menentukan kesegaran ikan akhir."""
    if metode == "weighted_cv":
        acc = AKURASI_CV_MODEL.get(model_key, {"mata": 0.6268, "insang": 0.9672})
        raw_m, raw_i = acc["mata"], acc["insang"]
    elif metode == "equal":
        raw_m, raw_i = 0.5, 0.5
    else:
        raw_m, raw_i = max(float(bobot_mata_kustom), 0.0), max(float(bobot_insang_kustom), 0.0)
        if raw_m + raw_i == 0:
            raw_m, raw_i = 0.5, 0.5

    total_w = raw_m + raw_i
    w_mata = raw_m / total_w
    w_insang = raw_i / total_w

    probs_gabungan = w_mata * np.asarray(probs_mata, dtype=np.float64) + w_insang * np.asarray(
        probs_insang, dtype=np.float64
    )
    probs_gabungan = probs_gabungan / np.sum(probs_gabungan)
    idx = int(np.argmax(probs_gabungan))

    kat_mata = NAMA_KELAS[int(np.argmax(probs_mata))]
    kat_insang = NAMA_KELAS[int(np.argmax(probs_insang))]
    kat_akhir = NAMA_KELAS[idx]

    return {
        "probs": probs_gabungan,
        "probabilitas": {NAMA_KELAS[i]: float(probs_gabungan[i]) for i in range(len(NAMA_KELAS))},
        "prediksi_idx": idx,
        "kategori": kat_akhir,
        "kepercayaan": float(probs_gabungan[idx]),
        "bobot_mata": float(w_mata),
        "bobot_insang": float(w_insang),
        "konsisten": kat_mata == kat_insang,
        "kategori_mata": kat_mata,
        "kategori_insang": kat_insang,
    }
