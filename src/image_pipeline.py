"""Modul pemrosesan citra, segmentasi ROI, dan ekstraksi fitur untuk mata & insang ikan.

Seluruh konstanta, parameter praproses, segmentasi GrabCut/HSV+Lab, dan
ekstraksi 32 fitur warna, tekstur (GLCM + LBP), serta geometri disamakan
dengan notebook `klasifikasi_ikan_(insang_dan_mata).ipynb`.
"""

from __future__ import annotations

import cv2
import numpy as np

KELAS = {
    "Ikan Sangat Segar": 0,
    "Ikan Segar Biasa": 1,
    "Ikan Tidak Segar": 2,
}
NAMA_KELAS = list(KELAS.keys())
ORGAN = ["mata", "insang"]

CFG = {
    "random_state": 42,
    "SISI_MAKS": {"mata": 512, "insang": 256},
    "ukuran_roi": 128,
    "praproses": {"clip_limit": 2.0, "tile_grid": (8, 8), "median_k": 3},
    "praproses_organ": {},
}

LEVEL_GLCM = 32
JARAK_GLCM = [1, 2]
ARAH_GLCM = [(0, 1), (1, 1), (1, 0), (1, -1)]
AMBANG_BAWAH_CANNY = 50
AMBANG_ATAS_CANNY = 150

KOLOM_FITUR_MODEL = [
    "hue_mean",
    "hue_konsentrasi",
    "s_mean",
    "s_std",
    "v_mean",
    "v_std",
    "lab_L_mean",
    "lab_L_std",
    "lab_a_mean",
    "lab_a_std",
    "lab_b_mean",
    "lab_b_std",
    "ycrcb_Y_mean",
    "ycrcb_Y_std",
    "ycrcb_Cr_mean",
    "ycrcb_Cb_mean",
    "circularity",
    "eccentricity",
    "lbp_mean",
    "lbp_std",
] + [
    f"glcm_{nama}_d{jarak}"
    for jarak in JARAK_GLCM
    for nama in ["contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation"]
]

KOLOM_WARNA = [c for c in KOLOM_FITUR_MODEL if "mean" in c or "std" in c or "konsentrasi" in c]
KOLOM_TEKSTUR = [c for c in KOLOM_FITUR_MODEL if "glcm" in c]


def resize_kerja(img: np.ndarray, sisi_maks: int) -> np.ndarray:
    """Memperkecil citra bila sisi terpanjang > sisi_maks dengan menjaga rasio aspek."""
    h, w = img.shape[:2]
    terpanjang = max(h, w)
    if terpanjang > sisi_maks:
        skala = sisi_maks / terpanjang
        return cv2.resize(
            img,
            (int(round(w * skala)), int(round(h * skala))),
            interpolation=cv2.INTER_AREA,
        )
    return img.copy()


def terapkan_kontras(
    v: np.ndarray,
    metode: str = "clahe",
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Perbaikan kontras pada kanal V (uint8)."""
    if metode == "clahe":
        return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid)).apply(v)
    if metode == "he":
        return cv2.equalizeHist(v)
    if metode == "stretch":
        lo, hi = np.percentile(v, (1, 99))
        if hi <= lo:
            return v.copy()
        return np.clip((v.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    if metode in ("asli", "none"):
        return v.copy()
    raise ValueError(f"Metode kontras tidak dikenal: {metode}")


def terapkan_filter(img: np.ndarray, nama: str = "median", k: int = 3) -> np.ndarray:
    """Reduksi derau menggunakan filter median, gaussian, atau bilateral."""
    if nama == "median":
        return cv2.medianBlur(img, k)
    if nama == "gaussian":
        return cv2.GaussianBlur(img, (k, k), 0)
    if nama == "bilateral":
        return cv2.bilateralFilter(img, k, 50, 50)
    if nama in ("tanpa", "none"):
        return img.copy()
    raise ValueError(f"Filter tidak dikenal: {nama}")


def praproses_citra(img_bgr: np.ndarray, organ: str, kembalikan_langkah: bool = False):
    """Normalisasi ukuran -> HSV -> CLAHE kanal V -> reduksi derau median."""
    p = {**CFG["praproses"], **CFG.get("praproses_organ", {}).get(organ, {})}
    metode = p.get("kontras", "clahe")
    filt = p.get("filter", "median")
    k = p.get("k_filter", p["median_k"])
    img_n = resize_kerja(img_bgr, CFG["SISI_MAKS"][organ])
    h, s, v = cv2.split(cv2.cvtColor(img_n, cv2.COLOR_BGR2HSV))
    v2 = terapkan_kontras(v, metode, p["clip_limit"], p["tile_grid"])
    bgr_kontras = cv2.cvtColor(cv2.merge([h, s, v2]), cv2.COLOR_HSV2BGR)
    hasil = terapkan_filter(bgr_kontras, filt, k)
    if kembalikan_langkah:
        return {"normal": img_n, "clahe": bgr_kontras, "hasil": hasil}
    return hasil


def segmentasi_mata_grabcut(img_bgr: np.ndarray, iterasi: int = 5) -> np.ndarray:
    """Segmentasi area mata ikan dengan GrabCut elips terpusat."""
    tinggi, lebar = img_bgr.shape[:2]
    mask_gc = np.zeros((tinggi, lebar), np.uint8)
    pusat_x, pusat_y = lebar // 2, tinggi // 2

    cv2.ellipse(
        mask_gc,
        (pusat_x, pusat_y),
        (max(int(lebar * 0.34), 1), max(int(tinggi * 0.34), 1)),
        0,
        0,
        360,
        3,
        -1,
    )
    cv2.ellipse(
        mask_gc,
        (pusat_x, pusat_y),
        (max(int(lebar * 0.18), 1), max(int(tinggi * 0.18), 1)),
        0,
        0,
        360,
        1,
        -1,
    )

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, mask_gc, None, bgd_model, fgd_model, iterasi, cv2.GC_INIT_WITH_MASK)

    return np.where(
        (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)


def segmentasi_insang_otomatis(img_bgr: np.ndarray, iterasi: int = 5) -> dict:
    """Segmentasi area insang otomatis menggunakan kombinasi HSV + Lab a* + GrabCut."""
    tinggi, lebar = img_bgr.shape[:2]
    total_piksel = tinggi * lebar

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask_merah_1 = cv2.inRange(hsv, np.array([0, 45, 25]), np.array([15, 255, 255]))
    mask_merah_2 = cv2.inRange(hsv, np.array([165, 45, 25]), np.array([180, 255, 255]))
    mask_hsv = cv2.bitwise_or(mask_merah_1, mask_merah_2)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    kanal_a = lab[:, :, 1]
    ambang_lab, mask_lab = cv2.threshold(kanal_a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask_gabungan = cv2.bitwise_or(mask_hsv, mask_lab)
    kernel_awal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_kandidat = cv2.morphologyEx(mask_gabungan, cv2.MORPH_OPEN, kernel_awal, iterations=1)

    mask_gc = np.full((tinggi, lebar), cv2.GC_PR_BGD, dtype=np.uint8)
    mask_gc[mask_kandidat > 0] = cv2.GC_PR_FGD

    ukuran_batas = max(2, int(min(tinggi, lebar) * 0.025))
    mask_gc[:ukuran_batas, :] = cv2.GC_BGD
    mask_gc[-ukuran_batas:, :] = cv2.GC_BGD
    mask_gc[:, :ukuran_batas] = cv2.GC_BGD
    mask_gc[:, -ukuran_batas:] = cv2.GC_BGD

    mask_kuat = cv2.morphologyEx(cv2.bitwise_and(mask_hsv, mask_lab), cv2.MORPH_OPEN, kernel_awal, iterations=1)
    jumlah_kuat = cv2.countNonZero(mask_kuat)
    jumlah_kandidat = cv2.countNonZero(mask_kandidat)

    if jumlah_kuat >= max(10, int(total_piksel * 0.0001)):
        mask_gc[mask_kuat > 0] = cv2.GC_FGD
    elif jumlah_kandidat >= 20:
        nilai_kandidat = kanal_a[mask_kandidat > 0]
        ambang_kuat = np.percentile(nilai_kandidat, 85)
        mask_kuat_alternatif = (mask_kandidat > 0) & (kanal_a >= ambang_kuat)
        if np.count_nonzero(mask_kuat_alternatif) >= 10:
            mask_gc[mask_kuat_alternatif] = cv2.GC_FGD
        else:
            mask_erosi = cv2.erode(mask_kandidat, kernel_awal, iterations=1)
            if cv2.countNonZero(mask_erosi) > 0:
                mask_gc[mask_erosi > 0] = cv2.GC_FGD

    jumlah_foreground_pasti = np.count_nonzero(mask_gc == cv2.GC_FGD)
    if jumlah_kandidat >= 20 and jumlah_foreground_pasti >= 5:
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        try:
            cv2.grabCut(img_bgr, mask_gc, None, bgd_model, fgd_model, iterasi, cv2.GC_INIT_WITH_MASK)
            mask_grabcut = np.where(
                (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD),
                255,
                0,
            ).astype(np.uint8)
        except cv2.error:
            mask_grabcut = mask_kandidat.copy()
    else:
        mask_grabcut = mask_kandidat.copy()

    jumlah, label, statistik, _ = cv2.connectedComponentsWithStats(mask_grabcut, connectivity=8)
    mask_komponen = np.zeros_like(mask_grabcut)
    luas_minimum = max(int(total_piksel * 0.0003), 10)
    komponen_terpilih = [i for i in range(1, jumlah) if statistik[i, cv2.CC_STAT_AREA] >= luas_minimum]
    komponen_terpilih = sorted(
        komponen_terpilih,
        key=lambda i: statistik[i, cv2.CC_STAT_AREA],
        reverse=True,
    )[:8]
    for i in komponen_terpilih:
        mask_komponen[label == i] = 255

    kernel_morfologi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_opening = cv2.morphologyEx(mask_komponen, cv2.MORPH_OPEN, kernel_morfologi, iterations=1)
    mask_closing = cv2.morphologyEx(mask_opening, cv2.MORPH_CLOSE, kernel_morfologi, iterations=2)

    return {
        "mask_hsv": mask_hsv,
        "mask_lab": mask_lab,
        "mask_gabungan": mask_gabungan,
        "mask_awal": mask_kandidat,
        "mask_grabcut": mask_grabcut,
        "mask_komponen": mask_komponen,
        "mask_opening": mask_opening,
        "mask_final": mask_closing,
        "ambang_lab": float(ambang_lab),
    }


def buat_mask_final(organ: str, img_bgr: np.ndarray) -> np.ndarray:
    """Menghasilkan mask segmentasi final sesuai metode organ."""
    if organ == "mata":
        mask_awal = segmentasi_mata_grabcut(img_bgr)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_opening = cv2.morphologyEx(mask_awal, cv2.MORPH_OPEN, kernel, iterations=1)
        return cv2.morphologyEx(mask_opening, cv2.MORPH_CLOSE, kernel, iterations=1)
    if organ == "insang":
        return segmentasi_insang_otomatis(img_bgr)["mask_final"]
    raise ValueError(f"Organ tidak dikenal: {organ}")


def hitung_lbp(gray_img: np.ndarray, P: int = 8, R: int = 1) -> np.ndarray:
    """Menghitung Local Binary Patterns (8-tetangga, radius 1) secara tervektorisasi."""
    h, w = gray_img.shape
    center = gray_img[R : h - R, R : w - R]
    offsets = [
        (-1, -1, 7),
        (-1, 0, 6),
        (-1, 1, 5),
        (0, 1, 4),
        (1, 1, 3),
        (1, 0, 2),
        (1, -1, 1),
        (0, -1, 0),
    ]
    lbp = np.zeros_like(center, dtype=np.uint8)
    for dy, dx, bit in offsets:
        neighbor = gray_img[R + dy : h - R + dy, R + dx : w - R + dx]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    return lbp


def hitung_glcm_masked(gray_roi: np.ndarray, mask_roi: np.ndarray, levels: int = LEVEL_GLCM) -> dict[str, float]:
    """Menghitung 12 fitur GLCM (jarak 1 & 2) hanya pada piksel di dalam mask ROI."""
    gray_q = np.floor(gray_roi.astype(np.float32) * levels / 256.0).astype(np.uint8)
    gray_q = np.clip(gray_q, 0, levels - 1)
    fitur: dict[str, float] = {}
    indeks_i, indeks_j = np.indices((levels, levels))
    selisih = indeks_i - indeks_j

    for jarak in JARAK_GLCM:
        daftar_nilai: dict[str, list[float]] = {
            "contrast": [],
            "dissimilarity": [],
            "homogeneity": [],
            "ASM": [],
            "energy": [],
            "correlation": [],
        }
        tinggi, lebar = gray_q.shape
        for dy_dasar, dx_dasar in ARAH_GLCM:
            dy = dy_dasar * jarak
            dx = dx_dasar * jarak
            y0, y1 = max(0, -dy), min(tinggi, tinggi - dy)
            x0, x1 = max(0, -dx), min(lebar, lebar - dx)
            if y1 <= y0 or x1 <= x0:
                continue

            a = gray_q[y0:y1, x0:x1]
            b = gray_q[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            valid = (mask_roi[y0:y1, x0:x1] > 0) & (mask_roi[y0 + dy : y1 + dy, x0 + dx : x1 + dx] > 0)
            if not np.any(valid):
                continue

            indeks = a[valid].astype(np.int32) * levels + b[valid].astype(np.int32)
            glcm = np.bincount(indeks, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
            glcm = glcm + glcm.T
            jumlah = glcm.sum()
            if jumlah == 0:
                continue

            p = glcm / jumlah
            contrast = np.sum(p * (selisih ** 2))
            dissimilarity = np.sum(p * np.abs(selisih))
            homogeneity = np.sum(p / (1.0 + selisih ** 2))
            asm = np.sum(p ** 2)
            energy = np.sqrt(asm)

            mean_i = np.sum(p * indeks_i)
            mean_j = np.sum(p * indeks_j)
            std_i = np.sqrt(np.sum(p * ((indeks_i - mean_i) ** 2)))
            std_j = np.sqrt(np.sum(p * ((indeks_j - mean_j) ** 2)))
            if std_i > 0 and std_j > 0:
                correlation = np.sum(p * (indeks_i - mean_i) * (indeks_j - mean_j)) / (std_i * std_j)
            else:
                correlation = 0.0

            daftar_nilai["contrast"].append(float(contrast))
            daftar_nilai["dissimilarity"].append(float(dissimilarity))
            daftar_nilai["homogeneity"].append(float(homogeneity))
            daftar_nilai["ASM"].append(float(asm))
            daftar_nilai["energy"].append(float(energy))
            daftar_nilai["correlation"].append(float(correlation))

        for nama, nilai in daftar_nilai.items():
            fitur[f"glcm_{nama}_d{jarak}"] = float(np.mean(nilai)) if nilai else float("nan")
    return fitur


def ekstrak_fitur_satu_citra(img_bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Ekstraksi fitur warna (HSV, Lab, YCrCb), tekstur (GLCM & LBP), dan geometri."""
    mask_biner = np.where(mask > 0, 255, 0).astype(np.uint8)
    jumlah_mask = cv2.countNonZero(mask_biner)
    total_piksel = mask_biner.size
    fallback_mask = jumlah_mask < max(20, int(total_piksel * 0.001))
    if fallback_mask:
        mask_biner = np.full(mask_biner.shape, 255, dtype=np.uint8)
    area = mask_biner > 0

    img_restored = img_bgr.copy()
    gray_temp = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    glare_mask = (gray_temp > 240) & area
    if np.any(glare_mask):
        img_restored = cv2.inpaint(img_bgr, glare_mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)

    hsv = cv2.cvtColor(img_restored, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_restored, cv2.COLOR_BGR2LAB)
    ycrcb = cv2.cvtColor(img_restored, cv2.COLOR_BGR2YCrCb)

    piksel_hsv = hsv[area].astype(np.float32)
    piksel_lab = lab[area].astype(np.float32)
    piksel_ycrcb = ycrcb[area].astype(np.float32)

    hue_rad = piksel_hsv[:, 0] * (2.0 * np.pi / 180.0)
    mean_sin = float(np.mean(np.sin(hue_rad)))
    mean_cos = float(np.mean(np.cos(hue_rad)))
    hue_mean = (np.arctan2(mean_sin, mean_cos) * 180.0 / (2.0 * np.pi)) % 180.0
    konsentrasi_hue = np.sqrt(mean_sin ** 2 + mean_cos ** 2)

    fitur_warna = {
        "hue_mean": float(hue_mean),
        "hue_konsentrasi": float(konsentrasi_hue),
        "s_mean": float(np.mean(piksel_hsv[:, 1])),
        "s_std": float(np.std(piksel_hsv[:, 1])),
        "v_mean": float(np.mean(piksel_hsv[:, 2])),
        "v_std": float(np.std(piksel_hsv[:, 2])),
        "lab_L_mean": float(np.mean(piksel_lab[:, 0])),
        "lab_L_std": float(np.std(piksel_lab[:, 0])),
        "lab_a_mean": float(np.mean(piksel_lab[:, 1])),
        "lab_a_std": float(np.std(piksel_lab[:, 1])),
        "lab_b_mean": float(np.mean(piksel_lab[:, 2])),
        "lab_b_std": float(np.std(piksel_lab[:, 2])),
        "ycrcb_Y_mean": float(np.mean(piksel_ycrcb[:, 0])),
        "ycrcb_Y_std": float(np.std(piksel_ycrcb[:, 0])),
        "ycrcb_Cr_mean": float(np.mean(piksel_ycrcb[:, 1])),
        "ycrcb_Cb_mean": float(np.mean(piksel_ycrcb[:, 2])),
    }

    contours, _ = cv2.findContours(mask_biner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity = 1.0
    eccentricity = 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        area_c = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        if perimeter > 0:
            circularity = (4 * np.pi * area_c) / (perimeter ** 2)
        if len(c) >= 5:
            try:
                _, (MA, ma), _ = cv2.fitEllipse(c)
                a, b = MA / 2.0, ma / 2.0
                if b > 0 and a > b:
                    eccentricity = float(np.sqrt(a ** 2 - b ** 2) / a)
                elif a > 0 and b > a:
                    eccentricity = float(np.sqrt(b ** 2 - a ** 2) / b)
            except cv2.error:
                pass

    fitur_geom = {
        "circularity": float(circularity),
        "eccentricity": float(eccentricity),
    }

    y, x = np.where(area)
    x_min, x_max = int(x.min()), int(x.max())
    y_min, y_max = int(y.min()), int(y.max())
    gray = cv2.cvtColor(img_restored, cv2.COLOR_BGR2GRAY)

    gray_crop = gray[y_min : y_max + 1, x_min : x_max + 1].copy()
    mask_crop = mask_biner[y_min : y_max + 1, x_min : x_max + 1].copy()
    nilai_roi = gray_crop[mask_crop > 0]
    nilai_pengisi = int(np.median(nilai_roi)) if nilai_roi.size else 0
    gray_crop[mask_crop == 0] = nilai_pengisi

    ukuran_roi = CFG.get("ukuran_roi", 128)
    interp = cv2.INTER_AREA if max(gray_crop.shape) > ukuran_roi else cv2.INTER_CUBIC
    gray_roi = cv2.resize(gray_crop, (ukuran_roi, ukuran_roi), interpolation=interp)
    mask_roi = cv2.resize(mask_crop, (ukuran_roi, ukuran_roi), interpolation=cv2.INTER_NEAREST)

    fitur_tekstur = hitung_glcm_masked(gray_roi, mask_roi, levels=LEVEL_GLCM)
    lbp_img = hitung_lbp(gray_roi)
    fitur_tekstur["lbp_mean"] = float(lbp_img.mean())
    fitur_tekstur["lbp_std"] = float(lbp_img.std())

    fitur_audit = {
        "rasio_area_mask_pct": float(jumlah_mask / max(total_piksel, 1) * 100),
        "fallback_mask": int(fallback_mask),
    }

    return {**fitur_warna, **fitur_geom, **fitur_tekstur, **fitur_audit}


def proses_citra_lengkap(img_bgr: np.ndarray, organ: str) -> dict:
    """Menjalankan praproses, segmentasi, overlay, deteksi tepi Canny, dan ekstraksi 32 fitur."""
    langkah = praproses_citra(img_bgr, organ, kembalikan_langkah=True)
    img_prep = langkah["hasil"]
    mask = buat_mask_final(organ, img_prep)
    fitur = ekstrak_fitur_satu_citra(img_prep, mask)

    img_prep_rgb = cv2.cvtColor(img_prep, cv2.COLOR_BGR2RGB)
    overlay = img_prep_rgb.copy()
    area = mask > 0
    overlay[area] = (0.5 * overlay[area] + 0.5 * np.array([16, 185, 129])).astype(np.uint8)

    gray = cv2.cvtColor(img_prep, cv2.COLOR_BGR2GRAY)
    tepi = cv2.Canny(gray, AMBANG_BAWAH_CANNY, AMBANG_ATAS_CANNY)
    tepi_roi = cv2.bitwise_and(tepi, tepi, mask=mask)

    overlay_gabungan = overlay.copy()
    overlay_gabungan[tepi_roi > 0] = [239, 68, 68]

    fitur_vec = np.array([fitur[k] for k in KOLOM_FITUR_MODEL], dtype=np.float64).reshape(1, -1)
    fitur_vec = np.nan_to_num(fitur_vec, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "img_asli_rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        "img_normal_rgb": cv2.cvtColor(langkah["normal"], cv2.COLOR_BGR2RGB),
        "img_clahe_rgb": cv2.cvtColor(langkah["clahe"], cv2.COLOR_BGR2RGB),
        "img_prep_bgr": img_prep,
        "img_prep_rgb": img_prep_rgb,
        "mask": mask,
        "overlay": overlay,
        "tepi_canny": tepi_roi,
        "overlay_gabungan": overlay_gabungan,
        "fitur": fitur,
        "fitur_vec": fitur_vec,
    }
