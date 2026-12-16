"""Edge detection, adaptive thresholding, and multi-cue road-surface extraction."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


def detect_canny(
    gray: np.ndarray,
    low_threshold: int = 55,
    high_threshold: int = 150,
    auto_threshold: bool = False,
    sigma: float = 0.33,
) -> np.ndarray:
    """Apply Canny edge detector (with optional median-based automatic thresholds)."""
    if gray is None or gray.size == 0:
        raise ValueError("Input grayscale image is empty.")

    if auto_threshold:
        med = float(np.median(gray))
        low = int(max(0, (1.0 - sigma) * med))
        high = int(min(255, (1.0 + sigma) * med))
        if high <= low:
            high = min(255, low + 40)
    else:
        low = int(low_threshold)
        high = max(int(high_threshold), low + 1)

    return cv2.Canny(gray, low, high)


def detect_sobel(
    gray: np.ndarray,
    ksize: int = 3,
    magnitude_threshold: int = 85,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Sobel horizontal/vertical gradients and return
    (binary_edges_uint8, normalized_gradient_magnitude_uint8).
    """
    if gray is None or gray.size == 0:
        raise ValueError("Input grayscale image is empty.")

    k = max(3, int(ksize))
    if k % 2 == 0:
        k += 1

    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

    max_mag = float(np.max(magnitude))
    if max_mag > 1e-6:
        mag_norm = np.clip((magnitude / max_mag) * 255.0, 0, 255).astype(np.uint8)
    else:
        mag_norm = np.zeros_like(gray, dtype=np.uint8)

    _, binary = cv2.threshold(mag_norm, int(magnitude_threshold), 255, cv2.THRESH_BINARY)
    return binary, mag_norm


def detect_adaptive_threshold(
    gray: np.ndarray,
    block_size: int = 141,
    c_value: int = 23,
    adaptive_method: str = "Gaussian",
) -> np.ndarray:
    """
    Apply inverted adaptive thresholding to extract dark road cracks and potholes
    relative to their local asphalt background.
    """
    if gray is None or gray.size == 0:
        raise ValueError("Input grayscale image is empty.")

    b_size = max(3, int(block_size))
    if b_size % 2 == 0:
        b_size += 1

    method_flag = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if adaptive_method.strip().lower() == "gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    return cv2.adaptiveThreshold(
        gray,
        255,
        method_flag,
        cv2.THRESH_BINARY_INV,
        b_size,
        int(c_value),
    )


def compute_road_marking_mask(bgr_image: np.ndarray) -> np.ndarray:
    """
    Identify painted yellow and linear bright-white road lane markings in HSV space
    while avoiding false hits on bright scattered asphalt mineral grains.
    """
    if bgr_image is None or bgr_image.ndim != 3:
        return np.zeros(bgr_image.shape[:2], dtype=np.uint8)

    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    v_med = float(np.median(hsv[:, :, 2]))

    yellow_mark = (
        (hsv[:, :, 0] >= 12)
        & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] > 65)
        & (hsv[:, :, 2] > 125)
    ).astype(np.uint8) * 255
    yellow_mark = cv2.morphologyEx(yellow_mark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Only keep bright white lines that form connected elongated lane strips
    white_thresh = max(218.0, min(246.0, v_med + 50.0))
    raw_white = ((hsv[:, :, 2] > white_thresh) & (hsv[:, :, 1] < 32)).astype(np.uint8) * 255
    raw_white = cv2.morphologyEx(raw_white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    raw_white = cv2.morphologyEx(raw_white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n_w, l_w, s_w, _ = cv2.connectedComponentsWithStats(raw_white, connectivity=8)
    white_mark = np.zeros_like(raw_white)
    for idx in range(1, n_w):
        if int(s_w[idx, cv2.CC_STAT_AREA]) >= 250:
            ww = int(s_w[idx, cv2.CC_STAT_WIDTH])
            hh = int(s_w[idx, cv2.CC_STAT_HEIGHT])
            if max(ww, hh) / max(1, min(ww, hh)) >= 2.5:
                white_mark[l_w == idx] = 255

    combined = cv2.bitwise_or(yellow_mark, white_mark)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(combined, kernel, iterations=1)


def compute_non_road_mask(bgr_image: np.ndarray) -> np.ndarray:
    """
    Build a composite mask of non-defect / off-road regions using classical color
    and spatial cues: painted road markings, green vegetation, vegetation-connected
    soil shoulders, blue sky, and upper horizon/guardrail bands.
    """
    if bgr_image is None or bgr_image.ndim != 3:
        return np.zeros(bgr_image.shape[:2], dtype=np.uint8)

    h, w = bgr_image.shape[:2]
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    b, g, r = (
        bgr_image[:, :, 0].astype(np.int16),
        bgr_image[:, :, 1].astype(np.int16),
        bgr_image[:, :, 2].astype(np.int16),
    )

    marking_mask = compute_road_marking_mask(bgr_image)

    # Strict green vegetation via Excess Green index + green HSV hue
    exg = 2 * g - r - b
    veg = (
        (exg > 20)
        & (g > r + 5)
        & (g > b + 5)
        & (hsv[:, :, 0] >= 32)
        & (hsv[:, :, 0] <= 95)
        & (hsv[:, :, 1] > 38)
    )
    veg_u8 = cv2.morphologyEx(veg.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    veg_dil = cv2.dilate(veg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))

    # Dry grass / warm soil shoulder connected directly to green vegetation
    soil_warm = (
        (hsv[:, :, 0] >= 8)
        & (hsv[:, :, 0] <= 36)
        & (hsv[:, :, 1] > 38)
        & (hsv[:, :, 2] < 190)
    ).astype(np.uint8) * 255
    soil_warm = cv2.morphologyEx(soil_warm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    shoulder_union = cv2.bitwise_or(veg_dil, soil_warm)
    n_sh, l_sh, s_sh, _ = cv2.connectedComponentsWithStats(shoulder_union, connectivity=8)
    veg_shoulder = veg_dil.copy()
    for idx in range(1, n_sh):
        if int(s_sh[idx, cv2.CC_STAT_AREA]) < int(h * w * 0.35):
            if np.any(veg_u8[l_sh == idx] > 0):
                veg_shoulder[l_sh == idx] = 255
    veg_shoulder = cv2.dilate(veg_shoulder, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    # Blue sky connected to top of image
    raw_sky = ((b - r > 28) & (b - g > 10) & (hsv[:, :, 2] > 160)).astype(np.uint8) * 255
    raw_sky = cv2.morphologyEx(raw_sky, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    sky_mask = np.zeros_like(raw_sky)
    n_s, l_s, s_s, _ = cv2.connectedComponentsWithStats(raw_sky, connectivity=8)
    for idx in range(1, n_s):
        if int(s_s[idx, cv2.CC_STAT_TOP]) <= int(h * 0.10) and int(s_s[idx, cv2.CC_STAT_AREA]) >= 300:
            sky_mask[l_s == idx] = 255

    # Upper horizon / guardrail strip suppression when upper scene contains vegetation/sky
    upper_nonroad = ((veg_u8 > 0) | (sky_mask > 0))[: int(h * 0.25), :]
    horizon_mask = np.zeros((h, w), dtype=np.uint8)
    if float(np.mean(upper_nonroad)) > 0.12:
        nonroad_full = (veg_u8 > 0) | (sky_mask > 0)
        row_frac = np.mean(nonroad_full[: int(h * 0.48), :], axis=1)
        bad_rows = np.where(row_frac > 0.25)[0]
        if len(bad_rows) > 0:
            y_cut = min(int(bad_rows[-1]) + 6, int(h * 0.48))
            horizon_mask[:y_cut, :] = 255
    elif float(np.mean((veg_u8 > 0)[: int(h * 0.18), :])) > 0.04:
        horizon_mask[: int(h * 0.09), :] = 255

    offroad = cv2.bitwise_or(marking_mask, veg_shoulder)
    offroad = cv2.bitwise_or(offroad, sky_mask)
    offroad = cv2.bitwise_or(offroad, horizon_mask)
    return offroad


def detect_combined_candidates(
    enhanced_gray: np.ndarray,
    filtered_gray: np.ndarray | None = None,
    bgr_image: np.ndarray | None = None,
    adaptive_map: np.ndarray | None = None,
    adaptive_block_size: int = 141,
    adaptive_c: int = 23,
) -> np.ndarray:
    """
    Combine local adaptive thresholding with scale-filtered gradient texture energy
    to recover coarse pothole interiors without fattening thin cracks or absorbing
    loose sunlit gravel, while suppressing off-road vegetation, shoulders, and markings.
    """
    ad = (
        adaptive_map.copy()
        if adaptive_map is not None
        else detect_adaptive_threshold(
            enhanced_gray, block_size=adaptive_block_size, c_value=adaptive_c
        )
    )
    src_gray = filtered_gray if filtered_gray is not None else enhanced_gray

    offroad_mask = (
        compute_non_road_mask(bgr_image)
        if (bgr_image is not None and bgr_image.ndim == 3)
        else np.zeros_like(src_gray, dtype=np.uint8)
    )

    # Broad-scale gradient energy captures rough gravel inside recessed potholes
    gx = cv2.Sobel(src_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(src_gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx ** 2 + gy ** 2)
    gblur = cv2.GaussianBlur(gmag, (15, 15), 3.5)
    max_g = float(np.max(gblur))
    gblur_u8 = (
        np.clip((gblur / max_g) * 255.0, 0, 255).astype(np.uint8)
        if max_g > 1e-6
        else np.zeros_like(src_gray, dtype=np.uint8)
    )
    _, g_bin = cv2.threshold(gblur_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Opening at pothole scale removes thin crack halos so cracks stay sharp
    k_broad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    g_broad = cv2.morphologyEx(g_bin, cv2.MORPH_OPEN, k_broad)
    if float(np.percentile(gblur_u8, 99)) < 40.0:
        g_broad = np.zeros_like(src_gray, dtype=np.uint8)

    road_med = (
        float(np.median(src_gray[offroad_mask == 0]))
        if np.any(offroad_mask == 0)
        else float(np.median(src_gray))
    )

    # Only retain broad texture regions that are genuinely dark recessed cavities
    # (rejects sunlit scattered loose gravel on intact road)
    n_g, labels_g, stats_g, _ = cv2.connectedComponentsWithStats(g_broad, connectivity=8)
    g_verified = np.zeros_like(g_broad)
    for idx in range(1, n_g):
        if int(stats_g[idx, cv2.CC_STAT_AREA]) >= 700:
            comp = labels_g == idx
            if (
                float(np.mean(ad[comp] > 0)) >= 0.25
                and (road_med - float(np.mean(src_gray[comp]))) >= 35.0
                and float(np.mean(src_gray[comp] < (road_med - 20.0))) >= 0.60
            ):
                g_verified[comp] = 255

    combined = cv2.bitwise_or(ad, g_verified)
    combined[offroad_mask > 0] = 0
    return combined


def run_edge_detection(
    enhanced_gray: np.ndarray,
    primary_method: str = "Combined",
    canny_low: int = 55,
    canny_high: int = 150,
    canny_auto: bool = False,
    sobel_ksize: int = 3,
    sobel_threshold: int = 85,
    adaptive_block_size: int = 141,
    adaptive_c: int = 23,
    filtered_gray: np.ndarray | None = None,
    bgr_image: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute Canny, Sobel, Adaptive Threshold, and Combined maps for comparison,
    and return the selected primary binary map for downstream segmentation.
    """
    t0 = time.perf_counter()

    canny_map = detect_canny(
        enhanced_gray,
        low_threshold=canny_low,
        high_threshold=canny_high,
        auto_threshold=canny_auto,
    )
    sobel_binary, sobel_magnitude = detect_sobel(
        enhanced_gray,
        ksize=sobel_ksize,
        magnitude_threshold=sobel_threshold,
    )
    adaptive_map = detect_adaptive_threshold(
        enhanced_gray,
        block_size=adaptive_block_size,
        c_value=adaptive_c,
    )

    normalized = primary_method.strip().lower()
    if normalized == "canny":
        primary_map = canny_map
    elif normalized == "sobel":
        primary_map = sobel_binary
    elif normalized in ("adaptive threshold", "adaptive_threshold", "adaptive"):
        primary_map = adaptive_map
    elif normalized in ("combined", "combined (adaptive + texture)", "canny + adaptive"):
        primary_map = detect_combined_candidates(
            enhanced_gray=enhanced_gray,
            filtered_gray=filtered_gray,
            bgr_image=bgr_image,
            adaptive_map=adaptive_map,
            adaptive_block_size=adaptive_block_size,
            adaptive_c=adaptive_c,
        )
    else:
        raise ValueError(
            f"Unsupported edge/candidate method: {primary_method}. "
            "Choose Combined, Adaptive Threshold, Canny, or Sobel."
        )

    elapsed_sec = time.perf_counter() - t0
    return {
        "primary_map": primary_map,
        "canny_map": canny_map,
        "sobel_binary": sobel_binary,
        "sobel_magnitude": sobel_magnitude,
        "adaptive_map": adaptive_map,
        "primary_method": primary_method,
        "elapsed_sec": elapsed_sec,
    }
