"""Image enhancement module: Contrast Stretching and CLAHE."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


def apply_contrast_stretching(
    gray: np.ndarray,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
) -> np.ndarray:
    """
    Apply percentile-based linear contrast stretching to expand dynamic range
    and highlight darker crack/pothole intensities against asphalt.
    """
    if gray is None or gray.size == 0:
        raise ValueError("Input grayscale image is empty.")

    low_val = float(np.percentile(gray, lower_percentile))
    high_val = float(np.percentile(gray, upper_percentile))

    if high_val <= low_val + 1e-6:
        return gray.copy()

    stretched = (gray.astype(np.float32) - low_val) * (255.0 / (high_val - low_val))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: int = 8,
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    if gray is None or gray.size == 0:
        raise ValueError("Input grayscale image is empty.")

    grid = max(2, int(tile_grid_size))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(grid, grid))
    return clahe.apply(gray)


def enhance_image(
    gray: np.ndarray,
    method: str = "CLAHE",
    clip_limit: float = 2.5,
    tile_grid_size: int = 8,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
) -> dict[str, Any]:
    """
    Enhance grayscale road surface contrast and return comparison previews.
    Supported methods: 'CLAHE', 'Contrast Stretching', 'Stretch + CLAHE', 'None'.
    """
    t0 = time.perf_counter()

    clahe_preview = apply_clahe(gray, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    stretch_preview = apply_contrast_stretching(
        gray,
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
    )

    normalized = method.strip().lower()
    if normalized == "clahe":
        enhanced = clahe_preview
    elif normalized in ("contrast stretching", "contrast_stretching", "stretch"):
        enhanced = stretch_preview
    elif normalized in ("stretch + clahe", "both"):
        enhanced = apply_clahe(stretch_preview, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    elif normalized == "none":
        enhanced = gray.copy()
    else:
        raise ValueError(f"Unsupported enhancement method: {method}")

    elapsed_sec = time.perf_counter() - t0
    return {
        "enhanced": enhanced,
        "clahe_preview": clahe_preview,
        "stretch_preview": stretch_preview,
        "method": method,
        "std_before": float(np.std(gray)),
        "std_after": float(np.std(enhanced)),
        "elapsed_sec": elapsed_sec,
    }
