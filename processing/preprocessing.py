"""Preprocessing module: resizing, grayscale conversion, and noise filtering."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


def _ensure_odd_kernel(kernel_size: int, minimum: int = 3) -> int:
    k = max(int(kernel_size), minimum)
    return k if k % 2 == 1 else k + 1


def resize_image(
    image_bgr: np.ndarray,
    max_dimension: int = 800,
) -> tuple[np.ndarray, float, bool]:
    """
    Resize an image so its largest side does not exceed max_dimension,
    preserving the original aspect ratio.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty or invalid.")

    height, width = image_bgr.shape[:2]
    largest = max(height, width)
    if max_dimension <= 0 or largest <= max_dimension:
        return image_bgr.copy(), 1.0, False

    scale = max_dimension / float(largest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale, True


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR (or BGRA) image to single-channel 8-bit grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or invalid.")
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_noise_filter(
    gray: np.ndarray,
    method: str = "Gaussian",
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply Gaussian or Median spatial smoothing to suppress pavement texture noise."""
    if gray is None or gray.size == 0:
        raise ValueError("Input grayscale image is empty.")

    k = _ensure_odd_kernel(kernel_size, minimum=3)
    normalized = method.strip().lower()

    if normalized == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), sigmaX=float(sigma))
    if normalized == "median":
        return cv2.medianBlur(gray, k)
    if normalized == "none":
        return gray.copy()

    raise ValueError(f"Unsupported filter method: {method}. Choose Gaussian, Median, or None.")


def preprocess_image(
    image_bgr: np.ndarray,
    max_dimension: int = 800,
    filter_method: str = "Gaussian",
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> dict[str, Any]:
    """Execute resizing, grayscale conversion, and noise filtering with timing."""
    t0 = time.perf_counter()

    original_shape = image_bgr.shape[:2]
    resized_bgr, scale_factor, was_resized = resize_image(image_bgr, max_dimension=max_dimension)
    gray = to_grayscale(resized_bgr)
    filtered = apply_noise_filter(
        gray,
        method=filter_method,
        kernel_size=kernel_size,
        sigma=sigma,
    )

    elapsed_sec = time.perf_counter() - t0
    return {
        "resized_bgr": resized_bgr,
        "gray": gray,
        "filtered": filtered,
        "scale_factor": scale_factor,
        "was_resized": was_resized,
        "original_shape": original_shape,
        "processed_shape": resized_bgr.shape[:2],
        "filter_method": filter_method,
        "elapsed_sec": elapsed_sec,
    }
