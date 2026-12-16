"""Performance evaluation module: IoU, Precision, Recall, F1, PSNR, MSE, SSIM."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from processing.pipeline import PipelineConfig, run_damage_detection_pipeline


def compute_segmentation_metrics(
    predicted_mask: np.ndarray,
    ground_truth_mask: np.ndarray,
) -> dict[str, Any]:
    """
    Compute pixel-level binary segmentation metrics (IoU, Precision, Recall, F1)
    against a manually annotated reference mask.
    """
    if predicted_mask is None or ground_truth_mask is None:
        raise ValueError("Both predicted_mask and ground_truth_mask are required.")

    pred_bin = (predicted_mask > 0).astype(np.uint8)
    gt_gray = (
        cv2.cvtColor(ground_truth_mask, cv2.COLOR_BGR2GRAY)
        if ground_truth_mask.ndim == 3
        else ground_truth_mask
    )

    resized_gt = False
    if gt_gray.shape[:2] != pred_bin.shape[:2]:
        gt_gray = cv2.resize(
            gt_gray,
            (pred_bin.shape[1], pred_bin.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        resized_gt = True

    gt_bin = (gt_gray > 127).astype(np.uint8)

    tp = int(np.sum((pred_bin == 1) & (gt_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (gt_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (gt_bin == 1)))
    tn = int(np.sum((pred_bin == 0) & (gt_bin == 0)))

    union = tp + fp + fn
    iou = tp / float(union) if union > 0 else (1.0 if tp == 0 else 0.0)
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / float(max(1, tp + fp + fn + tn))

    return {
        "iou": round(iou, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "pixel_accuracy": round(accuracy, 4),
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "tn_pixels": tn,
        "gt_resized_to_match": resized_gt,
    }


def compute_image_quality_metrics(
    reference_img: np.ndarray,
    target_img: np.ndarray,
) -> dict[str, float]:
    """
    Compute MSE, PSNR, and SSIM (Wang et al. 2004 Gaussian-window formulation)
    between a suitable reference image and a processed target image.
    """
    if reference_img is None or target_img is None:
        raise ValueError("Both reference_img and target_img are required.")

    ref = (
        cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
        if reference_img.ndim == 3
        else reference_img.copy()
    )
    tgt = (
        cv2.cvtColor(target_img, cv2.COLOR_BGR2GRAY)
        if target_img.ndim == 3
        else target_img.copy()
    )

    if ref.shape[:2] != tgt.shape[:2]:
        ref = cv2.resize(ref, (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_AREA)

    ref_f = ref.astype(np.float64)
    tgt_f = tgt.astype(np.float64)

    mse = float(np.mean((ref_f - tgt_f) ** 2))
    psnr = float("inf") if mse <= 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))

    # Standard SSIM parameters for 8-bit images
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(ref_f, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(tgt_f, (11, 11), 1.5)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(ref_f ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(tgt_f ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(ref_f * tgt_f, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-12)
    ssim_val = float(np.mean(ssim_map))

    return {
        "mse": round(mse, 4),
        "psnr_db": round(psnr, 4) if np.isfinite(psnr) else float("inf"),
        "ssim": round(ssim_val, 4),
    }


def evaluate_method_comparisons(
    image_bgr: np.ndarray,
    base_config: PipelineConfig,
    ground_truth_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """
    Compare combinations of noise filters (Gaussian, Median) and edge/candidate
    extractors (Canny, Sobel, Adaptive Threshold) on the same road image.
    Reports ground-truth IoU/Precision/Recall/F1 only when ground_truth_mask is provided.
    """
    filters = ["Gaussian", "Median"]
    edge_methods = ["Canny", "Sobel", "Adaptive Threshold"]

    rows: list[dict[str, Any]] = []
    for f_method in filters:
        for e_method in edge_methods:
            cfg = replace(base_config, filter_method=f_method, edge_method=e_method)
            res = run_damage_detection_pipeline(image_bgr, cfg)
            seg_mask = res["segmented_mask"]
            fg_pct = (
                float(np.count_nonzero(seg_mask)) / float(max(1, seg_mask.size))
            ) * 100.0

            row: dict[str, Any] = {
                "filter_method": f_method,
                "edge_method": e_method,
                "processing_time_ms": round(res["timings_sec"]["total"] * 1000.0, 2),
                "candidate_count": len(res["candidates"]),
                "foreground_pct": round(fg_pct, 2),
            }

            if ground_truth_mask is not None:
                metrics = compute_segmentation_metrics(seg_mask, ground_truth_mask)
                row.update(
                    {
                        "iou": metrics["iou"],
                        "precision": metrics["precision"],
                        "recall": metrics["recall"],
                        "f1_score": metrics["f1_score"],
                    }
                )
            else:
                row.update(
                    {
                        "iou": None,
                        "precision": None,
                        "recall": None,
                        "f1_score": None,
                    }
                )

            rows.append(row)

    return rows
