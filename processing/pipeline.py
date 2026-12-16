"""Unified Digital Image Processing pipeline orchestrating all stages."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from processing.edge_detection import run_edge_detection
from processing.enhancement import enhance_image
from processing.feature_extraction import extract_features_and_classify
from processing.preprocessing import preprocess_image
from processing.segmentation import segment_candidates
from utils.image_utils import draw_detection_overlay


@dataclass
class PipelineConfig:
    """Configurable parameters for the classical DIP road damage pipeline."""

    max_dimension: int = 800
    filter_method: str = "Gaussian"
    filter_kernel_size: int = 5
    gaussian_sigma: float = 1.2

    enhancement_method: str = "CLAHE"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    stretch_low_pct: float = 2.0
    stretch_high_pct: float = 98.0

    edge_method: str = "Combined"
    canny_low: int = 55
    canny_high: int = 150
    canny_auto: bool = False
    sobel_ksize: int = 3
    sobel_threshold: int = 85
    adaptive_block_size: int = 141
    adaptive_c: int = 23

    open_kernel_size: int = 5
    close_kernel_size: int = 9
    open_iterations: int = 1
    close_iterations: int = 1
    fill_holes: bool = True
    max_hole_ratio: float = 0.12
    min_area: int = 220
    max_area_ratio: float = 0.85
    merge_components: bool = True
    merge_gap: int = 24
    merge_angle_tol: float = 32.0

    min_aspect_crack: float = 2.2
    min_pothole_area: float = 550.0
    min_pothole_solidity: float = 0.44
    min_dark_contrast: float = 58.0
    min_relative_contrast: float = 0.30
    max_marking_overlap: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_damage_detection_pipeline(
    image_bgr: np.ndarray,
    config: PipelineConfig | None = None,
) -> dict[str, Any]:
    """
    Execute the complete classical DIP pipeline on an input BGR image
    and return intermediate outputs, candidate features, and exact stage timings.
    """
    cfg = config or PipelineConfig()

    # Contiguous perf_counter checkpoints ensure displayed stage times sum to total
    t0 = time.perf_counter()

    # Stage 1: Preprocessing (Resizing, Grayscale, Noise Filtering)
    prep = preprocess_image(
        image_bgr,
        max_dimension=cfg.max_dimension,
        filter_method=cfg.filter_method,
        kernel_size=cfg.filter_kernel_size,
        sigma=cfg.gaussian_sigma,
    )
    t1 = time.perf_counter()

    # Stage 2: Contrast Enhancement
    enh = enhance_image(
        prep["filtered"],
        method=cfg.enhancement_method,
        clip_limit=cfg.clahe_clip_limit,
        tile_grid_size=cfg.clahe_tile_grid,
        lower_percentile=cfg.stretch_low_pct,
        upper_percentile=cfg.stretch_high_pct,
    )
    t2 = time.perf_counter()

    # Stage 3: Edge Detection & Candidate Map Extraction
    edges = run_edge_detection(
        enh["enhanced"],
        primary_method=cfg.edge_method,
        canny_low=cfg.canny_low,
        canny_high=cfg.canny_high,
        canny_auto=cfg.canny_auto,
        sobel_ksize=cfg.sobel_ksize,
        sobel_threshold=cfg.sobel_threshold,
        adaptive_block_size=cfg.adaptive_block_size,
        adaptive_c=cfg.adaptive_c,
        filtered_gray=prep["filtered"],
        bgr_image=prep["resized_bgr"],
    )
    t3 = time.perf_counter()

    close_first = cfg.edge_method.strip().lower() in ("canny", "sobel")

    # Stage 4: Morphological Processing, Merging & Connected Components
    seg = segment_candidates(
        edges["primary_map"],
        open_kernel_size=cfg.open_kernel_size,
        close_kernel_size=cfg.close_kernel_size,
        open_iterations=cfg.open_iterations,
        close_iterations=cfg.close_iterations,
        min_area=cfg.min_area,
        max_area_ratio=cfg.max_area_ratio,
        close_first=close_first,
        fill_holes=cfg.fill_holes,
        max_hole_ratio=cfg.max_hole_ratio,
        gray_image=prep["gray"],
        merge_components=cfg.merge_components,
        merge_gap=cfg.merge_gap,
        merge_angle_tol=cfg.merge_angle_tol,
    )
    t4 = time.perf_counter()

    is_region_mode = cfg.edge_method.strip().lower() not in ("canny", "sobel")

    # Stage 5: Feature Extraction, False-Positive Filtering & Candidate Classification
    feat = extract_features_and_classify(
        segmented_mask=seg["segmented_mask"],
        edge_map=edges["primary_map"],
        labels=seg["labels"],
        components=seg["components"],
        gray_image=prep["gray"],
        bgr_image=prep["resized_bgr"],
        min_aspect_crack=cfg.min_aspect_crack,
        min_pothole_area=cfg.min_pothole_area,
        min_pothole_solidity=cfg.min_pothole_solidity,
        min_dark_contrast=cfg.min_dark_contrast if is_region_mode else 0.0,
        min_relative_contrast=cfg.min_relative_contrast if is_region_mode else 0.0,
        max_marking_overlap=cfg.max_marking_overlap,
        filter_false_positives=True,
    )
    t5 = time.perf_counter()

    # Stage 6: Visualization Overlay Rendering
    final_mask = feat["filtered_mask"]
    annotated_bgr = draw_detection_overlay(
        prep["resized_bgr"],
        final_mask,
        feat["candidates"],
    )
    t6 = time.perf_counter()

    stage_timings = {
        "preprocessing": round(t1 - t0, 5),
        "enhancement": round(t2 - t1, 5),
        "edge_detection": round(t3 - t2, 5),
        "segmentation": round(t4 - t3, 5),
        "feature_extraction": round(t5 - t4, 5),
        "visualization": round(t6 - t5, 5),
    }
    stage_timings["total"] = round(sum(stage_timings.values()), 5)

    return {
        "config": cfg.to_dict(),
        "original_bgr": image_bgr,
        "resized_bgr": prep["resized_bgr"],
        "gray": prep["gray"],
        "filtered": prep["filtered"],
        "enhanced": enh["enhanced"],
        "clahe_preview": enh["clahe_preview"],
        "stretch_preview": enh["stretch_preview"],
        "edge_map": edges["primary_map"],
        "canny_map": edges["canny_map"],
        "sobel_binary": edges["sobel_binary"],
        "sobel_magnitude": edges["sobel_magnitude"],
        "adaptive_map": edges["adaptive_map"],
        "opened_mask": seg["opened_mask"],
        "closed_mask": seg["closed_mask"],
        "segmented_mask": final_mask,
        "annotated_bgr": annotated_bgr,
        "candidates": feat["candidates"],
        "raw_component_count": seg["raw_component_count"],
        "filtered_out_count": seg["filtered_out_count"] + feat["rejected_count"],
        "was_resized": prep["was_resized"],
        "scale_factor": prep["scale_factor"],
        "original_shape": prep["original_shape"],
        "processed_shape": prep["processed_shape"],
        "contrast_std_before": enh["std_before"],
        "contrast_std_after": enh["std_after"],
        "timings_sec": stage_timings,
    }
