"""Classical Digital Image Processing pipeline modules."""

from processing.edge_detection import (
    detect_adaptive_threshold,
    detect_canny,
    detect_sobel,
    run_edge_detection,
)
from processing.enhancement import (
    apply_clahe,
    apply_contrast_stretching,
    enhance_image,
)
from processing.evaluation import (
    compute_image_quality_metrics,
    compute_segmentation_metrics,
    evaluate_method_comparisons,
)
from processing.feature_extraction import (
    extract_features_and_classify,
    get_tight_axis_aligned_bbox,
    suppress_duplicate_candidates,
)
from processing.pipeline import PipelineConfig, run_damage_detection_pipeline
from processing.preprocessing import (
    apply_noise_filter,
    preprocess_image,
    resize_image,
    to_grayscale,
)
from processing.segmentation import apply_morphology, segment_candidates

__all__ = [
    "PipelineConfig",
    "run_damage_detection_pipeline",
    "resize_image",
    "to_grayscale",
    "apply_noise_filter",
    "preprocess_image",
    "apply_contrast_stretching",
    "apply_clahe",
    "enhance_image",
    "detect_canny",
    "detect_sobel",
    "detect_adaptive_threshold",
    "run_edge_detection",
    "apply_morphology",
    "segment_candidates",
    "extract_features_and_classify",
    "get_tight_axis_aligned_bbox",
    "suppress_duplicate_candidates",
    "compute_segmentation_metrics",
    "compute_image_quality_metrics",
    "evaluate_method_comparisons",
]
