"""Unit and integration tests for the classical DIP pipeline and evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import cv2

from processing.edge_detection import run_edge_detection
from processing.enhancement import enhance_image
from processing.evaluation import (
    compute_image_quality_metrics,
    compute_segmentation_metrics,
    evaluate_method_comparisons,
)
from processing.pipeline import PipelineConfig, run_damage_detection_pipeline
from processing.preprocessing import preprocess_image
from processing.segmentation import segment_candidates
from utils.image_utils import load_image_bgr
from utils.sample_generator import generate_sample_dataset


@pytest.fixture(scope="module")
def sample_items() -> dict[str, dict[str, str]]:
    items = generate_sample_dataset(force=False)
    return {item["name"]: item for item in items}


def test_preprocessing_resize_grayscale_and_filters() -> None:
    dummy = np.full((1200, 1600, 3), 128, dtype=np.uint8)
    for filter_name in ("Gaussian", "Median", "None"):
        out = preprocess_image(dummy, max_dimension=800, filter_method=filter_name, kernel_size=5)
        assert out["was_resized"] is True
        assert out["processed_shape"] == (600, 800)
        assert out["gray"].ndim == 2
        assert out["filtered"].shape == (600, 800)


def test_enhancement_methods() -> None:
    rng = np.random.default_rng(0)
    low_contrast = rng.integers(90, 130, size=(200, 200), dtype=np.uint8)
    for method in ("CLAHE", "Contrast Stretching", "Stretch + CLAHE"):
        res = enhance_image(low_contrast, method=method)
        assert res["enhanced"].shape == (200, 200)
        assert res["std_after"] >= res["std_before"]


def test_edge_detection_and_morphology() -> None:
    img = np.full((240, 320), 140, dtype=np.uint8)
    img[50:200, 155:163] = 25  # Dark longitudinal crack
    edges = run_edge_detection(img, primary_method="Adaptive Threshold", adaptive_block_size=51, adaptive_c=15)
    assert edges["canny_map"].shape == img.shape
    assert edges["sobel_binary"].shape == img.shape
    assert edges["adaptive_map"].shape == img.shape

    seg = segment_candidates(edges["primary_map"], min_area=50)
    assert len(seg["components"]) >= 1
    assert np.count_nonzero(seg["segmented_mask"]) > 100


def test_pipeline_on_sample_road_images(sample_items: dict[str, dict[str, str]]) -> None:
    cfg = PipelineConfig()

    # 1. Longitudinal crack
    long_img = load_image_bgr(sample_items["sample_longitudinal_crack.jpg"]["image_path"])
    long_gt = load_image_bgr(sample_items["sample_longitudinal_crack.jpg"]["mask_path"], grayscale=True)
    long_res = run_damage_detection_pipeline(long_img, cfg)
    long_types = [c["defect_type"] for c in long_res["candidates"]]
    assert any("Longitudinal Crack-like" in t for t in long_types)
    assert compute_segmentation_metrics(long_res["segmented_mask"], long_gt)["f1_score"] > 0.65

    # 2. Transverse crack
    trans_img = load_image_bgr(sample_items["sample_transverse_crack.jpg"]["image_path"])
    trans_gt = load_image_bgr(sample_items["sample_transverse_crack.jpg"]["mask_path"], grayscale=True)
    trans_res = run_damage_detection_pipeline(trans_img, cfg)
    trans_types = [c["defect_type"] for c in trans_res["candidates"]]
    assert any("Transverse Crack-like" in t for t in trans_types)
    assert compute_segmentation_metrics(trans_res["segmented_mask"], trans_gt)["f1_score"] > 0.65

    # 3. Pothole
    pot_img = load_image_bgr(sample_items["sample_pothole.jpg"]["image_path"])
    pot_gt = load_image_bgr(sample_items["sample_pothole.jpg"]["mask_path"], grayscale=True)
    pot_res = run_damage_detection_pipeline(pot_img, cfg)
    pot_types = [c["defect_type"] for c in pot_res["candidates"]]
    assert any("Pothole-like" in t for t in pot_types)
    assert compute_segmentation_metrics(pot_res["segmented_mask"], pot_gt)["iou"] > 0.70

    # 4. Mixed damage: verify intensity-guided recovery of the dark pothole interior.
    mixed_img = load_image_bgr(sample_items["sample_mixed_road_damage.jpg"]["image_path"])
    mixed_gt = load_image_bgr(
        sample_items["sample_mixed_road_damage.jpg"]["mask_path"],
        grayscale=True,
    )
    mixed_res = run_damage_detection_pipeline(mixed_img, cfg)
    mixed_metrics = compute_segmentation_metrics(mixed_res["segmented_mask"], mixed_gt)
    assert mixed_metrics["iou"] > 0.80
    assert mixed_metrics["precision"] > 0.80
    assert mixed_metrics["recall"] > 0.90
    assert mixed_metrics["f1_score"] > 0.88


def test_evaluation_metrics_and_method_comparisons(sample_items: dict[str, dict[str, str]]) -> None:
    img = load_image_bgr(sample_items["sample_pothole.jpg"]["image_path"])
    ref = load_image_bgr(sample_items["sample_pothole.jpg"]["ref_path"], grayscale=True)
    gt = load_image_bgr(sample_items["sample_pothole.jpg"]["mask_path"], grayscale=True)

    identical_seg = compute_segmentation_metrics(gt, gt)
    assert identical_seg["iou"] == pytest.approx(1.0)
    assert identical_seg["f1_score"] == pytest.approx(1.0)

    identical_q = compute_image_quality_metrics(ref, ref)
    assert identical_q["mse"] == pytest.approx(0.0)
    assert identical_q["ssim"] == pytest.approx(1.0)

    comp_no_gt = evaluate_method_comparisons(img, PipelineConfig(), ground_truth_mask=None)
    assert len(comp_no_gt) == 6
    assert all(row["iou"] is None for row in comp_no_gt)

    comp_with_gt = evaluate_method_comparisons(img, PipelineConfig(), ground_truth_mask=gt)
    assert len(comp_with_gt) == 6
    assert all(0.0 <= row["iou"] <= 1.0 for row in comp_with_gt)


def test_pipeline_timing_stages_sum_to_total(sample_items: dict[str, dict[str, str]]) -> None:
    img = load_image_bgr(sample_items["sample_mixed_road_damage.jpg"]["image_path"])
    res = run_damage_detection_pipeline(img, PipelineConfig())
    timings = res["timings_sec"]
    assert "visualization" in timings
    stage_sum = sum(v for k, v in timings.items() if k != "total")
    assert timings["total"] == pytest.approx(stage_sum, abs=1e-5)


def test_wide_pothole_classification_and_marking_suppression() -> None:
    from processing.feature_extraction import classify_candidate_region

    # Wide pothole with aspect ratio > 2.2 should not be misclassified as a thin crack
    label = classify_candidate_region(
        area=35000.0,
        aspect_ratio=3.22,
        circularity=0.12,
        solidity=0.45,
        orientation_deg=4.0,
        bbox_w=619,
        bbox_h=192,
    )
    assert label == "Pothole-like Candidate"

    # Road image with a bright yellow marking and low-contrast shadow patch + real dark pothole
    road = np.full((360, 480, 3), 155, dtype=np.uint8)
    # Yellow painted lane line on right (BGR)
    road[:, 400:425] = (30, 210, 235)
    # Faint low-contrast shadow patch on top-left (delta = 18 intensity units)
    road[20:90, 20:100] = 137
    # Real dark pothole cavity in center
    import cv2

    cv2.ellipse(road, (220, 200), (65, 45), 0, 0, 360, (35, 35, 35), -1)

    res = run_damage_detection_pipeline(road, PipelineConfig())
    types = [c["defect_type"] for c in res["candidates"]]
    assert len(res["candidates"]) == 1
    assert types == ["Pothole-like Candidate"]
    assert 0.25 <= res["candidates"][0]["confidence"] <= 0.98


def test_vegetation_suppression_and_diagonal_crack_merging() -> None:
    import cv2

    # Asphalt road with green vegetation shoulder on upper-left and a broken diagonal crack
    road = np.full((420, 560, 3), 155, dtype=np.uint8)
    # Green vegetation patch (BGR) on upper-left shoulder
    road[0:95, 0:180] = (35, 130, 45)
    # Broken diagonal crack split by a 14-pixel gap along the same 40-deg line
    cv2.line(road, (160, 360), (260, 275), (30, 30, 30), 6)
    cv2.line(road, (271, 265), (370, 180), (30, 30, 30), 6)

    res = run_damage_detection_pipeline(road, PipelineConfig())
    assert len(res["candidates"]) == 1
    cand = res["candidates"][0]
    assert cand["defect_type"] == "Irregular Crack-like Candidate"
    assert cand["use_rotated_box"] is True


def test_skeleton_pca_orientation_distinguishes_diagonal_cracks() -> None:
    from processing.feature_extraction import classify_candidate_region

    # Diagonal crack whose axis-aligned bbox is square (ar=1.0), yet PCA/skeleton elongation is high
    lbl = classify_candidate_region(
        area=900.0,
        aspect_ratio=1.05,
        circularity=0.14,
        solidity=0.35,
        orientation_deg=44.0,
        bbox_w=120,
        bbox_h=115,
        pca_elongation=8.5,
        skeleton_elongation=9.2,
        skeleton_orientation_deg=44.0,
        rot_width=14.0,
        rot_length=155.0,
    )
    assert lbl == "Irregular Crack-like Candidate"


def test_overlay_labels_without_question_marks(sample_items: dict[str, dict[str, str]]) -> None:
    from utils.image_utils import draw_detection_overlay

    img = load_image_bgr(sample_items["sample_pothole.jpg"]["image_path"])
    res = run_damage_detection_pipeline(img, PipelineConfig())
    assert res["candidates"]
    for cand in res["candidates"]:
        assert "?" not in cand["defect_type"]
        assert "confidence" in cand
        assert 0.0 < cand["confidence"] <= 1.0

    # Ensure overlay rendering executes cleanly with no question marks in label logic
    vis = draw_detection_overlay(res["resized_bgr"], res["segmented_mask"], res["candidates"])
    assert vis.shape == res["resized_bgr"].shape


def test_candidate_nms_suppresses_heavy_overlap_and_containment() -> None:
    from processing.feature_extraction import suppress_duplicate_candidates

    duplicate_mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(duplicate_mask, (20, 20), (59, 59), 255, -1)

    broad_mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(broad_mask, (10, 10), (89, 89), 255, -1)

    contained_mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(contained_mask, (30, 30), (49, 49), 255, -1)

    duplicate = [
        {
            "candidate_id": 1,
            "defect_type": "Pothole-like Candidate",
            "confidence": 0.90,
            "area": 1600.0,
            "bbox_x": 20,
            "bbox_y": 20,
            "bbox_w": 40,
            "bbox_h": 40,
            "_mask_x": 0,
            "_mask_y": 0,
            "_mask_crop": duplicate_mask,
        },
        {
            "candidate_id": 2,
            "defect_type": "Irregular Crack-like Candidate",
            "confidence": 0.65,
            "area": 1450.0,
            "bbox_x": 22,
            "bbox_y": 22,
            "bbox_w": 36,
            "bbox_h": 36,
            "_mask_x": 0,
            "_mask_y": 0,
            "_mask_crop": duplicate_mask,
        },
        {
            "candidate_id": 3,
            "defect_type": "Pothole-like Candidate",
            "confidence": 0.55,
            "area": 400.0,
            "bbox_x": 30,
            "bbox_y": 30,
            "bbox_w": 20,
            "bbox_h": 20,
            "_mask_x": 0,
            "_mask_y": 0,
            "_mask_crop": contained_mask,
        },
        {
            "candidate_id": 4,
            "defect_type": "Pothole-like Candidate",
            "confidence": 0.80,
            "area": 6400.0,
            "bbox_x": 10,
            "bbox_y": 10,
            "bbox_w": 80,
            "bbox_h": 80,
            "_mask_x": 0,
            "_mask_y": 0,
            "_mask_crop": broad_mask,
        },
    ]

    kept = suppress_duplicate_candidates(duplicate)
    assert len(kept) == 1
    assert kept[0]["defect_type"] == "Pothole-like Candidate"
    assert all("_mask_crop" not in candidate for candidate in kept)


def test_candidate_nms_preserves_separate_nearby_defects() -> None:
    from processing.feature_extraction import suppress_duplicate_candidates

    candidates = []
    for idx, x in enumerate((10, 70), start=1):
        mask = np.zeros((80, 140), dtype=np.uint8)
        cv2.rectangle(mask, (x, 20), (x + 25, 60), 255, -1)
        candidates.append(
            {
                "candidate_id": idx,
                "defect_type": "Irregular Crack-like Candidate",
                "confidence": 0.75,
                "area": 1000.0,
                "bbox_x": x,
                "bbox_y": 20,
                "bbox_w": 26,
                "bbox_h": 41,
                "_mask_x": 0,
                "_mask_y": 0,
                "_mask_crop": mask,
            }
        )

    from processing.feature_extraction import suppress_duplicate_candidates
    kept = suppress_duplicate_candidates(candidates)
    assert len(kept) == 2


def test_tight_bounding_box_excludes_surrounding_blank_region() -> None:
    from processing.feature_extraction import get_tight_axis_aligned_bbox

    component_mask = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(component_mask, (25, 30), (84, 69), 255, -1)

    bx, by, bw, bh = get_tight_axis_aligned_bbox(
        component_mask,
        origin_x=100,
        origin_y=200,
    )
    assert (bx, by, bw, bh) == (125, 230, 60, 40)


def test_thin_crack_is_preserved_by_close_first_opening() -> None:
    mask = np.zeros((260, 320), dtype=np.uint8)
    cv2.line(mask, (20, 220), (300, 40), 255, 2)

    seg = segment_candidates(
        mask,
        open_kernel_size=5,
        close_kernel_size=9,
        min_area=50,
        close_first=True,
        fill_holes=False,
        merge_components=False,
    )

    assert np.count_nonzero(seg["segmented_mask"]) >= 300
    assert len(seg["components"]) >= 1
    assert max(component["bbox_w"] for component in seg["components"]) > 200


def test_small_compact_asphalt_variation_is_filtered() -> None:
    mask = np.zeros((240, 320), dtype=np.uint8)
    cv2.rectangle(mask, (30, 30), (49, 49), 255, -1)
    cv2.rectangle(mask, (230, 170), (249, 189), 255, -1)
    cv2.line(mask, (90, 190), (220, 60), 255, 3)

    gray = np.full((240, 320), 140, dtype=np.uint8)
    seg = segment_candidates(
        mask,
        open_kernel_size=3,
        close_kernel_size=3,
        min_area=50,
        close_first=False,
        fill_holes=False,
        merge_components=False,
        gray_image=gray,
    )

    assert len(seg["components"]) == 1
    assert seg["filtered_out_count"] >= 2
    assert seg["components"][0]["bbox_w"] > 100


def test_fragmented_collinear_damage_regions_are_merged() -> None:
    mask = np.zeros((180, 260), dtype=np.uint8)
    cv2.line(mask, (20, 150), (115, 70), 255, 5)
    cv2.line(mask, (128, 59), (220, 10), 255, 5)

    seg = segment_candidates(
        mask,
        open_kernel_size=1,
        close_kernel_size=1,
        min_area=50,
        close_first=True,
        fill_holes=False,
        merge_components=True,
        merge_gap=24,
        merge_angle_tol=32,
    )

    assert len(seg["components"]) == 1
    assert seg["components"][0]["bbox_w"] >= 180


def test_bright_bounded_hole_is_not_filled_as_damage() -> None:
    import processing.segmentation as seg_module

    mask = np.ones((180, 220), dtype=np.uint8) * 255
    cv2.rectangle(mask, (65, 55), (84, 74), 0, -1)

    gray = np.full((180, 220), 140, dtype=np.uint8)
    gray[55:75, 65:85] = 155

    filled = seg_module.fill_bounded_holes(
        mask,
        max_hole_ratio=0.12,
        gray_image=gray,
    )

    assert np.count_nonzero(filled[55:75, 65:85] == 0) == 400


def test_candidate_with_box_mostly_outside_road_is_rejected() -> None:
    from processing.feature_extraction import extract_features_and_classify

    image = np.full((120, 180, 3), 145, dtype=np.uint8)
    image[:55] = (210, 170, 110)
    mask = np.zeros((120, 180), dtype=np.uint8)
    cv2.rectangle(mask, (20, 72), (160, 82), 255, -1)
    cv2.line(mask, (20, 25), (20, 82), 255, 3)

    result = extract_features_and_classify(
        segmented_mask=mask,
        edge_map=cv2.dilate(mask, np.ones((3, 3), np.uint8)),
        gray_image=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        bgr_image=image,
        min_dark_contrast=0.0,
    )

    assert result["candidates"] == []


def test_large_candidate_spanning_two_image_edges_is_rejected() -> None:
    from processing.feature_extraction import extract_features_and_classify

    image = np.full((240, 240, 3), 145, dtype=np.uint8)
    mask = np.zeros((240, 240), dtype=np.uint8)
    cv2.rectangle(mask, (0, 60), (179, 239), 255, -1)

    result = extract_features_and_classify(
        segmented_mask=mask,
        edge_map=mask.copy(),
        gray_image=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        bgr_image=image,
        min_dark_contrast=0.0,
    )

    assert result["candidates"] == []
