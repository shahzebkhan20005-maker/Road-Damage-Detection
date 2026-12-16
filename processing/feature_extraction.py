"""Feature extraction, PCA/skeleton analysis, false-positive filtering, and classification."""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from processing.edge_detection import compute_non_road_mask


def _zhang_suen_thin(binary_mask: np.ndarray, max_iters: int = 60) -> np.ndarray:
    """
    Perform 1-pixel Zhang-Suen morphological thinning in pure NumPy to obtain
    the medial skeleton of crack and defect regions.
    """
    img = (binary_mask > 0).astype(np.uint8)
    if np.count_nonzero(img) == 0:
        return np.zeros_like(binary_mask, dtype=np.uint8)

    p = np.pad(img, 1, mode="constant", constant_values=0)
    changed = True
    iters = 0
    while changed and iters < max_iters:
        changed = False
        iters += 1
        for step in (0, 1):
            p2 = p[:-2, 1:-1]
            p3 = p[:-2, 2:]
            p4 = p[1:-1, 2:]
            p5 = p[2:, 2:]
            p6 = p[2:, 1:-1]
            p7 = p[2:, :-2]
            p8 = p[1:-1, :-2]
            p9 = p[:-2, :-2]
            center = p[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1))
                + ((p4 == 0) & (p5 == 1))
                + ((p5 == 0) & (p6 == 1))
                + ((p6 == 0) & (p7 == 1))
                + ((p7 == 0) & (p8 == 1))
                + ((p8 == 0) & (p9 == 1))
                + ((p9 == 0) & (p2 == 1))
            )
            if step == 0:
                cond = (
                    (center == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p6) == 0)
                    & ((p4 * p6 * p8) == 0)
                )
            else:
                cond = (
                    (center == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p8) == 0)
                    & ((p2 * p6 * p8) == 0)
                )
            if np.any(cond):
                p[1:-1, 1:-1][cond] = 0
                changed = True

    return (p[1:-1, 1:-1] * 255).astype(np.uint8)


def _compute_pca_shape(binary_mask: np.ndarray) -> tuple[float, float]:
    """
    Compute 2D PCA orientation angle in [0, 90] degrees (0=horizontal, 90=vertical)
    and rotation-invariant PCA elongation sqrt(lambda_1 / lambda_2).
    """
    ys, xs = np.nonzero(binary_mask)
    if len(xs) < 3:
        h, w = binary_mask.shape[:2]
        return (90.0 if h >= w else 0.0), float(max(w, h)) / float(max(1, min(w, h)))

    coords = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    centered = coords - np.mean(coords, axis=0)
    cov = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx_max = int(np.argmax(eigenvalues))
    principal = eigenvectors[:, idx_max]
    angle_deg = math.degrees(math.atan2(abs(float(principal[1])), abs(float(principal[0]))))
    l_max = max(float(eigenvalues[idx_max]), 1e-3)
    l_min = max(float(eigenvalues[1 - idx_max]), 1e-3)
    elongation = math.sqrt(l_max / l_min)
    return angle_deg, elongation


def _compute_skeleton_metrics(component_mask: np.ndarray) -> dict[str, Any]:
    """Extract skeleton length, branch junctions, skeleton PCA orientation and elongation."""
    skel = _zhang_suen_thin(component_mask)
    sk_bin = (skel > 0).astype(np.uint8)
    skel_len = int(np.count_nonzero(sk_bin))

    if skel_len >= 8:
        skel_angle, skel_elongation = _compute_pca_shape(sk_bin)
    else:
        skel_angle, skel_elongation = _compute_pca_shape(component_mask)

    nb = cv2.filter2D(sk_bin, cv2.CV_16S, np.ones((3, 3), np.int16)) - sk_bin
    junc_mask = ((sk_bin > 0) & (nb >= 3)).astype(np.uint8) * 255
    n_j, _, _, _ = cv2.connectedComponentsWithStats(junc_mask, connectivity=8)
    junction_count = max(0, n_j - 1)

    return {
        "skeleton_length": skel_len,
        "skeleton_orientation_deg": skel_angle,
        "skeleton_elongation": skel_elongation,
        "junction_count": junction_count,
    }


def _compute_confidence_score(
    dark_contrast: float,
    mean_contrast: float,
    boundary_gradient: float,
    solidity: float,
    pca_elongation: float,
    defect_type: str,
    non_road_overlap: float,
) -> float:
    """
    Compute a normalized heuristic confidence score in [0.0, 1.0] based on
    darkness contrast, perimeter gradient sharpness, geometric clarity, and surface cleanliness.
    """
    contrast_score = min(1.0, max(0.0, (dark_contrast - 30.0) / 80.0) * 0.6 + max(0.0, mean_contrast / 70.0) * 0.4)
    edge_score = min(1.0, max(0.0, boundary_gradient / 160.0))

    if "Pothole" in defect_type:
        shape_score = min(1.0, solidity * 0.75 + (1.0 / max(1.0, pca_elongation)) * 0.4)
    elif "Crack" in defect_type:
        shape_score = min(1.0, max(0.25, (pca_elongation - 1.5) / 4.5))
    else:
        shape_score = 0.45

    clean_score = max(0.0, 1.0 - non_road_overlap * 2.0)
    raw = 0.35 * contrast_score + 0.25 * edge_score + 0.25 * shape_score + 0.15 * clean_score
    return round(min(0.98, max(0.25, raw)), 2)


def get_tight_axis_aligned_bbox(
    component_mask: np.ndarray,
    origin_x: int = 0,
    origin_y: int = 0,
) -> tuple[int, int, int, int]:
    """Return a contour-tight axis-aligned box for a component mask."""
    if component_mask is None or component_mask.size == 0:
        return (int(origin_x), int(origin_y), 0, 0)

    binary = (component_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return (int(origin_x), int(origin_y), 0, 0)

    largest = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(largest)
    return (
        int(origin_x + bx),
        int(origin_y + by),
        max(1, int(bw)),
        max(1, int(bh)),
    )


def _box_geometry(
    candidate: dict[str, Any],
) -> tuple[int, int, int, int]:
    return (
        int(candidate.get("bbox_x", 0)),
        int(candidate.get("bbox_y", 0)),
        max(0, int(candidate.get("bbox_w", 0))),
        max(0, int(candidate.get("bbox_h", 0))),
    )


def _box_overlap_metrics(
    a: dict[str, Any],
    b: dict[str, Any],
) -> tuple[float, float]:
    ax, ay, aw, ah = _box_geometry(a)
    bx, by, bw, bh = _box_geometry(b)

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix = max(0, min(ax2, bx2) - max(ax, bx))
    iy = max(0, min(ay2, by2) - max(ay, by))
    intersection = ix * iy
    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - intersection
    iou = intersection / float(union) if union > 0 else 0.0
    smaller = min(area_a, area_b)
    containment = intersection / float(smaller) if smaller > 0 else 0.0
    return iou, containment


def _candidate_mask_overlap(
    a: dict[str, Any],
    b: dict[str, Any],
) -> tuple[float, float]:
    mask_a = a.get("_mask_crop")
    mask_b = b.get("_mask_crop")
    if mask_a is None or mask_b is None:
        return 0.0, 0.0

    mask_a = (np.asarray(mask_a) > 0).astype(np.uint8)
    mask_b = (np.asarray(mask_b) > 0).astype(np.uint8)
    ax = int(a.get("_mask_x", a["bbox_x"]))
    ay = int(a.get("_mask_y", a["bbox_y"]))
    bx = int(b.get("_mask_x", b["bbox_x"]))
    by = int(b.get("_mask_y", b["bbox_y"]))

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + mask_a.shape[1], bx + mask_b.shape[1])
    iy2 = min(ay + mask_a.shape[0], by + mask_b.shape[0])

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0

    a_y1 = iy1 - ay
    a_y2 = iy2 - ay
    a_x1 = ix1 - ax
    a_x2 = ix2 - ax
    b_y1 = iy1 - by
    b_y2 = iy2 - by
    b_x1 = ix1 - bx
    b_x2 = ix2 - bx

    intersection_mask = (
        mask_a[a_y1:a_y2, a_x1:a_x2] > 0
    ) & (
        mask_b[b_y1:b_y2, b_x1:b_x2] > 0
    )
    intersection = int(np.count_nonzero(intersection_mask))
    area_a = int(np.count_nonzero(mask_a))
    area_b = int(np.count_nonzero(mask_b))
    union = area_a + area_b - intersection
    iou = intersection / float(union) if union > 0 else 0.0
    smaller = min(area_a, area_b)
    containment = intersection / float(smaller) if smaller > 0 else 0.0
    return iou, containment


def suppress_duplicate_candidates(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply conservative candidate-level NMS without merging separate nearby defects."""
    if len(candidates) < 2:
        return [
            {key: value for key, value in candidate.items() if not key.startswith("_")}
            for candidate in candidates
        ]

    ranked = sorted(
        candidates,
        key=lambda candidate: (
            float(candidate.get("confidence", 0.0)),
            float(candidate.get("area", 0.0)),
        ),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []

    for candidate in ranked:
        duplicate = False
        for accepted in kept:
            box_iou, box_containment = _box_overlap_metrics(candidate, accepted)
            mask_iou, mask_containment = _candidate_mask_overlap(candidate, accepted)

            heavily_overlapping = box_iou >= 0.25 or mask_iou >= 0.20
            heavily_contained = (
                box_containment >= 0.70
                and mask_containment >= 0.60
            )

            if heavily_overlapping or heavily_contained:
                duplicate = True
                break

        if not duplicate:
            kept.append(candidate)

    return [
        {key: value for key, value in candidate.items() if not key.startswith("_")}
        for candidate in kept
    ]


def classify_candidate_region(
    area: float,
    aspect_ratio: float,
    circularity: float,
    solidity: float,
    orientation_deg: float,
    bbox_w: int = 0,
    bbox_h: int = 0,
    pca_elongation: float | None = None,
    skeleton_elongation: float | None = None,
    skeleton_orientation_deg: float | None = None,
    junction_count: int = 0,
    rot_width: float | None = None,
    rot_length: float | None = None,
    mean_contrast: float | None = None,
    dark_core_ratio: float | None = None,
    image_area: float = 0.0,
    min_aspect_crack: float = 2.2,
    min_pothole_area: float = 550.0,
    min_pothole_solidity: float = 0.44,
) -> str:
    """
    Classify a candidate region using PCA + skeleton orientation, rotated bounding
    geometry, solidity, and cavity intensity cues (no bbox width/height alone).
    """
    angle = skeleton_orientation_deg if skeleton_orientation_deg is not None else orientation_deg
    p_elong = pca_elongation if pca_elongation is not None else aspect_ratio
    s_elong = skeleton_elongation if skeleton_elongation is not None else p_elong

    r_len = rot_length if rot_length is not None else float(max(1, bbox_w, bbox_h))
    r_wid = rot_width if rot_width is not None else float(max(1, min(bbox_w, bbox_h) if (bbox_w > 0 and bbox_h > 0) else 1))
    rot_ar = r_len / max(1.0, r_wid)
    rot_extent = area / max(1.0, r_len * r_wid)

    # Alligator / dense crack network spanning large portion of road
    if image_area > 0 and area >= 0.38 * image_area and solidity < 0.70:
        return "Irregular Crack-like Candidate"

    m_con = mean_contrast if mean_contrast is not None else 45.0
    d_core = dark_core_ratio if dark_core_ratio is not None else 0.65

    # Pothole cavity requires substantial oriented minor width, thickness, solidity & recessed darkness
    effective_thickness = area / max(1.0, r_len)
    if (
        area >= 2200.0
        and r_wid >= 45.0
        and effective_thickness >= 28.0
        and p_elong < 3.4
        and solidity >= min_pothole_solidity
        and rot_extent >= 0.28
        and m_con >= 36.0
        and d_core >= 0.55
    ):
        return "Pothole-like Candidate"

    is_elongated = (
        s_elong >= 4.0
        or p_elong >= min_aspect_crack
        or rot_ar >= min_aspect_crack
        or circularity < 0.20
    )

    if is_elongated:
        if s_elong < 3.2 and junction_count >= 4:
            return "Irregular Crack-like Candidate"
        if angle >= 60.0:
            return "Longitudinal Crack-like Candidate"
        if angle <= 22.0:
            return "Transverse Crack-like Candidate"
        return "Irregular Crack-like Candidate"

    if (
        area >= min_pothole_area
        and r_wid >= 30.0
        and solidity >= max(min_pothole_solidity, 0.48)
        and rot_extent >= 0.42
        and m_con >= 36.0
    ):
        return "Pothole-like Candidate"

    if angle >= 60.0:
        return "Longitudinal Crack-like Candidate"
    if angle <= 22.0:
        return "Transverse Crack-like Candidate"
    return "Irregular Crack-like Candidate"


def extract_features_and_classify(
    segmented_mask: np.ndarray,
    edge_map: np.ndarray,
    labels: np.ndarray | None = None,
    components: list[dict[str, Any]] | None = None,
    gray_image: np.ndarray | None = None,
    bgr_image: np.ndarray | None = None,
    min_aspect_crack: float = 2.2,
    min_pothole_area: float = 550.0,
    min_pothole_solidity: float = 0.44,
    min_dark_contrast: float = 58.0,
    min_relative_contrast: float = 0.30,
    max_marking_overlap: float = 0.25,
    filter_false_positives: bool = True,
) -> dict[str, Any]:
    """
    Extract geometric, PCA/skeleton, gradient, intensity-contrast, and off-road features,
    reject false positives (gravel, shadows, vegetation, shoulders, markings), and classify
    retained candidate defects with confidence scores.
    """
    t0 = time.perf_counter()

    if labels is None or components is None:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            segmented_mask, connectivity=8
        )
        components = []
        for idx in range(1, num_labels):
            components.append(
                {
                    "label_id": idx,
                    "area": int(stats[idx, cv2.CC_STAT_AREA]),
                    "bbox_x": int(stats[idx, cv2.CC_STAT_LEFT]),
                    "bbox_y": int(stats[idx, cv2.CC_STAT_TOP]),
                    "bbox_w": int(stats[idx, cv2.CC_STAT_WIDTH]),
                    "bbox_h": int(stats[idx, cv2.CC_STAT_HEIGHT]),
                    "centroid_x": float(centroids[idx][0]),
                    "centroid_y": float(centroids[idx][1]),
                }
            )

    img_h, img_w = segmented_mask.shape[:2]
    total_img_area = float(img_h * img_w)

    non_road_mask = compute_non_road_mask(bgr_image) if bgr_image is not None else None
    road_median = (
        float(np.median(gray_image[non_road_mask == 0]))
        if (gray_image is not None and non_road_mask is not None and np.any(non_road_mask == 0))
        else (float(np.median(gray_image)) if gray_image is not None else 128.0)
    )

    grad_mag: np.ndarray | None = None
    blackhat_map: np.ndarray | None = None
    if gray_image is not None:
        gx = cv2.Sobel(gray_image, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_image, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        bh_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39))
        blackhat_map = cv2.morphologyEx(gray_image, cv2.MORPH_BLACKHAT, bh_k)

    filtered_mask = np.zeros_like(segmented_mask, dtype=np.uint8)
    candidates: list[dict[str, Any]] = []
    rejected_count = 0

    for comp in components:
        label_id = int(comp["label_id"])
        x = int(comp["bbox_x"])
        y = int(comp["bbox_y"])
        w = max(1, int(comp["bbox_w"]))
        h = max(1, int(comp["bbox_h"]))

        roi_labels = labels[y : y + h, x : x + w]
        comp_bool = roi_labels == label_id
        comp_mask = comp_bool.astype(np.uint8) * 255

        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            rejected_count += 1
            continue

        largest_contour = max(contours, key=cv2.contourArea)
        area = float(comp["area"])
        perimeter = float(sum(cv2.arcLength(c, True) for c in contours))

        hull = cv2.convexHull(largest_contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = min(1.0, area / hull_area) if hull_area > 1e-6 else 0.0

        circularity = (
            min(1.0, (4.0 * math.pi * area) / (perimeter ** 2))
            if perimeter > 1e-6
            else 0.0
        )
        aspect_ratio = max(w, h) / float(min(w, h))
        extent = area / float(w * h)

        # Rotated minimum-area rectangle & PCA + skeleton direction analysis
        rect = cv2.minAreaRect(largest_contour)
        (_, _), (rw, rh), _ = rect
        rot_width = float(min(rw, rh))
        rot_length = float(max(rw, rh))
        rot_ar = rot_length / max(1.0, rot_width)

        pca_angle, pca_elongation = _compute_pca_shape(comp_mask)
        skel_info = _compute_skeleton_metrics(comp_mask)

        # Edge density measured inside a 2-pixel padded bounding box ROI
        pad = 2
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(img_w, x + w + pad)
        y1 = min(img_h, y + h + pad)
        edge_roi = edge_map[y0:y1, x0:x1]
        edge_density = float(np.count_nonzero(edge_roi)) / float(max(1, edge_roi.size))

        # Intensity contrast, texture, boundary sharpness & off-road overlap
        dark_contrast = 0.0
        relative_contrast = 0.0
        mean_contrast = 0.0
        dark_core_ratio = 0.0
        bright_fraction = 0.0
        mean_intensity = 0.0
        texture_std = 0.0
        boundary_gradient = 0.0
        bh_p90 = 100.0
        non_road_overlap = 0.0

        if gray_image is not None:
            ring_pad = 12
            rx0 = max(0, x - ring_pad)
            ry0 = max(0, y - ring_pad)
            rx1 = min(img_w, x + w + ring_pad)
            ry1 = min(img_h, y + h + ring_pad)
            ring_gray = gray_image[ry0:ry1, rx0:rx1]
            ring_bg_mask = labels[ry0:ry1, rx0:rx1] == 0
            if np.any(ring_bg_mask):
                ring_vals = ring_gray[ring_bg_mask]
                bg_p50 = float(np.median(ring_vals))
                bg_p75 = float(np.percentile(ring_vals, 75))
            else:
                bg_p50 = road_median
                bg_p75 = road_median

            comp_pixels = gray_image[y : y + h, x : x + w][comp_bool]
            if comp_pixels.size > 0:
                mean_intensity = float(np.mean(comp_pixels))
                texture_std = float(np.std(comp_pixels))
                comp_p25 = float(np.percentile(comp_pixels, 25))
                dark_contrast = bg_p75 - comp_p25
                relative_contrast = dark_contrast / max(1.0, bg_p75)
                mean_contrast = bg_p50 - mean_intensity
                dark_core_ratio = float(np.mean(comp_pixels < (bg_p75 - 35.0)))
                bright_fraction = float(np.mean(comp_pixels >= (bg_p50 - 8.0)))

            if grad_mag is not None:
                perim_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(perim_mask, contours, -1, 255, 2)
                if np.any(perim_mask > 0):
                    boundary_gradient = float(np.mean(grad_mag[y : y + h, x : x + w][perim_mask > 0]))

            if blackhat_map is not None:
                bh_vals = blackhat_map[y : y + h, x : x + w][comp_bool]
                if bh_vals.size > 0:
                    bh_p90 = float(np.percentile(bh_vals, 90))

        if non_road_mask is not None and np.any(comp_bool):
            nr_roi = non_road_mask[y : y + h, x : x + w]
            non_road_overlap = float(np.mean(nr_roi[comp_bool] > 0))
            box_non_road_overlap = float(np.mean(nr_roi > 0))
        else:
            box_non_road_overlap = 0.0

        # Classical false-positive reduction rules
        if filter_false_positives:
            # 1. Small compact specks that are neither elongated cracks nor potholes
            if pca_elongation < min_aspect_crack and rot_width < 34.0 and area < min_pothole_area:
                rejected_count += 1
                continue
            # 2. Diffuse low-solidity texture noise without meaningful edge density
            if solidity < 0.25 and edge_density < 0.16 and area < 2000.0:
                rejected_count += 1
                continue
            # 3. Vegetation, road markings, sky, or off-road shoulder overlap
            if non_road_overlap > max_marking_overlap:
                rejected_count += 1
                continue
            # Sparse components can have few off-road pixels while their boxes
            # still span mostly sky, fields, or shoulders.
            if box_non_road_overlap > max_marking_overlap:
                rejected_count += 1
                continue
            touched_edges = sum(
                (x == 0, y == 0, x + w >= img_w, y + h >= img_h)
            )
            if (
                touched_edges >= 2
                and (w * h) / total_img_area >= 0.20
                and area / total_img_area >= 0.10
            ):
                rejected_count += 1
                continue
            # 4. Contrast, smooth shadow, and scattered loose gravel filtering
            if gray_image is not None and min_dark_contrast > 0.0:
                if dark_contrast < min_dark_contrast or relative_contrast < min_relative_contrast:
                    rejected_count += 1
                    continue
                if mean_contrast < 32.0 and dark_core_ratio < 0.50:
                    rejected_count += 1
                    continue
                if bright_fraction > 0.25 and mean_contrast < 45.0:
                    rejected_count += 1
                    continue
                if bh_p90 < 35.0 and area < 6000.0:
                    rejected_count += 1
                    continue
                if boundary_gradient < 72.0 and area < 2500.0:
                    rejected_count += 1
                    continue

        defect_type = classify_candidate_region(
            area=area,
            aspect_ratio=aspect_ratio,
            circularity=circularity,
            solidity=solidity,
            orientation_deg=pca_angle,
            bbox_w=w,
            bbox_h=h,
            pca_elongation=pca_elongation,
            skeleton_elongation=skel_info["skeleton_elongation"],
            skeleton_orientation_deg=skel_info["skeleton_orientation_deg"],
            junction_count=skel_info["junction_count"],
            rot_width=rot_width,
            rot_length=rot_length,
            mean_contrast=mean_contrast if gray_image is not None else None,
            dark_core_ratio=dark_core_ratio if gray_image is not None else None,
            image_area=total_img_area,
            min_aspect_crack=min_aspect_crack,
            min_pothole_area=min_pothole_area,
            min_pothole_solidity=min_pothole_solidity,
        )

        confidence = (
            _compute_confidence_score(
                dark_contrast=dark_contrast,
                mean_contrast=mean_contrast,
                boundary_gradient=boundary_gradient,
                solidity=solidity,
                pca_elongation=pca_elongation,
                defect_type=defect_type,
                non_road_overlap=non_road_overlap,
            )
            if gray_image is not None
            else round(min(0.90, 0.45 + 0.35 * solidity + 0.2 * edge_density), 2)
        )

        if confidence < 0.48:
            defect_type = "Uncertain Surface Damage Candidate"

        tight_x, tight_y, tight_w, tight_h = get_tight_axis_aligned_bbox(
            comp_mask,
            origin_x=x,
            origin_y=y,
        )

        # Tight rotated bounding box for elongated diagonal defects
        rot_area = rot_width * rot_length
        axis_area = float(w * h)
        use_rotated_box = (pca_elongation >= 2.6 or rot_ar >= 2.6) and (rot_area < 0.80 * axis_area)
        box_pts = cv2.boxPoints(rect)
        box_pts[:, 0] = np.clip(box_pts[:, 0] + x, 0, img_w - 1)
        box_pts[:, 1] = np.clip(box_pts[:, 1] + y, 0, img_h - 1)

        filtered_mask[y : y + h, x : x + w][comp_bool] = 255
        candidates.append(
            {
                "candidate_id": len(candidates) + 1,
                "defect_type": defect_type,
                "confidence": confidence,
                "area": round(area, 2),
                "perimeter": round(perimeter, 2),
                "aspect_ratio": round(aspect_ratio, 3),
                "pca_elongation": round(pca_elongation, 3),
                "edge_density": round(edge_density, 4),
                "bbox_x": tight_x,
                "bbox_y": tight_y,
                "bbox_w": tight_w,
                "bbox_h": tight_h,
                "rot_box_points": box_pts.astype(np.int32).tolist(),
                "use_rotated_box": bool(use_rotated_box),
                "circularity": round(circularity, 4),
                "solidity": round(solidity, 4),
                "extent": round(extent, 4),
                "orientation_deg": round(skel_info["skeleton_orientation_deg"], 1),
                "skeleton_length": int(skel_info["skeleton_length"]),
                "junction_count": int(skel_info["junction_count"]),
                "dark_contrast": round(dark_contrast, 2),
                "mean_contrast": round(mean_contrast, 2),
                "mean_intensity": round(mean_intensity, 2),
                "texture_std": round(texture_std, 2),
                "boundary_gradient": round(boundary_gradient, 2),
                "marking_overlap": round(non_road_overlap, 4),
                "_mask_x": int(x),
                "_mask_y": int(y),
                "_mask_crop": comp_mask.copy(),
            }
        )

    candidates = suppress_duplicate_candidates(candidates)
    candidates.sort(key=lambda item: item["area"], reverse=True)
    for idx, item in enumerate(candidates, start=1):
        item["candidate_id"] = idx

    elapsed_sec = time.perf_counter() - t0
    return {
        "candidates": candidates,
        "filtered_mask": filtered_mask,
        "rejected_count": rejected_count,
        "elapsed_sec": elapsed_sec,
    }
