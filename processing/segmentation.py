"""Morphological segmentation, smart hole filling, and region merging."""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np


def fill_bounded_holes(
    binary_mask: np.ndarray,
    max_hole_ratio: float = 0.12,
    gray_image: np.ndarray | None = None,
) -> np.ndarray:
    """
    Fill enclosed interior holes inside candidate regions while rejecting
    border-touching background regions, oversized crack loops, and intact
    bright asphalt polygons inside alligator-crack networks.
    """
    if binary_mask is None or binary_mask.size == 0:
        raise ValueError("Input binary mask is empty.")

    h, w = binary_mask.shape[:2]
    max_hole_area = float(h * w) * float(max_hole_ratio)
    road_median = float(np.median(gray_image)) if gray_image is not None else 128.0

    inv = cv2.bitwise_not(binary_mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)

    border_labels = (
        set(np.unique(labels[0, :]).tolist())
        | set(np.unique(labels[-1, :]).tolist())
        | set(np.unique(labels[:, 0]).tolist())
        | set(np.unique(labels[:, -1]).tolist())
    )

    filled = binary_mask.copy()
    for idx in range(1, num_labels):
        if idx in border_labels:
            continue
        hole_area = float(stats[idx, cv2.CC_STAT_AREA])
        if hole_area > max_hole_area:
            continue
        if hole_area < 9.0:
            continue

        if gray_image is None:
            if hole_area <= 450.0:
                filled[labels == idx] = 255
        elif hole_area <= 450.0:
            hole_pixels = gray_image[labels == idx]
            hole_mean = float(np.mean(hole_pixels))
            hole_std = float(np.std(hole_pixels))
            road_std = float(np.std(gray_image))
            if hole_mean <= road_median - 12.0 or (
                hole_std >= 25.0 and hole_std >= road_std * 1.10
            ):
                filled[labels == idx] = 255
        else:
            hole_pixels = gray_image[labels == idx]
            if float(np.mean(hole_pixels)) <= road_median - 12.0 or float(np.std(hole_pixels)) >= 25.0:
                filled[labels == idx] = 255
    return filled


def merge_nearby_components(
    binary_mask: np.ndarray,
    max_gap: int = 24,
    angle_tolerance_deg: float = 32.0,
) -> np.ndarray:
    """
    Merge fragmented portions of the same continuous crack (collinear PCA axes
    and close endpoints) as well as strictly nested interior sub-regions so one
    continuous defect is not split into duplicate bounding boxes.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 2:
        return binary_mask.copy()

    comps: list[dict[str, Any]] = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 120:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        ys, xs = np.nonzero(labels[y : y + h, x : x + w] == idx)
        pts = np.column_stack((xs + x, ys + y)).astype(np.float64)
        if len(pts) < 5:
            continue
        mean = pts.mean(axis=0)
        cov = np.cov(pts - mean, rowvar=False)
        evals, evecs = np.linalg.eigh(cov)
        vec = evecs[:, int(np.argmax(evals))]
        pca_e = math.sqrt(max(evals) / max(min(evals), 1e-3))
        comps.append(
            {
                "area": area,
                "box": (x, y, w, h),
                "pts": pts,
                "mean": mean,
                "vec": vec,
                "pca_e": pca_e,
            }
        )

    merged = binary_mask.copy()
    for i in range(len(comps)):
        a = comps[i]
        ax, ay, aw, ah = a["box"]
        for j in range(i + 1, len(comps)):
            b = comps[j]
            bx, by, bw, bh = b["box"]

            if ax + aw + max_gap < bx or bx + bw + max_gap < ax:
                continue
            if ay + ah + max_gap < by or by + bh + max_gap < ay:
                continue

            pa = a["pts"][:: max(1, len(a["pts"]) // 60)]
            pb = b["pts"][:: max(1, len(b["pts"]) // 60)]
            dmat = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
            min_idx = np.unravel_index(np.argmin(dmat), dmat.shape)
            min_d = float(dmat[min_idx])
            pt_a = tuple(pa[min_idx[0]].astype(int).tolist())
            pt_b = tuple(pb[min_idx[1]].astype(int).tolist())

            # 1. Nested or heavily overlapping bounding boxes (e.g. gravel pocket inside pothole)
            ix1, iy1 = max(ax, bx), max(ay, by)
            ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            smaller_box = max(1, min(aw * ah, bw * bh))
            if (inter / float(smaller_box)) >= 0.65 and min_d <= 14.0:
                cv2.line(merged, pt_a, pt_b, 255, 3)
                continue

            # 2. Collinear or tip-to-tip continuous crack fragments
            if min_d <= max_gap and a["pca_e"] >= 2.1 and b["pca_e"] >= 2.1:
                dot = min(1.0, abs(float(np.dot(a["vec"], b["vec"]))))
                ang_diff = math.degrees(math.acos(dot))
                diff = b["mean"] - a["mean"]
                perp = abs(float(diff[0] * (-a["vec"][1]) + diff[1] * a["vec"][0]))
                if ang_diff <= angle_tolerance_deg and (
                    perp <= 20.0 or min_d <= 14.0
                ):
                    cv2.line(merged, pt_a, pt_b, 255, 3)

    return merged


def _refine_incomplete_dark_regions(
    binary_mask: np.ndarray,
    gray_image: np.ndarray | None,
) -> np.ndarray:
    """Recover dark, connected interiors of large compact, sparsely segmented regions."""
    if gray_image is None or gray_image.shape[:2] != binary_mask.shape[:2]:
        return binary_mask.copy()

    image_h, image_w = binary_mask.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    refined = binary_mask.copy()

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        width = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        height = int(stats[label_idx, cv2.CC_STAT_HEIGHT])

        box_area = max(1, width * height)
        fill_ratio = area / float(box_area)
        aspect_ratio = width / float(max(1, height))
        if (
            area < 1000
            or min(width, height) < 45
            or not 0.62 <= aspect_ratio <= 1.62
            or fill_ratio >= 0.50
        ):
            continue

        margin = max(4, int(round(max(width, height) * 0.08)))
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(image_w, x + width + margin)
        y1 = min(image_h, y + height + margin)

        component = labels[y : y + height, x : x + width] == label_idx
        component_intensity = gray_image[y : y + height, x : x + width][component]
        if component_intensity.size == 0:
            continue

        neighborhood = gray_image[y0:y1, x0:x1]
        background_mask = np.ones(neighborhood.shape, dtype=bool)
        background_mask[y - y0 : y + height - y0, x - x0 : x + width - x0] = False
        background_intensity = neighborhood[background_mask]
        if background_intensity.size == 0:
            continue

        # A robust intensity gap is required before growing into surrounding pixels.
        inner_level = float(np.percentile(component_intensity, 75))
        background_level = float(np.percentile(background_intensity, 10))
        if background_level - inner_level < 25.0:
            continue
        growth_threshold = (inner_level + background_level) / 2.0

        growth_mask = (neighborhood <= growth_threshold).astype(np.uint8)
        growth_labels_count, growth_labels = cv2.connectedComponents(
            growth_mask, connectivity=8
        )
        seed_mask = np.zeros_like(growth_mask, dtype=np.uint8)
        seed_mask[y - y0 : y + height - y0, x - x0 : x + width - x0] = (
            labels[y : y + height, x : x + width] == label_idx
        ).astype(np.uint8)

        roi = refined[y0:y1, x0:x1]
        for growth_idx in range(1, growth_labels_count):
            grown_region = growth_labels == growth_idx
            if np.any(grown_region & (seed_mask > 0)):
                roi[grown_region] = 255

    return refined


def apply_morphology(
    binary_mask: np.ndarray,
    open_kernel_size: int = 5,
    close_kernel_size: int = 9,
    open_iterations: int = 1,
    close_iterations: int = 1,
    close_first: bool = False,
    fill_holes: bool = True,
    max_hole_ratio: float = 0.12,
    gray_image: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Apply morphological opening (noise removal) and closing (gap bridging)
    using elliptical structuring elements, followed by smart interior hole filling.
    """
    if binary_mask is None or binary_mask.size == 0:
        raise ValueError("Input binary mask is empty.")

    def _do_open(img: np.ndarray) -> np.ndarray:
        if open_kernel_size >= 2 and open_iterations > 0:
            k_open = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (int(open_kernel_size), int(open_kernel_size))
            )
            opened_res = cv2.morphologyEx(
                img, cv2.MORPH_OPEN, k_open, iterations=int(open_iterations)
            )
            return opened_res
        return img.copy()

    def _preserve_elongated_components(source: np.ndarray, result: np.ndarray) -> np.ndarray:
        """Restore clearly elongated edge components removed by a large opening kernel."""
        h, w = source.shape[:2]
        image_area = float(h * w)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            source, connectivity=8
        )
        preserved = result.copy()
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 16 or area > image_area * 0.10:
                continue

            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if max(bw, bh) < 20:
                continue

            ys, xs = np.nonzero(labels[y : y + bh, x : x + bw] == idx)
            if len(xs) < 5:
                continue
            pts = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
            centered = pts - np.mean(pts, axis=0)
            cov = np.cov(centered, rowvar=False)
            eigenvalues, _ = np.linalg.eigh(cov)
            pca_e = math.sqrt(
                max(float(eigenvalues[1]), 1e-3) /
                max(float(eigenvalues[0]), 1e-3)
            )
            if pca_e >= 2.5:
                preserved[labels == idx] = 255
        return preserved

    def _do_close(img: np.ndarray) -> np.ndarray:
        if close_kernel_size >= 2 and close_iterations > 0:
            k_close = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (int(close_kernel_size), int(close_kernel_size))
            )
            return cv2.morphologyEx(
                img, cv2.MORPH_CLOSE, k_close, iterations=int(close_iterations)
            )
        return img.copy()

    if close_first:
        closed = _do_close(binary_mask)
        opened = _do_open(closed)
        final_morph = _preserve_elongated_components(binary_mask, opened)
    else:
        opened = _do_open(binary_mask)
        closed = _do_close(opened)
        final_morph = closed

    filled = (
        fill_bounded_holes(final_morph, max_hole_ratio=max_hole_ratio, gray_image=gray_image)
        if fill_holes
        else final_morph.copy()
    )

    return {"opened": opened, "closed": closed, "filled": filled}


def segment_candidates(
    binary_mask: np.ndarray,
    open_kernel_size: int = 5,
    close_kernel_size: int = 9,
    open_iterations: int = 1,
    close_iterations: int = 1,
    min_area: int = 220,
    max_area_ratio: float = 0.85,
    close_first: bool = False,
    fill_holes: bool = True,
    max_hole_ratio: float = 0.12,
    gray_image: np.ndarray | None = None,
    merge_components: bool = True,
    merge_gap: int = 24,
    merge_angle_tol: float = 32.0,
) -> dict[str, Any]:
    """
    Perform morphological cleanup, component merging, and 8-connected component
    analysis to retain candidate damaged regions while filtering noise blobs.
    """
    t0 = time.perf_counter()

    morph = apply_morphology(
        binary_mask,
        open_kernel_size=open_kernel_size,
        close_kernel_size=close_kernel_size,
        open_iterations=open_iterations,
        close_iterations=close_iterations,
        close_first=close_first,
        fill_holes=fill_holes,
        max_hole_ratio=max_hole_ratio,
        gray_image=gray_image,
    )
    processed_mask = morph["filled"]
    if merge_components:
        processed_mask = merge_nearby_components(
            processed_mask,
            max_gap=merge_gap,
            angle_tolerance_deg=merge_angle_tol,
        )
    processed_mask = _refine_incomplete_dark_regions(processed_mask, gray_image)

    img_h, img_w = processed_mask.shape[:2]
    total_pixels = float(img_h * img_w)
    max_area = total_pixels * float(max_area_ratio)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        processed_mask, connectivity=8
    )

    segmented_mask = np.zeros_like(processed_mask, dtype=np.uint8)
    kept_components: list[dict[str, Any]] = []
    filtered_out_count = 0

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < int(min_area) or area > max_area:
            filtered_out_count += 1
            continue

        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[label_idx][0]), float(centroids[label_idx][1])

        # Reject tiny compact texture blobs while preserving clearly elongated
        # components, which may represent genuine thin cracks below min_area.
        if area < 600:
            ys, xs = np.nonzero(labels[y : y + h, x : x + w] == label_idx)
            if len(xs) >= 5:
                pts = np.column_stack(
                    (xs.astype(np.float64), ys.astype(np.float64))
                )
                centered = pts - np.mean(pts, axis=0)
                cov = np.cov(centered, rowvar=False)
                eigenvalues, _ = np.linalg.eigh(cov)
                pca_e = math.sqrt(
                    max(float(eigenvalues[1]), 1e-3) /
                    max(float(eigenvalues[0]), 1e-3)
                )
                box_extent = area / float(max(1, w * h))
                if pca_e < 2.2 and box_extent >= 0.55:
                    filtered_out_count += 1
                    continue

        segmented_mask[labels == label_idx] = 255
        kept_components.append(
            {
                "label_id": label_idx,
                "area": area,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": w,
                "bbox_h": h,
                "centroid_x": cx,
                "centroid_y": cy,
            }
        )

    elapsed_sec = time.perf_counter() - t0
    return {
        "opened_mask": morph["opened"],
        "closed_mask": morph["closed"],
        "segmented_mask": segmented_mask,
        "labels": labels,
        "components": kept_components,
        "raw_component_count": max(0, num_labels - 1),
        "filtered_out_count": filtered_out_count,
        "elapsed_sec": elapsed_sec,
    }
