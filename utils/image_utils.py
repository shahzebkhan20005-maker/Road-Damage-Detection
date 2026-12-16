"""Image I/O, path portability, overlay rendering, and Matplotlib visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ASSETS_DIR = PROJECT_ROOT / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"

DEFECT_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Pothole-like Candidate": (45, 65, 235),
    "Longitudinal Crack-like Candidate": (235, 175, 25),
    "Transverse Crack-like Candidate": (205, 65, 210),
    "Irregular Crack-like Candidate": (20, 190, 235),
    "Uncertain Surface Damage Candidate": (120, 130, 150),
}


def ensure_directories() -> None:
    """Create required workspace directories if they do not exist."""
    for folder in (UPLOADS_DIR, OUTPUTS_DIR, ASSETS_DIR, SAMPLES_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a project-relative or absolute path into an absolute Path."""
    p = Path(path_value)
    return p if p.is_absolute() else PROJECT_ROOT / p


def to_relative_path(path_value: str | Path) -> str:
    """Return a portable project-relative POSIX path when inside PROJECT_ROOT."""
    p = Path(path_value)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def load_image_bgr(path_value: str | Path, grayscale: bool = False) -> np.ndarray:
    """Load an image from disk safely (supporting relative paths)."""
    abs_path = resolve_project_path(path_value)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    data = np.fromfile(str(abs_path), dtype=np.uint8)
    image = cv2.imdecode(data, flag)
    if image is None:
        raise ValueError(f"Could not decode image at path: {abs_path}")
    return image


def decode_image_bytes(raw_bytes: bytes, grayscale: bool = False) -> np.ndarray:
    """Decode uploaded raw image bytes into an OpenCV ndarray."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imdecode(arr, flag)
    if image is None:
        raise ValueError("Uploaded file could not be decoded as a valid image.")
    return image


def save_image_bgr(image: np.ndarray, dest_path: str | Path) -> Path:
    """Save an OpenCV image to disk safely using relative or absolute paths."""
    abs_path = resolve_project_path(dest_path)
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    ext = abs_path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise IOError(f"Failed to encode image for saving: {abs_path}")
    encoded.tofile(str(abs_path))
    return abs_path


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to RGB for Streamlit / Matplotlib display."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def draw_detection_overlay(
    image_bgr: np.ndarray,
    segmented_mask: np.ndarray,
    candidates: list[dict[str, Any]],
) -> np.ndarray:
    """
    Overlay translucent mask highlights, tight (axis or rotated) bounding boxes,
    and de-overlapped confidence labels without question marks.
    """
    canvas = image_bgr.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    img_h, img_w = canvas.shape[:2]

    # Translucent tint for segmented pixels
    tint = canvas.copy()
    tint[segmented_mask > 0] = (0, 140, 255)
    canvas = cv2.addWeighted(tint, 0.25, canvas, 0.75, 0)

    placed_label_boxes: list[tuple[int, int, int, int]] = []

    def _overlaps_placed(bx1: int, by1: int, bx2: int, by2: int) -> bool:
        for px1, py1, px2, py2 in placed_label_boxes:
            if bx1 < px2 and bx2 > px1 and by1 < py2 and by2 > py1:
                return True
        return False

    for cand in candidates:
        x = int(cand["bbox_x"])
        y = int(cand["bbox_y"])
        w = int(cand["bbox_w"])
        h = int(cand["bbox_h"])
        cid = int(cand["candidate_id"])
        d_type = str(cand["defect_type"])
        conf = float(cand.get("confidence", 0.0))
        color = DEFECT_COLORS_BGR.get(d_type, (0, 200, 120))

        if cand.get("use_rotated_box") and cand.get("rot_box_points"):
            pts = np.array(cand["rot_box_points"], dtype=np.int32)
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
        else:
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)

        short_tag = (
            d_type.replace(" Crack-like Candidate", " Crack")
            .replace("-like Candidate", "")
            .replace(" Surface Damage Candidate", " Damage")
        )
        if conf > 0.0:
            pct = int(round(conf * 100))
            if conf < 0.65 and not short_tag.startswith("Uncertain"):
                label = f"#{cid} Possible {short_tag} ({pct}%)"
            else:
                label = f"#{cid} {short_tag} ({pct}%)"
        else:
            label = f"#{cid} {short_tag}"

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        box_w = tw + 8
        box_h = th + baseline + 6

        lx1 = max(0, min(x, img_w - box_w))
        ly1 = max(0, y - box_h)
        # Nudge label downward if colliding with an already placed banner
        for _ in range(5):
            if not _overlaps_placed(lx1, ly1, lx1 + box_w, ly1 + box_h):
                break
            ly1 = min(img_h - box_h, ly1 + box_h + 2)

        lx2 = min(img_w - 1, lx1 + box_w)
        ly2 = min(img_h - 1, ly1 + box_h)
        placed_label_boxes.append((lx1, ly1, lx2, ly2))

        cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            canvas,
            label,
            (lx1 + 4, ly2 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def create_stage_comparison_figure(stages: dict[str, Any]) -> plt.Figure:
    """Create a 2x3 Matplotlib figure summarizing the 6 DIP pipeline stages and timings."""
    ordered = [
        ("1. Original Image", stages["original_bgr"], False),
        ("2. Grayscale Image", stages["gray"], True),
        ("3. Enhanced Image", stages["enhanced"], True),
        ("4. Edge / Threshold Map", stages["edge_map"], True),
        ("5. Segmented Mask", stages["segmented_mask"], True),
        ("6. Candidate Detections", stages["annotated_bgr"], False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2), dpi=110)
    for ax, (title, img, is_gray) in zip(axes.flat, ordered):
        if is_gray:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(bgr_to_rgb(img))
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    timings = stages.get("timings_sec")
    if isinstance(timings, dict) and timings:
        parts = [
            f"{k.replace('_', ' ').title()}: {v * 1000:.2f} ms"
            for k, v in timings.items()
            if k != "total"
        ]
        total_ms = timings.get("total", 0.0) * 1000.0
        fig.suptitle(
            " | ".join(parts) + f"  =>  Total: {total_ms:.2f} ms",
            fontsize=8.5,
            y=0.015,
            color="#333333",
        )
        fig.tight_layout(rect=[0.0, 0.04, 1.0, 1.0], pad=1.0)
    else:
        fig.tight_layout(pad=1.0)
    return fig


def create_histogram_figure(gray_before: np.ndarray, gray_after: np.ndarray) -> plt.Figure:
    """Plot grayscale intensity histograms before and after enhancement."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=110)
    hist_before = cv2.calcHist([gray_before], [0], None, [256], [0, 256]).ravel()
    hist_after = cv2.calcHist([gray_after], [0], None, [256], [0, 256]).ravel()

    ax.plot(hist_before, label="Before Enhancement (Grayscale)", color="#5b6b7c", linewidth=1.5)
    ax.plot(hist_after, label="After Enhancement", color="#1f77b4", linewidth=1.8)
    ax.set_title("Pixel Intensity Histogram Comparison", fontsize=10, fontweight="bold")
    ax.set_xlabel("Intensity (0 - 255)")
    ax.set_ylabel("Pixel Count")
    ax.set_xlim(0, 255)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
