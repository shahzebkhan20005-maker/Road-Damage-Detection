"""Generate realistic synthetic road surface samples and ground-truth masks for demos."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from utils.image_utils import SAMPLES_DIR, ensure_directories, save_image_bgr


def _generate_asphalt_texture(
    height: int = 540,
    width: int = 720,
    seed: int = 100,
) -> np.ndarray:
    """Create a realistic textured asphalt pavement base image in BGR."""
    rng = np.random.default_rng(seed)

    # Base dark asphalt gray with slight illumination gradient
    y_grad = np.linspace(112, 128, height, dtype=np.float32)[:, None]
    x_grad = np.linspace(-6, 6, width, dtype=np.float32)[None, :]
    base = np.broadcast_to(y_grad + x_grad, (height, width)).copy()

    # Fine + medium aggregate noise
    fine_noise = rng.normal(0.0, 9.0, size=(height, width)).astype(np.float32)
    coarse_noise = cv2.GaussianBlur(
        rng.normal(0.0, 14.0, size=(height // 4, width // 4)).astype(np.float32),
        (5, 5),
        1.2,
    )
    coarse_up = cv2.resize(coarse_noise, (width, height), interpolation=cv2.INTER_LINEAR)

    gray = np.clip(base + fine_noise + coarse_up, 40, 210).astype(np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    # Subtle warm/cool mineral tint
    bgr[:, :, 0] = np.clip(bgr[:, :, 0].astype(np.int16) - 2, 0, 255).astype(np.uint8)
    bgr[:, :, 2] = np.clip(bgr[:, :, 2].astype(np.int16) + 2, 0, 255).astype(np.uint8)
    return bgr


def _draw_jagged_crack(
    img_bgr: np.ndarray,
    gt_mask: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    thickness: int = 4,
    jitter: float = 4.5,
    seed: int = 1,
) -> None:
    """Draw a jagged dark crack along a path and record its exact ground-truth mask."""
    rng = np.random.default_rng(seed)
    steps = max(25, int(np.hypot(end[0] - start[0], end[1] - start[1]) / 10))
    xs = np.linspace(start[0], end[0], steps)
    ys = np.linspace(start[1], end[1], steps)

    # Perturb perpendicular to main line
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = max(1.0, float(np.hypot(dx, dy)))
    nx, ny = -dy / length, dx / length

    offsets = np.cumsum(rng.normal(0.0, jitter * 0.45, size=steps))
    offsets -= np.linspace(offsets[0], offsets[-1], steps)
    pts = np.column_stack((xs + nx * offsets, ys + ny * offsets)).astype(np.int32)

    crack_layer = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    for i in range(len(pts) - 1):
        seg_t = max(2, thickness + int(rng.integers(-1, 2)))
        cv2.line(crack_layer, tuple(pts[i]), tuple(pts[i + 1]), 255, seg_t, cv2.LINE_AA)
        cv2.line(gt_mask, tuple(pts[i]), tuple(pts[i + 1]), 255, seg_t, cv2.LINE_8)

    # Blend darkened crack pixels realistically onto asphalt
    crack_alpha = cv2.GaussianBlur(crack_layer.astype(np.float32) / 255.0, (3, 3), 0.7)
    for ch in range(3):
        channel = img_bgr[:, :, ch].astype(np.float32)
        dark_val = 28.0 + rng.normal(0.0, 4.0, size=channel.shape)
        img_bgr[:, :, ch] = np.clip(
            channel * (1.0 - 0.85 * crack_alpha) + dark_val * (0.85 * crack_alpha),
            0,
            255,
        ).astype(np.uint8)


def _draw_pothole(
    img_bgr: np.ndarray,
    gt_mask: np.ndarray,
    center: tuple[int, int],
    rx: int,
    ry: int,
    seed: int = 10,
) -> None:
    """Draw a rough-edged pothole cavity with interior depth texture and rim shadow."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    radii_noise = 1.0 + rng.normal(0.0, 0.12, size=len(angles))
    pts = []
    for ang, r_mul in zip(angles, radii_noise):
        px = int(center[0] + rx * r_mul * np.cos(ang))
        py = int(center[1] + ry * r_mul * np.sin(ang))
        pts.append([px, py])
    poly = np.array(pts, dtype=np.int32)

    hole_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(hole_mask, [poly], 255)
    cv2.fillPoly(gt_mask, [poly], 255)

    # Recessed dark interior with coarse gravel texture
    interior_noise = rng.normal(38.0, 11.0, size=img_bgr.shape[:2]).astype(np.float32)
    soft_mask = cv2.GaussianBlur(hole_mask.astype(np.float32) / 255.0, (7, 7), 1.5)

    # Rim highlight on bottom-right edge for realistic depth
    rim = cv2.dilate(hole_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) - hole_mask
    rim_f = cv2.GaussianBlur(rim.astype(np.float32) / 255.0, (5, 5), 1.0)

    for ch in range(3):
        base = img_bgr[:, :, ch].astype(np.float32)
        base = base * (1.0 - 0.88 * soft_mask) + interior_noise * (0.88 * soft_mask)
        base = base - 16.0 * rim_f
        img_bgr[:, :, ch] = np.clip(base, 0, 255).astype(np.uint8)


def generate_sample_dataset(force: bool = False) -> list[dict[str, str]]:
    """
    Create 4 realistic sample road damage images, their binary ground-truth masks,
    and matching undamaged asphalt reference images in assets/samples/.
    """
    ensure_directories()
    masks_dir = SAMPLES_DIR / "masks"
    refs_dir = SAMPLES_DIR / "references"
    masks_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "filename": "sample_longitudinal_crack.jpg",
            "mask_name": "sample_longitudinal_crack_mask.png",
            "ref_name": "sample_longitudinal_crack_ref.png",
            "seed": 101,
            "kind": "longitudinal",
        },
        {
            "filename": "sample_transverse_crack.jpg",
            "mask_name": "sample_transverse_crack_mask.png",
            "ref_name": "sample_transverse_crack_ref.png",
            "seed": 202,
            "kind": "transverse",
        },
        {
            "filename": "sample_pothole.jpg",
            "mask_name": "sample_pothole_mask.png",
            "ref_name": "sample_pothole_ref.png",
            "seed": 303,
            "kind": "pothole",
        },
        {
            "filename": "sample_mixed_road_damage.jpg",
            "mask_name": "sample_mixed_road_damage_mask.png",
            "ref_name": "sample_mixed_road_damage_ref.png",
            "seed": 404,
            "kind": "mixed",
        },
    ]

    generated: list[dict[str, str]] = []
    for spec in specs:
        img_path = SAMPLES_DIR / spec["filename"]
        mask_path = masks_dir / spec["mask_name"]
        ref_path = refs_dir / spec["ref_name"]

        if not force and img_path.exists() and mask_path.exists() and ref_path.exists():
            generated.append(
                {
                    "name": spec["filename"],
                    "image_path": str(img_path),
                    "mask_path": str(mask_path),
                    "ref_path": str(ref_path),
                }
            )
            continue

        ref_bgr = _generate_asphalt_texture(height=540, width=720, seed=spec["seed"])
        damaged_bgr = ref_bgr.copy()
        gt_mask = np.zeros((540, 720), dtype=np.uint8)

        kind = spec["kind"]
        if kind == "longitudinal":
            _draw_jagged_crack(
                damaged_bgr, gt_mask, (340, 45), (370, 495), thickness=6, jitter=5.0, seed=11
            )
        elif kind == "transverse":
            _draw_jagged_crack(
                damaged_bgr, gt_mask, (70, 265), (650, 285), thickness=6, jitter=5.0, seed=22
            )
        elif kind == "pothole":
            _draw_pothole(damaged_bgr, gt_mask, center=(365, 275), rx=78, ry=58, seed=33)
        elif kind == "mixed":
            _draw_jagged_crack(
                damaged_bgr, gt_mask, (175, 50), (195, 470), thickness=5, jitter=4.5, seed=44
            )
            _draw_jagged_crack(
                damaged_bgr, gt_mask, (260, 145), (660, 160), thickness=5, jitter=4.0, seed=45
            )
            _draw_pothole(damaged_bgr, gt_mask, center=(480, 355), rx=68, ry=52, seed=46)

        save_image_bgr(damaged_bgr, img_path)
        save_image_bgr(gt_mask, mask_path)
        save_image_bgr(ref_bgr, ref_path)

        generated.append(
            {
                "name": spec["filename"],
                "image_path": str(img_path),
                "mask_path": str(mask_path),
                "ref_path": str(ref_path),
            }
        )

    return generated


if __name__ == "__main__":
    items = generate_sample_dataset(force=True)
    for item in items:
        print(f"Generated: {item['name']}")
