"""Controlled image perturbation transforms for robustness testing on a conveyor."""

from __future__ import annotations

from typing import Iterable, Tuple
import cv2
import numpy as np


def adjust_brightness_and_glare(
    image: np.ndarray,
    brightness_factor: float = 1.0,
    glare_intensity: float = 0.0,
    glare_center: Tuple[float, float] = (0.55, 0.45),
) -> np.ndarray:
    """Apply lighting variation and optional specular spotlight glare.

    Args:
        image: Input BGR uint8 image.
        brightness_factor: Multiplicative brightness scale (<1 dim, >1 bright).
        glare_intensity: Peak additive glare strength in [0, 1].
        glare_center: Normalized (x, y) center of specular reflection.
    """
    out = image.astype(np.float32) * float(brightness_factor)
    if glare_intensity > 0.0:
        h, w = image.shape[:2]
        cx, cy = w * glare_center[0], h * glare_center[1]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sigma = 0.22 * min(h, w)
        spot = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)))
        out = out + (spot[..., None] * (255.0 * float(glare_intensity)))
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_motion_blur(image: np.ndarray, kernel_size: int = 0) -> np.ndarray:
    """Simulate horizontal conveyor motion blur along the belt axis.

    Args:
        image: Input BGR uint8 image.
        kernel_size: Blur length in pixels. Values <= 1 return image unchanged.
    """
    if kernel_size <= 1:
        return image.copy()
    k = int(kernel_size)
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / float(k)
    return cv2.filter2D(image, -1, kernel)


def apply_gaussian_noise(
    image: np.ndarray,
    sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add zero-mean Gaussian camera sensor noise."""
    if sigma <= 0.0:
        return image.copy()
    generator = rng if rng is not None else np.random.default_rng(42)
    noise = generator.normal(0.0, float(sigma), size=image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_partial_occlusion(
    image: np.ndarray,
    bboxes_xyxy: Iterable[Tuple[float, float, float, float]],
    occlusion_fraction: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Mask a deterministic fraction of each bounding box to simulate overlapping waste."""
    if occlusion_fraction <= 0.0:
        return image.copy()
    out = image.copy()
    h, w = out.shape[:2]
    rng = np.random.default_rng(seed)
    frac_side = float(np.sqrt(np.clip(occlusion_fraction, 0.0, 0.85)))

    for box in bboxes_xyxy:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        occ_w = max(4, int(round(bw * frac_side)))
        occ_h = max(4, int(round(bh * frac_side)))
        ox1 = int(rng.integers(x1, max(x1 + 1, x2 - occ_w + 1)))
        oy1 = int(rng.integers(y1, max(y1 + 1, y2 - occ_h + 1)))
        ox2 = min(w, ox1 + occ_w)
        oy2 = min(h, oy1 + occ_h)
        color = tuple(int(c) for c in rng.integers(35, 110, size=3))
        cv2.rectangle(out, (max(0, ox1), max(0, oy1)), (ox2, oy2), color, -1)
    return out


def apply_scenario_degradation(
    image: np.ndarray,
    brightness_factor: float = 1.0,
    glare_intensity: float = 0.0,
    motion_blur_k: int = 0,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compose conveyor lighting, motion blur, and sensor noise degradations."""
    out = apply_motion_blur(image, motion_blur_k)
    out = adjust_brightness_and_glare(out, brightness_factor, glare_intensity)
    out = apply_gaussian_noise(out, noise_sigma, rng=rng)
    return out
