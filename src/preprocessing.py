"""Layer 1: EXIF-aware, noise-proof OpenCV quality gating, single-pass deskew, smudge check & CLAHE recovery (v3)."""

from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def normalize_orientation(pil_image: Image.Image) -> Image.Image:
    """Applies EXIF orientation tags safely and converts to RGB."""
    transposed = ImageOps.exif_transpose(pil_image)
    return transposed.convert("RGB")


def get_text_region_blur_score(pil_image: Image.Image) -> float:
    """
    Measures sharpness on the actual text bounding box after a 5x5 median filter.
    Defeats empty white margins (cropping to ink box) AND salt-and-pepper noise speckles
    (5x5 median wipes isolated 1-2px dots so noisy blank pages score 0.0).
    Returns 0.0 for blank, near-solid, or purely speckled images.
    """
    rgb = np.array(pil_image.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = 800.0 / max(w, 1)
    resized = cv2.resize(rgb, (800, max(1, int(h * scale))))
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    if float(np.std(gray)) < 8.0:
        return 0.0

    # 5x5 median filter removes salt-and-pepper speckles while retaining real text strokes.
    denoised = cv2.medianBlur(gray, 5)
    if float(np.std(denoised)) < 5.0:
        return 0.0

    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Require minimum structured ink pixels (after 5x5 median) to avoid fake sharpness on noise.
    coords = cv2.findNonZero(thresh)
    if coords is None or len(coords) < 100:
        return 0.0

    x, y, bw, bh = cv2.boundingRect(coords)
    if bw > 50 and bh > 50:
        roi = denoised[y:y + bh, x:x + bw]
    else:
        roi = denoised

    return float(cv2.Laplacian(roi, cv2.CV_64F).var())


def detect_bottom_smudge(
    pil_image: Image.Image,
    bottom_ratio: float = 0.45,
    dark_pixel_threshold: int = 45,
    min_dark_ratio: float = 0.60,
    max_dark_std: float = 18.0,
) -> Tuple[bool, float]:
    """
    Detects heavy blacked-out / smudged lower total regions directly pre-VLM.
    Distinguishes solid dark blotches (high dark-pixel ratio + very low variance inside the
    blotch + low edge density) from normal white receipts or high-contrast dark receipts.

    Returns:
      (is_smudged, dark_ratio)
    """
    rgb = np.array(pil_image.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = 800.0 / max(w, 1)
    resized = cv2.resize(rgb, (800, max(1, int(h * scale))))
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    cut = int(gray.shape[0] * (1.0 - bottom_ratio))
    bottom = gray[cut:, :]
    if bottom.size == 0:
        return False, 0.0

    dark_mask = bottom < dark_pixel_threshold
    dark_ratio = float(np.mean(dark_mask))
    if dark_ratio < min_dark_ratio:
        return False, dark_ratio

    dark_std = float(np.std(bottom[dark_mask]))
    edges = cv2.Canny(bottom, 60, 160)
    edge_density = float(np.mean(edges > 0))
    is_smudged = (dark_std < max_dark_std) and (edge_density < 0.03)
    return is_smudged, dark_ratio


def estimate_skew_angle(
    pil_image: Image.Image,
    max_angle: int = 30,
    coarse_step: int = 3,
    fine_step: int = 1,
) -> float:
    """
    Fast coarse-to-fine horizontal projection-variance skew estimator over [-max_angle, +max_angle].
    """
    rgb = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small_w = 400
    small_h = max(1, int(gray.shape[0] * (small_w / max(gray.shape[1], 1))))
    small = cv2.resize(gray, (small_w, small_h))
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h_s, w_s = binary.shape
    center_s = (w_s / 2, h_s / 2)

    def _score(angle: float) -> float:
        mat = cv2.getRotationMatrix2D(center_s, angle, 1.0)
        rot = cv2.warpAffine(binary, mat, (w_s, h_s), flags=cv2.INTER_NEAREST)
        return float(np.var(np.sum(rot, axis=1)))

    best_angle = 0.0
    best_score = -1.0
    for angle in range(-max_angle, max_angle + 1, coarse_step):
        sc = _score(float(angle))
        if sc > best_score:
            best_score, best_angle = sc, float(angle)

    lo = max(-max_angle, int(best_angle) - coarse_step)
    hi = min(max_angle, int(best_angle) + coarse_step)
    for angle in range(lo, hi + 1, fine_step):
        sc = _score(float(angle))
        if sc > best_score:
            best_score, best_angle = sc, float(angle)

    return 0.0 if abs(best_angle) < 1.5 else best_angle


def rotate_upright(pil_image: Image.Image, angle: float) -> Image.Image:
    """Rotates an image by `angle` degrees (counter-clockwise) with canvas expansion and median border fill."""
    if abs(angle) < 1.5:
        return pil_image.convert("RGB")
    rgb = np.array(pil_image.convert("RGB"))
    # Estimate background color from corner pixels to avoid black triangular borders.
    corners = np.vstack([
        rgb[0:8, 0:8].reshape(-1, 3),
        rgb[0:8, -8:].reshape(-1, 3),
        rgb[-8:, 0:8].reshape(-1, 3),
        rgb[-8:, -8:].reshape(-1, 3),
    ])
    fill = tuple(int(c) for c in np.median(corners, axis=0))
    return Image.fromarray(rgb).rotate(
        angle, resample=Image.BICUBIC, expand=True, fillcolor=fill
    )


def detect_and_deskew(pil_image: Image.Image) -> Tuple[Image.Image, float]:
    """Estimates document skew angle and rotates upright without clipping corners."""
    angle = estimate_skew_angle(pil_image)
    if angle == 0.0:
        return pil_image.convert("RGB"), 0.0
    return rotate_upright(pil_image, angle), angle


def enhance_image(pil_image: Image.Image) -> Image.Image:
    """Applies LAB-space CLAHE contrast enhancement and mild unsharp masking."""
    rgb = np.array(pil_image.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.8)
    sharpened = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)
    return Image.fromarray(sharpened)


def crop_bottom_only(pil_image: Image.Image, top_ratio: float = 0.35) -> Image.Image:
    """Fast bottom crop isolating the lower receipt/invoice total area."""
    rgb = np.array(pil_image.convert("RGB"))
    h = rgb.shape[0]
    return Image.fromarray(rgb[int(h * top_ratio):, :])


def enhance_and_crop_bottom(
    pil_image: Image.Image,
    top_ratio: float = 0.35,
    skew_angle: float = None,
) -> Tuple[Image.Image, Image.Image, float]:
    """
    Deskews (reusing `skew_angle` if supplied), applies CLAHE + unsharp masking,
    and returns (bottom_crop, enhanced_full, skew_angle).
    """
    if skew_angle is None:
        fixed_img, angle = detect_and_deskew(pil_image)
    else:
        angle = float(skew_angle)
        fixed_img = rotate_upright(pil_image, angle)
    sharpened = enhance_image(fixed_img)
    return crop_bottom_only(sharpened, top_ratio=top_ratio), sharpened, angle
