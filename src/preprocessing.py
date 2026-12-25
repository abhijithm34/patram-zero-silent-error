"""Layer 1: Noise-proof OpenCV document quality gating, deskewing, and contrast recovery."""

from typing import Tuple
import cv2
import numpy as np
from PIL import Image


def get_text_region_blur_score(pil_image: Image.Image) -> float:
    """
    Measures sharpness on the actual text bounding box after a 3x3 median filter.
    Prevents empty white margins from deflating scores and photocopy speckles from faking sharpness.
    Returns 0.0 for blank or near-solid images.
    """
    rgb = np.array(pil_image.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = 800.0 / max(w, 1)
    resized = cv2.resize(rgb, (800, max(1, int(h * scale))))
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    if float(np.std(gray)) < 8.0:
        return 0.0

    denoised = cv2.medianBlur(gray, 3)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is not None and len(coords) > 100:
        x, y, bw, bh = cv2.boundingRect(coords)
        if bw > 50 and bh > 50:
            denoised = denoised[y:y + bh, x:x + bw]

    return float(cv2.Laplacian(denoised, cv2.CV_64F).var())


def detect_and_deskew(pil_image: Image.Image) -> Tuple[Image.Image, float]:
    """
    Estimates document skew angle (-22 to +22 deg) via horizontal projection profile variance
    and rotates the image upright using bicubic interpolation.
    """
    rgb = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small_w = 400
    small_h = max(1, int(gray.shape[0] * (small_w / max(gray.shape[1], 1))))
    small = cv2.resize(gray, (small_w, small_h))
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    best_angle, best_score = 0.0, -1.0
    h_s, w_s = binary.shape
    center_s = (w_s / 2, h_s / 2)

    for angle in range(-22, 23, 2):
        M = cv2.getRotationMatrix2D(center_s, angle, 1.0)
        rot = cv2.warpAffine(binary, M, (w_s, h_s), flags=cv2.INTER_NEAREST)
        score = float(np.var(np.sum(rot, axis=1)))
        if score > best_score:
            best_score, best_angle = score, float(angle)

    if abs(best_angle) < 2.0:
        return pil_image, 0.0

    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), best_angle, 1.0)
    deskewed = cv2.warpAffine(
        rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return Image.fromarray(deskewed), best_angle


def enhance_and_crop_bottom(
    pil_image: Image.Image, top_ratio: float = 0.35
) -> Tuple[Image.Image, Image.Image, float]:
    """
    Deskews, enhances local contrast (LAB-space CLAHE), applies mild unsharp masking,
    and returns (bottom_crop, enhanced_full, skew_angle).
    """
    fixed_img, angle = detect_and_deskew(pil_image)
    rgb = np.array(fixed_img.convert("RGB"))

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.8)
    sharpened = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)

    h = sharpened.shape[0]
    cropped = sharpened[int(h * top_ratio):, :]
    return Image.fromarray(cropped), Image.fromarray(sharpened), angle


def crop_bottom_only(pil_image: Image.Image, top_ratio: float = 0.35) -> Image.Image:
    """Fast bottom crop (also physically removes top-of-page prompt injections)."""
    rgb = np.array(pil_image.convert("RGB"))
    h = rgb.shape[0]
    return Image.fromarray(rgb[int(h * top_ratio):, :])
