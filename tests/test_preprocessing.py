"""Unit tests for EXIF orientation, noise-proof blur, smudge detection, and non-clipping deskew."""

import unittest

import numpy as np
from PIL import Image

from src.datasets import build_portrait_gst, make_unreadable_total
from src.preprocessing import (
    crop_bottom_only,
    detect_and_deskew,
    detect_bottom_smudge,
    enhance_and_crop_bottom,
    enhance_image,
    estimate_skew_angle,
    get_text_region_blur_score,
    normalize_orientation,
    rotate_upright,
)


class TestPreprocessing(unittest.TestCase):
    def test_blank_and_noisy_blank_score_zero(self):
        self.assertEqual(get_text_region_blur_score(Image.new("RGB", (600, 800), (255, 255, 255))), 0.0)
        self.assertEqual(get_text_region_blur_score(Image.new("RGB", (600, 800), (0, 0, 0))), 0.0)

        rng = np.random.default_rng(0)
        noisy = np.full((800, 600, 3), 255, dtype=np.uint8)
        noisy[rng.random((800, 600)) < 0.05] = 0
        self.assertEqual(get_text_region_blur_score(Image.fromarray(noisy)), 0.0)

    def test_clean_sharp_and_bottom_smudge(self):
        clean, _ = build_portrait_gst(0, variant="clean")
        self.assertGreater(get_text_region_blur_score(clean), 100.0)
        is_smudged, ratio = detect_bottom_smudge(clean)
        self.assertFalse(is_smudged)
        self.assertLess(ratio, 0.2)

        smudged = make_unreadable_total(clean)
        is_smudged2, ratio2 = detect_bottom_smudge(smudged)
        self.assertTrue(is_smudged2)
        self.assertGreater(ratio2, 0.9)

    def test_exif_transpose_orientation(self):
        im = Image.new("RGB", (100, 200), (255, 255, 255))
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 CW -> transposed becomes (200, 100)
        im.info["exif"] = exif.tobytes()
        fixed = normalize_orientation(im)
        self.assertEqual(fixed.size, (200, 100))

    def test_skew_estimation_and_canvas_expansion(self):
        clean, _ = build_portrait_gst(0, variant="clean")
        skewed, _ = build_portrait_gst(0, variant="skew")
        angle = estimate_skew_angle(skewed)
        self.assertGreaterEqual(abs(angle), 10.0)

        upright = rotate_upright(skewed, angle)
        self.assertGreaterEqual(upright.size[0], skewed.size[0])
        self.assertGreaterEqual(upright.size[1], skewed.size[1])

        fixed, est = detect_and_deskew(clean)
        self.assertEqual(est, 0.0)
        self.assertEqual(fixed.size, clean.size)

        crop, full, ang2 = enhance_and_crop_bottom(skewed, skew_angle=angle)
        self.assertEqual(ang2, angle)
        self.assertLess(crop.size[1], full.size[1])
        self.assertEqual(enhance_image(clean).size, clean.size)
        self.assertLess(crop_bottom_only(clean).size[1], clean.size[1])

        # Also test internal angle calculation path when skew_angle=None
        crop2, _, ang3 = enhance_and_crop_bottom(skewed)
        self.assertEqual(ang3, angle)
        self.assertLess(crop2.size[1], full.size[1])


if __name__ == "__main__":
    unittest.main()

