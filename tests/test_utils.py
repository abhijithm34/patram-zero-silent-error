"""Unit tests for hardened parsing, non-greedy JSON decoding, grounding, and match helpers."""

import unittest

from PIL import Image

from src.utils import (
    evidence_contains_number,
    is_exact_match,
    is_strict_match,
    parse_json_safe,
    parse_number,
    sha256_image,
)


class TestUtils(unittest.TestCase):
    def test_parse_number_valid_formats(self):
        cases = [
            ("60.000", 60000.0),
            ("1.250.000", 1250000.0),
            ("1.234,56", 1234.56),
            ("1.000.000,50", 1000000.50),
            ("₹ 11,788.20", 11788.20),
            ("Rs. 1,25,000.50", 125000.50),
            ("1,23,45,678.90", 12345678.90),
            ("12,50", 12.50),
            ("100.-", 100.0),
            ("1e5", 100000.0),
            ("12,345.678", 12345.678),
            ("Total: Rs. 1,500.00", 1500.0),
            ("Rs. 1,000\nChange: 200", 1000.0),
            ("Invoice #2026-100: Total Rs. 500.00", 500.0),
            ("Invoice #2026-100: Total 500.00", 500.0),
            ("TOTAL: (100.00)", 100.0),
            ("-50.00", -50.0),
            ("0.00", 0.0),
            (42, 42.0),
            (19.95, 19.95),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertAlmostEqual(parse_number(raw), expected, places=5)

    def test_parse_number_rejections(self):
        invalid = [
            None,
            True,
            False,
            "",
            "   ",
            "ABSTAIN",
            "ABSTAIN - 0 items found",
            "Missing total for order #42",
            "Unreadable: 2?",
            "Cannot read total 100",
            "N/A",
            "null",
            "none",
            "nan",
            float("nan"),
            float("inf"),
            float("-inf"),
            "1e999",
            "1,234,56",
            "12.34.56",
            "No digits here",
            "Invoice #2026-100",
            "CGST @ 18%",
        ]
        for raw in invalid:
            with self.subTest(raw=raw):
                self.assertIsNone(parse_number(raw))

    def test_parse_json_safe_non_greedy(self):
        fenced = '```json\n{"total": "4,626.00", "subtotal": "3,920.00"}\n```'
        self.assertEqual(parse_json_safe(fenced)["total"], "4,626.00")

        trailing = '{"total": "100"} note: {extra}'
        self.assertEqual(parse_json_safe(trailing), {"total": "100"})

        two_objs = 'Result: {"total": "100"} and {"other": "200"}'
        self.assertEqual(parse_json_safe(two_objs), {"total": "100"})

        bad_then_good = "prefix {not json} then {\"total\": \"75\"}"
        self.assertEqual(parse_json_safe(bad_then_good), {"total": "75"})

        self.assertIsNone(parse_json_safe(""))
        self.assertIsNone(parse_json_safe("Not JSON at all"))
        self.assertIsNone(parse_json_safe("[1, 2, 3]"))

    def test_evidence_contains_number_strict(self):
        self.assertTrue(evidence_contains_number("GRAND TOTAL: ₹ 11,788.20", 11788.20))
        self.assertTrue(evidence_contains_number("TOTAL: 1.234,56", 1234.56))
        self.assertFalse(evidence_contains_number("GRAND TOTAL: ₹ 10.00", 11788.20))
        self.assertFalse(evidence_contains_number("Invoice #10 — Grand Total: ₹ 10,000", 10.0))
        self.assertFalse(evidence_contains_number("CGST @ 9%: Rs. 899.10", 9.0))
        self.assertFalse(evidence_contains_number("TOTAL: 100.00", 100.05))
        self.assertFalse(evidence_contains_number("Amount Paid: -100.00", 100.0))
        self.assertFalse(evidence_contains_number(None, 100.0))
        self.assertFalse(evidence_contains_number("TOTAL 100", float("nan")))

    def test_strict_and_tolerance_match(self):
        self.assertTrue(is_strict_match(10986.00, 10986.01))
        self.assertFalse(is_strict_match(10984.0, 10986.0))
        self.assertTrue(is_exact_match(10984.0, 10986.0, rel_tol=0.002))
        self.assertFalse(is_exact_match(None, 100.0))
        self.assertFalse(is_strict_match(float("nan"), 100.0))
        self.assertFalse(is_exact_match(float("inf"), 100.0))

    def test_sha256_image_deterministic(self):
        im1 = Image.new("RGB", (32, 32), (255, 255, 255))
        im2 = Image.new("RGB", (32, 32), (255, 255, 255))
        im3 = Image.new("RGB", (32, 32), (0, 0, 0))
        self.assertEqual(sha256_image(im1), sha256_image(im2))
        self.assertNotEqual(sha256_image(im1), sha256_image(im3))


if __name__ == "__main__":
    unittest.main()

