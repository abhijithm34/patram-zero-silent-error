"""Unit tests for hardened math verifier (F3/F9) and Indian GST compliance engine."""

import unittest

from src.gst_verifier import (
    audit_indian_gst,
    compute_gstin_check_digit,
    parse_indian_amount_in_words,
    validate_gstin,
)
from src.math_verifier import verify_receipt_math, verify_receipt_math_detailed
from src.schemas import FailureCode, MathStatus


class TestMathVerifier(unittest.TestCase):
    def test_four_rules_and_gst_components(self):
        # Tax-exclusive subtotal
        st, _ = verify_receipt_math({"subtotal": "1000", "tax": "180"}, 1180.0)
        self.assertEqual(st, "verified")

        # Tax-exclusive using CGST + SGST components without direct `tax`
        st, _ = verify_receipt_math({"subtotal": "1000", "cgst": "90", "sgst": "90"}, 1180.0)
        self.assertEqual(st, "verified")

        # Tax-exclusive with explicit Round Off
        st, _ = verify_receipt_math({"subtotal": "3920.00", "igst": "705.60", "round_off": "+0.40"}, 4626.0)
        self.assertEqual(st, "verified")

        # Genuine Indonesian 10% tax-inclusive receipt (60000*0.10/1.10 = 5454.55 ≈ 5455)
        st, _ = verify_receipt_math({"subtotal": "60.000", "tax": "5.455"}, 60000.0)
        self.assertEqual(st, "verified")

        # Explicit tax_inclusive=True
        st, _ = verify_receipt_math({"subtotal": "1000", "tax": "180", "tax_inclusive": True}, 1000.0)
        self.assertEqual(st, "verified")

        # Cash paid duplicating total copied into discount must be ignored
        st, msg = verify_receipt_math({"subtotal": "60.000", "tax": "5.455", "discount": "60.000"}, 60000.0)
        self.assertEqual(st, "verified")
        self.assertIn("ignored discount", msg)

        # Line-item sum rule
        st, _ = verify_receipt_math({"items": ["250", "450", "300"], "tax": "180"}, 1180.0)
        self.assertEqual(st, "verified")

        # Tight 0.2% tolerance catches 61799 vs 62000
        st, _ = verify_receipt_math({"subtotal": "56181", "tax": "5618"}, 62000.0, rel_tol=0.002)
        self.assertEqual(st, "mismatch")

    def test_f3_tax_exclusive_ambiguity_rejected(self):
        # Copying Taxable Subtotal (1000) as total when separate 18% GST (180) is printed MUST fail!
        st, msg, codes = verify_receipt_math_detailed({"subtotal": "1000", "tax": "180"}, 1000.0)
        self.assertEqual(st, MathStatus.MISMATCH)
        self.assertIn(FailureCode.TAX_EXCLUSIVE_AMBIGUITY, codes)
        self.assertIn("ambiguity", msg.lower())

        # Explicit tax_inclusive=False rejects even if tax equals inclusive fraction
        st, _, codes = verify_receipt_math_detailed(
            {"subtotal": "60000", "tax": "5455", "tax_inclusive": False}, 60000.0
        )
        self.assertEqual(st, MathStatus.MISMATCH)
        self.assertIn(FailureCode.TAX_EXCLUSIVE_AMBIGUITY, codes)

    def test_f9_edge_cases(self):
        # String in `items` must NOT be iterated as characters ['1', '0', '0']
        st, _ = verify_receipt_math({"items": "100"}, 1.0)
        self.assertEqual(st, "skipped")

        # Legitimate 100% promo discount when total=0 must NOT be stripped
        st, _ = verify_receipt_math({"subtotal": "1000", "tax": "0", "discount": "1000"}, 0.0)
        self.assertEqual(st, "verified")

        # Missing / non-finite / invalid payload
        st, _, codes = verify_receipt_math_detailed({}, None)
        self.assertEqual(st, MathStatus.MISMATCH)
        self.assertIn(FailureCode.MATH_MISMATCH, codes)

        st, _ = verify_receipt_math({}, float("nan"))
        self.assertEqual(st, "mismatch")

        st, _ = verify_receipt_math("not-a-dict", 100.0)  # type: ignore[arg-type]
        self.assertEqual(st, "skipped")


class TestGSTVerifier(unittest.TestCase):
    def test_gstin_mod36_validation(self):
        prefix = "29AAACK1234A1Z"
        valid_gstin = prefix + compute_gstin_check_digit(prefix)
        ok, msg = validate_gstin(valid_gstin)
        self.assertTrue(ok, msg)

        bad_char = "0" if valid_gstin[-1] != "0" else "1"
        ok_bad, _ = validate_gstin(prefix + bad_char)
        self.assertFalse(ok_bad)

        # Invalid state code 00
        bad_state = "00AAACK1234A1Z"
        ok_st, _ = validate_gstin(bad_state + compute_gstin_check_digit(bad_state))
        self.assertFalse(ok_st)

        self.assertFalse(validate_gstin("NOT-A-GSTIN")[0])
        self.assertFalse(validate_gstin(None)[0])
        with self.assertRaises(ValueError):
            compute_gstin_check_digit("SHORT")

    def test_parse_indian_amount_in_words(self):
        self.assertAlmostEqual(
            parse_indian_amount_in_words(
                "Indian Rupees Eleven Thousand Seven Hundred Eighty Eight and Twenty Paise Only"
            ),
            11788.20,
        )
        self.assertAlmostEqual(
            parse_indian_amount_in_words("RUPEES FOUR THOUSAND SIX HUNDRED TWENTY SIX ONLY"),
            4626.0,
        )
        self.assertAlmostEqual(
            parse_indian_amount_in_words(
                "Rs. Twelve Crore Thirty-Four Lakh Fifty-Six Thousand Seven Hundred Eighty-Nine and Fifty Paise Only"
            ),
            123456789.50,
        )
        self.assertAlmostEqual(
            parse_indian_amount_in_words("One Hundred and Fifty Only"),
            150.0,
        )
        self.assertAlmostEqual(
            parse_indian_amount_in_words("Fifty Paise Only"),
            0.50,
        )
        self.assertIsNone(parse_indian_amount_in_words(""))
        self.assertIsNone(parse_indian_amount_in_words("Some random gibberish text"))
        self.assertIsNone(parse_indian_amount_in_words("One Hundred and Two Hundred Paise Only"))
        self.assertIsNone(parse_indian_amount_in_words("Ten Paise Extra Words"))

    def test_audit_indian_gst_checks(self):
        # Non-GST receipt
        self.assertFalse(audit_indian_gst({"subtotal": "100", "tax": "10"}, 110.0).is_gst_invoice)

        # Clean intrastate GST
        prefix = "29AAACK1234A1Z"
        gstin = prefix + compute_gstin_check_digit(prefix)
        res = audit_indian_gst(
            {
                "subtotal": "9990.00",
                "cgst": "899.10",
                "sgst": "899.10",
                "gstin": gstin,
                "amount_in_words": "Indian Rupees Eleven Thousand Seven Hundred Eighty Eight and Twenty Paise Only",
            },
            11788.20,
        )
        self.assertTrue(res.is_gst_invoice)
        self.assertTrue(res.gstin_valid)
        self.assertTrue(res.tax_structure_ok)
        self.assertTrue(res.words_match)
        self.assertEqual(res.warnings, [])

        # Both CGST/SGST and IGST -> invalid tax structure
        res_both = audit_indian_gst({"subtotal": "1000", "cgst": "90", "sgst": "90", "igst": "180"}, 1360.0)
        self.assertFalse(res_both.tax_structure_ok)

        # CGST != SGST -> invalid
        res_asym = audit_indian_gst({"subtotal": "1000", "cgst": "90", "sgst": "50"}, 1140.0)
        self.assertFalse(res_asym.tax_structure_ok)

        # Abnormal rate > 28% and abnormal round_off > 1.0 and words mismatch
        res_bad = audit_indian_gst(
            {
                "subtotal": "1000",
                "igst": "350",
                "round_off": "+5.00",
                "gstin": "29AAACK1234A1Z0",
                "amount_in_words": "Rupees One Thousand Only",
            },
            1355.0,
        )
        self.assertFalse(res_bad.tax_structure_ok)
        self.assertFalse(res_bad.round_off_ok)
        self.assertFalse(res_bad.gstin_valid)
        self.assertFalse(res_bad.words_match)


if __name__ == "__main__":
    unittest.main()

