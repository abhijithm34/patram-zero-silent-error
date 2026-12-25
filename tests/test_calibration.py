"""Unit tests for Wilson CI, selective risk bound, ECE, Brier, AURC, Platt, and CRC."""

import os
import tempfile
import unittest

import numpy as np

from src.calibration import (
    apply_platt_scaler,
    compute_aurc,
    compute_brier_score,
    compute_ece,
    conformal_risk_control_threshold,
    fit_platt_scaler,
    save_calibration_report,
    selective_risk_bound,
    wilson_ci,
)


class TestCalibration(unittest.TestCase):
    def test_wilson_ci_known_values(self):
        lo0, hi0 = wilson_ci(0, 65)
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, 0.0558, places=3)

        lo_g, hi_g = wilson_ci(0, 5)
        self.assertEqual(lo_g, 0.0)
        self.assertAlmostEqual(hi_g, 0.4345, places=3)

        lo_mid, hi_mid = wilson_ci(50, 100)
        self.assertAlmostEqual(lo_mid, 0.4038, places=3)
        self.assertAlmostEqual(hi_mid, 0.5962, places=3)

        self.assertEqual(wilson_ci(0, 0), (0.0, 1.0))
        lo_90, hi_90 = wilson_ci(10, 20, confidence=0.90)
        lo_80, hi_80 = wilson_ci(10, 20, confidence=0.80)
        self.assertLess(hi_80 - lo_80, hi_90 - lo_90)
        with self.assertRaises(ValueError):
            wilson_ci(6, 5)

    def test_selective_risk_bound(self):
        b0 = selective_risk_bound(0, 65, delta=0.05)
        # Analytical: (1 - p)^65 = 0.05 -> p = 1 - 0.05^(1/65) ≈ 0.0450
        self.assertAlmostEqual(b0, 1.0 - 0.05 ** (1.0 / 65.0), places=3)
        self.assertEqual(selective_risk_bound(0, 0), 1.0)
        self.assertEqual(selective_risk_bound(5, 5), 1.0)

    def test_ece_brier_aurc_and_platt(self):
        probs = [0.9, 0.9, 0.8, 0.2, 0.1]
        labels = [1, 1, 1, 0, 0]
        self.assertGreaterEqual(compute_ece(probs, labels), 0.0)
        self.assertLess(compute_brier_score(probs, labels), 0.05)

        aurc, cov, risk = compute_aurc(probs, [bool(x) for x in labels])
        self.assertEqual(len(cov), 5)
        self.assertEqual(risk[0], 0.0)
        self.assertGreaterEqual(aurc, 0.0)

        # Empty eligible mask
        aurc_e, _, _ = compute_aurc(probs, [True] * 5, eligible_mask=[False] * 5)
        self.assertEqual(aurc_e, 0.0)

        params = fit_platt_scaler(probs, labels)
        self.assertGreater(apply_platt_scaler(0.95, params), apply_platt_scaler(0.05, params))

    def test_conformal_risk_control_monotonicity(self):
        scores = np.linspace(0.0, 1.0, 100)
        correct = scores >= 0.40
        eligible = np.ones(100, dtype=bool)
        out = conformal_risk_control_threshold(scores, correct, eligible, alpha=0.05)
        self.assertTrue(out["feasible"])
        self.assertGreaterEqual(out["lambda_hat"], 0.35)
        self.assertLessEqual(out["crc_upper_bound"], 0.05)

        # Tiny n=5 cannot achieve alpha=0.05 because 1/(5+1) = 0.167 > 0.05
        out_tiny = conformal_risk_control_threshold([0.9] * 5, [True] * 5, [True] * 5, alpha=0.05)
        self.assertFalse(out_tiny["feasible"])
        self.assertEqual(out_tiny["lambda_hat"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = save_calibration_report(out, tmp)
            self.assertTrue(os.path.exists(p))


if __name__ == "__main__":
    unittest.main()

