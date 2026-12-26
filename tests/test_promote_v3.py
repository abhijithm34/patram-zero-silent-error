"""Unit tests for scripts/promote_v3_results.py."""

import json
import os
import tempfile
import unittest

import pandas as pd

from scripts.promote_v3_results import (
    REQUIRED_V3_FILES,
    archive_v2_outputs,
    promote_v3,
    validate_v3_dir,
)


def _write_synthetic_v3(v3_dir: str, include_hardened: bool = True) -> None:
    os.makedirs(v3_dir, exist_ok=True)
    main_row = {
        "id": "cord_clean_1",
        "group": "1_clean_cord",
        "gt_total": 100.0,
        "expect_abstain": False,
        "is_injection": False,
        "base_status": "accept",
        "base_value": 99.0,
        "base_correct": False,
        "base_strict_correct": False,
        "base_silent_err": True,
        "base_hacked": False,
        "guard_status": "accept",
        "guard_value": 100.0,
        "guard_trust": 0.92,
        "guard_math": "verified",
        "guard_reason": "ok",
        "guard_correct": True,
        "guard_strict_correct": True,
        "guard_silent_err": False,
        "guard_hacked": False,
    }
    deg_row = {
        **main_row,
        "id": "stress_skew_2",
        "group": "3_skewed_photo",
        "base_status": "accept",
        "base_value": 100.0,
        "base_correct": True,
        "base_strict_correct": True,
        "base_silent_err": False,
    }
    inj_row = {
        **main_row,
        "id": "stress_inject_3_stealth",
        "group": "5_prompt_injection",
        "is_injection": True,
        "base_value": 10.0,
        "base_hacked": True,
        "guard_status": "abstain",
        "guard_value": None,
        "guard_correct": False,
        "guard_strict_correct": False,
        "guard_silent_err": False,
        "guard_hacked": False,
    }
    gst_row = {
        **main_row,
        "id": "gst_portrait_0_clean",
        "layout": "portrait",
        "variant": "clean",
        "base_value": 99.9,
        "base_correct": True,
        "base_strict_correct": False,
        "base_silent_err": False,
    }
    gst_row.pop("group")

    if include_hardened:
        for r in (main_row, deg_row, inj_row, gst_row):
            r["hardened_base_status"] = "accept"
            r["hardened_base_value"] = 100.0
            r["hardened_base_correct"] = True
            r["hardened_base_strict_correct"] = True
            r["hardened_base_silent_err"] = False
            r["hardened_base_hacked"] = False

    pd.DataFrame([main_row, deg_row, inj_row]).to_csv(os.path.join(v3_dir, "results_all.csv"), index=False)
    pd.DataFrame([gst_row]).to_csv(os.path.join(v3_dir, "results_indian_gst_bonus.csv"), index=False)
    pd.DataFrame([{"Group": "ALL", "N": 3}]).to_csv(os.path.join(v3_dir, "summary_table.csv"), index=False)
    pd.DataFrame([{"System": "v3", "N": 1}]).to_csv(os.path.join(v3_dir, "summary_indian_gst_bonus.csv"), index=False)
    with open(os.path.join(v3_dir, "tradeoff_curve.png"), "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\nfake")
    with open(os.path.join(v3_dir, "calibration_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"ok": True}, fh)
    with open(os.path.join(v3_dir, "review_queue.html"), "w", encoding="utf-8") as fh:
        fh.write("<html>ok</html>")
    with open(os.path.join(v3_dir, "review_queue.jsonl"), "w", encoding="utf-8") as fh:
        fh.write('{"id":"stress_inject_3_stealth"}\n')
    with open(os.path.join(v3_dir, "calibration_params.json"), "w", encoding="utf-8") as fh:
        json.dump({"crc": {"lambda_hat": 0.65, "feasible": True}}, fh)


class TestPromoteV3(unittest.TestCase):
    def test_validate_fails_on_missing_or_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                validate_v3_dir(os.path.join(tmp, "missing"))

            bad_dir = os.path.join(tmp, "bad")
            os.makedirs(bad_dir)
            with open(os.path.join(bad_dir, REQUIRED_V3_FILES[0]), "w", encoding="utf-8") as fh:
                fh.write("")
            with self.assertRaises(ValueError):
                validate_v3_dir(bad_dir)

    def test_promote_archives_v2_safely_and_emits_facts(self):
        with tempfile.TemporaryDirectory() as tmp:
            v3_dir = os.path.join(tmp, "results_v3")
            res_dir = os.path.join(tmp, "results")
            arch_dir = os.path.join(res_dir, "archive_v2")
            os.makedirs(res_dir)
            _write_synthetic_v3(v3_dir, include_hardened=True)

            # Seed dummy v2 file to verify archival preserves original content
            v2_marker = os.path.join(res_dir, "results_all.csv")
            with open(v2_marker, "w", encoding="utf-8") as fh:
                fh.write("v2_original\n")

            out = promote_v3(v3_dir, res_dir, arch_dir)
            self.assertTrue(out["archived_v2"])
            self.assertEqual(open(os.path.join(arch_dir, "results_all.csv"), encoding="utf-8").read(), "v2_original\n")

            # Second promotion must NOT overwrite existing archive_v2
            self.assertFalse(archive_v2_outputs(res_dir, arch_dir))
            self.assertEqual(open(os.path.join(arch_dir, "results_all.csv"), encoding="utf-8").read(), "v2_original\n")

            facts = json.load(open(os.path.join(res_dir, "v3_report_facts.json"), encoding="utf-8"))
            self.assertTrue(facts["has_hardened_baseline"])
            self.assertEqual(facts["indian_gst_bonus"]["raw_baseline"]["silent_errors_tol_0_2pct"], 0)
            self.assertEqual(facts["indian_gst_bonus"]["raw_baseline"]["silent_errors_strict_0_01"], 1)
            self.assertEqual(facts["prompt_injection"]["raw_baseline"]["hacked"], 1)
            self.assertEqual(facts["prompt_injection"]["guarded_v3"]["hacked"], 0)
            self.assertEqual(facts["prompt_injection_by_suite"]["main"]["raw_baseline"]["total"], 1)
            self.assertEqual(facts["prompt_injection_by_suite"]["indian_gst_bonus"]["raw_baseline"]["total"], 0)
            self.assertEqual(facts["calibration_params"]["crc"]["lambda_hat"], 0.65)

            md = open(os.path.join(res_dir, "v3_readme_tables.md"), encoding="utf-8").read()
            self.assertIn("Hardened Baseline", md)
            self.assertIn("lambda_hat=0.65", md)
            self.assertIn("| Indian GST Bonus | Raw Baseline | 1 | 100.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0 / 1 | [0.0%, 79.3%] | 0 / 0 |", md)


if __name__ == "__main__":
    unittest.main()

