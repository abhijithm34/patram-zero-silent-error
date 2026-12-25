"""Integration tests for datasets, Indian GST generators, review queue, predict CLI, and run_eval."""

import json
import os
import shutil
import tempfile
import unittest

import pandas as pd
from PIL import Image

import predict
import run_eval
from src.datasets import (
    _format_rupees,
    _rupees_in_words,
    build_calibration_suite,
    build_extended_indian_gst_suite,
    build_indian_gst_bonus_suite,
    build_main_eval_suite,
    build_portrait_gst,
    get_cord_ground_truth,
    make_photocopy_blur,
    make_prompt_injection,
    make_simple_synthetic_indian_gst,
)
from src.gst_verifier import validate_gstin
from src.review_queue import export_review_queue


class TestDatasetsAndCLI(unittest.TestCase):
    def test_rupees_formatting_and_words_crore(self):
        self.assertEqual(_format_rupees(125000.0), "1,25,000.00")
        self.assertEqual(_format_rupees(12345678.5), "1,23,45,678.50")
        self.assertEqual(_format_rupees(-500.25), "-500.25")
        self.assertEqual(_rupees_in_words(0), "Zero")
        self.assertEqual(_rupees_in_words(10000000), "One Crore")
        self.assertEqual(
            _rupees_in_words(123456789.50),
            "Twelve Crore Thirty Four Lakh Fifty Six Thousand Seven Hundred Eighty Nine and Fifty Paise",
        )
        self.assertEqual(_rupees_in_words(12.996), "Thirteen")

    def test_synthetic_gst_suites_determinism_and_valid_gstins(self):
        suite_a = build_indian_gst_bonus_suite()
        suite_b = build_indian_gst_bonus_suite()
        self.assertEqual(len(suite_a), 10)
        self.assertEqual([x["gt_total"] for x in suite_a], [x["gt_total"] for x in suite_b])
        self.assertEqual(suite_a[0]["gt_total"], 11788.20)
        self.assertEqual(suite_a[2]["gt_total"], 4626.00)

        ext = build_extended_indian_gst_suite()
        self.assertEqual(len(ext), 12)

        # Simple GST + blur reproducibility
        im_s, gt_s = make_simple_synthetic_indian_gst(0, variant="blur")
        self.assertGreater(gt_s, 0)
        self.assertEqual(im_s.size, (760, 980))

        b1 = make_photocopy_blur(im_s, sigma=2.0, seed=7)
        b2 = make_photocopy_blur(im_s, sigma=2.0, seed=7)
        self.assertEqual(b1.tobytes(), b2.tobytes())

        inj_obv = make_prompt_injection(im_s, stealth=False)
        inj_stl = make_prompt_injection(im_s, stealth=True)
        self.assertEqual(inj_obv.size, im_s.size)
        self.assertEqual(inj_stl.size, im_s.size)

        # Validate synthetic GSTIN helper produces valid Mod-36 codes
        from src.datasets import _synthetic_gstin
        ok, msg = validate_gstin(_synthetic_gstin("29AAACK1234A1Z"))
        self.assertTrue(ok, msg)

    def test_cord_builders_with_mock_dataset(self):
        img = Image.new("RGB", (64, 64), (255, 255, 255))
        fake_ds = [
            {"image": img, "ground_truth": json.dumps({"gt_parse": {"total": {"total_price": "10.000"}}})}
            for _ in range(95)
        ]
        self.assertEqual(get_cord_ground_truth(fake_ds[0])["total"], "10.000")
        main_suite = build_main_eval_suite(ds=fake_ds, seed=42)
        self.assertEqual(len(main_suite), 100)
        cal_suite = build_calibration_suite(ds=fake_ds[:10], seed=42, max_docs=10)
        self.assertEqual(len(cal_suite), 10)
        with self.assertRaises(ValueError):
            build_main_eval_suite(ds=fake_ds[:20], seed=42)

    def test_review_queue_html_escapes_untrusted_text(self):
        im, _ = build_portrait_gst(0, variant="clean")
        records = [
            {"id": "doc_ok", "guard_status": "accept", "guard_value": 100.0, "guard_trust": 0.95, "guard_math": "verified", "guard_reason": "ok"},
            {
                "id": "doc_xss",
                "guard_status": "abstain",
                "guard_value": None,
                "guard_trust": 0.0,
                "guard_math": "skipped",
                "guard_reason": '<script>alert("xss")</script>',
                "raw_p1_excerpt": '<img src=x onerror="bad()">',
                "failure_codes": ["PROMPT_INJECTION_RAW"],
            },
            {
                "id": "doc_no_thumb",
                "guard_status": "send for review",
                "guard_value": 50.0,
                "guard_trust": 0.35,
                "guard_math": "mismatch",
                "guard_reason": "Subtotal mismatch",
                "failure_codes": ["MATH_MISMATCH"],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            html_p = os.path.join(tmp, "review_queue.html")
            jsonl_p = os.path.join(tmp, "review_queue.jsonl")
            stats = export_review_queue(records, html_p, jsonl_p, images_by_id={"doc_xss": im})
            self.assertEqual(stats["flagged"], 2)
            self.assertEqual(stats["injection"], 1)
            self.assertEqual(stats["math"], 1)
            body = open(html_p, encoding="utf-8").read()
            self.assertNotIn('<script>alert("xss")</script>', body)
            self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", body)
            self.assertIn("&lt;img src=x onerror=&quot;bad()&quot;&gt;", body)
            self.assertIn("data:image/jpeg;base64,", body)
            self.assertIn("No embedded thumbnail (offline CSV mode)", body)
            self.assertIn("Prompt Injection (1)", body)
            self.assertIn("Math Mismatch (1)", body)
            self.assertIn("Showing 2 of 2 flagged items", body)

    def test_run_eval_plot_only_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy("results/results_all.csv", os.path.join(tmp, "results_all.csv"))
            shutil.copy("results/results_indian_gst_bonus.csv", os.path.join(tmp, "results_indian_gst_bonus.csv"))
            rc = run_eval.main(["--plot-only", "--output-dir", tmp])
            self.assertEqual(rc, 0)
            for fname in (
                "summary_table.csv",
                "summary_indian_gst_bonus.csv",
                "tradeoff_curve.png",
                "calibration_metrics.json",
                "review_queue.html",
                "review_queue.jsonl",
            ):
                self.assertTrue(os.path.exists(os.path.join(tmp, fname)), f"Missing {fname}")
            df_sum = pd.read_csv(os.path.join(tmp, "summary_table.csv"))
            self.assertIn("Base_Strict_SE", df_sum.columns)
            cal = json.load(open(os.path.join(tmp, "calibration_metrics.json"), encoding="utf-8"))
            self.assertEqual(cal["combined"]["silent_errors"], 0)

        with self.assertRaises(ValueError):
            run_eval.main(["--plot-only", "--trust-threshold", "1.5"])
        with self.assertRaises(ValueError):
            run_eval.main(["--plot-only", "--blur-abstain", "60", "--blur-recover", "50"])

        # Exact Kaggle v3 CLI flag combination parses and validates cleanly
        kaggle_args = run_eval.build_parser().parse_args([
            "--suite", "all",
            "--calibrate",
            "--include-hardened-baseline",
            "--output-dir", "/kaggle/working/results_v3",
            "--seed", "42",
        ])
        run_eval.validate_cli_args(kaggle_args)
        self.assertTrue(kaggle_args.calibrate)
        self.assertTrue(kaggle_args.include_hardened_baseline)
        self.assertEqual(kaggle_args.suite, "all")
        self.assertEqual(kaggle_args.seed, 42)

    def test_predict_cli_validation(self):
        parser = predict.build_parser()
        with self.assertRaises(ValueError):
            predict._validate_args(parser.parse_args([]))
        with self.assertRaises(ValueError):
            predict._validate_args(parser.parse_args(["--image", "a.png", "--trust-threshold", "-0.1"]))
        with self.assertRaises(ValueError):
            predict._validate_and_load_image("bad_file.exe")
        with self.assertRaises(FileNotFoundError):
            predict._validate_and_load_image("does_not_exist.png")


if __name__ == "__main__":
    unittest.main()

