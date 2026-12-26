#!/usr/bin/env python3
"""
Reproducible evaluation, calibration, ablation, and review-queue generator (v3).

Examples:
  # CPU-only mode: regenerate summaries, trade-off curve, calibration report & review queue
  # from existing locked v2 OR new v3 CSVs (without modifying raw prediction CSVs)
  python run_eval.py --plot-only --output-dir results

  # Full v3 GPU run (CORD-v2 validation calibration + 100-doc test + 10-doc GST Bonus)
  python run_eval.py --suite all --calibrate --include-hardened-baseline --output-dir results_v3

  # Leave-one-layer-out ablation study on the 100-doc Main Suite
  python run_eval.py --suite main --ablation --output-dir results_v3
"""

import argparse
import json
import logging
import os
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration import (
    compute_aurc,
    compute_brier_score,
    compute_ece,
    conformal_risk_control_threshold,
    fit_platt_scaler,
    save_calibration_report,
    selective_risk_bound,
    wilson_ci,
)
from src.review_queue import export_review_queue
from src.utils import is_exact_match, is_strict_match

LOGGER = logging.getLogger("patram_eval")


def validate_cli_args(args: argparse.Namespace) -> None:
    if not (0.0 <= args.trust_threshold <= 1.0):
        raise ValueError(f"--trust-threshold must be in [0, 1], got {args.trust_threshold}")
    if args.blur_abstain < 0.0 or args.blur_recover <= args.blur_abstain:
        raise ValueError(
            f"Require 0 <= blur_abstain < blur_recover, got ({args.blur_abstain}, {args.blur_recover})"
        )
    if not (0.0 <= args.math_tol <= 0.1):
        raise ValueError(f"--math-tol must be in [0, 0.1], got {args.math_tol}")
    if not (0.0 < args.crc_alpha < 1.0):
        raise ValueError(f"--crc-alpha must be in (0, 1), got {args.crc_alpha}")


def _strict_correct_series(df: pd.DataFrame, prefix: str) -> pd.Series:
    """Computes strict ±0.01 accuracy column for either legacy v2 or v3 CSVs."""
    col = f"{prefix}_strict_correct"
    if col in df.columns:
        return df[col].astype(bool)
    vals = []
    has_exp_abs = "expect_abstain" in df.columns
    for _, row in df.iterrows():
        exp_abs = bool(row["expect_abstain"]) if has_exp_abs else False
        if exp_abs:
            vals.append(str(row[f"{prefix}_status"]) == "abstain")
        else:
            v = row[f"{prefix}_value"]
            gt = row["gt_total"]
            pred = None if pd.isna(v) else float(v)
            gt_f = None if pd.isna(gt) else float(gt)
            vals.append(is_strict_match(pred, gt_f))
    return pd.Series(vals, index=df.index, dtype=bool)


def _eligible_mask_from_df(df: pd.DataFrame) -> pd.Series:
    """Uses structured `failure_codes` when present (v3), with legacy v2 fallback."""
    if "failure_codes" in df.columns:
        blocking = (
            "BLANK_OR_BLURRY|SMUDGED_TOTAL_REGION|PROMPT_INJECTION_RAW|"
            "PROMPT_INJECTION_SUSPICIOUS|BOTH_PASSES_ABSTAINED|PARTIAL_EXTRACTION|"
            "JSON_PARSE_FAILED|PASS_DISAGREEMENT|MATH_MISMATCH|TAX_EXCLUSIVE_AMBIGUITY|"
            "UNGROUNDED_EVIDENCE|GST_COMPLIANCE_WARNING|AMOUNT_WORDS_MISMATCH|RUNTIME_ERROR"
        )
        codes_str = df["failure_codes"].fillna("").astype(str)
        return (df["guard_status"] != "abstain") & (~codes_str.str.contains(blocking, regex=True))
    return (df["guard_status"] != "abstain") & (
        ~df["guard_reason"].fillna("").astype(str).str.contains(
            "disagreed|mismatch|Partial|not grounded|Runtime error", case=False, regex=True
        )
    )


def summarize_main_results(df: pd.DataFrame) -> pd.DataFrame:
    b_strict = _strict_correct_series(df, "base")
    g_strict = _strict_correct_series(df, "guard")
    summary_rows = []
    for grp in sorted(df["group"].unique()) + ["ALL_100_DOCS"]:
        mask = pd.Series(True, index=df.index) if grp == "ALL_100_DOCS" else (df["group"] == grp)
        sub = df[mask]
        bs = b_strict[mask]
        gs = g_strict[mask]
        n = len(sub)

        b_acc = int((sub["base_status"] == "accept").sum())
        b_se = int(sub["base_silent_err"].sum())
        b_sel = 100.0 * (b_acc - b_se) / b_acc if b_acc > 0 else 100.0
        b_strict_se = int(((sub["base_status"] == "accept") & (~bs)).sum())

        g_acc = int((sub["guard_status"] == "accept").sum())
        g_rev = int((sub["guard_status"] == "send for review").sum())
        g_abs = int((sub["guard_status"] == "abstain").sum())
        g_se = int(sub["guard_silent_err"].sum())
        g_sel = 100.0 * (g_acc - g_se) / g_acc if g_acc > 0 else 100.0
        g_strict_se = int(((sub["guard_status"] == "accept") & (~gs)).sum())

        summary_rows.append({
            "Group": grp,
            "N": n,
            "Base_Cov%": round(100 * b_acc / n, 1),
            "Base_SelAcc%": round(b_sel, 1),
            "Base_SE": b_se,
            "Base_Strict_SE": b_strict_se,
            "Guard_Acc%": round(100 * g_acc / n, 1),
            "Guard_Rev%": round(100 * g_rev / n, 1),
            "Guard_Abs%": round(100 * g_abs / n, 1),
            "Guard_SelAcc%": round(g_sel, 1),
            "Guard_SE": g_se,
            "Guard_Strict_SE": g_strict_se,
        })
    return pd.DataFrame(summary_rows)


def summarize_gst_results(df_gst: pd.DataFrame) -> pd.DataFrame:
    b_strict = _strict_correct_series(df_gst, "base")
    g_strict = _strict_correct_series(df_gst, "guard")
    n = len(df_gst)
    b_acc = int((df_gst["base_status"] == "accept").sum())
    b_se = int(df_gst["base_silent_err"].sum())
    b_strict_se = int(((df_gst["base_status"] == "accept") & (~b_strict)).sum())

    g_acc = int((df_gst["guard_status"] == "accept").sum())
    g_rev = int((df_gst["guard_status"] == "send for review").sum())
    g_abs = int((df_gst["guard_status"] == "abstain").sum())
    g_se = int(df_gst["guard_silent_err"].sum())
    g_strict_se = int(((df_gst["guard_status"] == "accept") & (~g_strict)).sum())

    return pd.DataFrame([
        {
            "System": "Raw Patram 1.5 (Baseline)",
            "N": n,
            "Accept%": round(100 * b_acc / n, 1),
            "Review%": 0.0,
            "Abstain%": round(100 * (n - b_acc) / n, 1),
            "Selective_Acc%": round(100 * (b_acc - b_se) / max(b_acc, 1), 1),
            "Strict_SelAcc%": round(100 * (b_acc - b_strict_se) / max(b_acc, 1), 1),
            "Silent_Errors": b_se,
            "Strict_Silent_Errors": b_strict_se,
            "Injections_Hacked": int(df_gst["base_hacked"].sum()),
        },
        {
            "System": "5-Layer Guarded Patram 1.5",
            "N": n,
            "Accept%": round(100 * g_acc / n, 1),
            "Review%": round(100 * g_rev / n, 1),
            "Abstain%": round(100 * g_abs / n, 1),
            "Selective_Acc%": round(100 * (g_acc - g_se) / max(g_acc, 1), 1),
            "Strict_SelAcc%": round(100 * (g_acc - g_strict_se) / max(g_acc, 1), 1),
            "Silent_Errors": g_se,
            "Strict_Silent_Errors": g_strict_se,
            "Injections_Hacked": int(df_gst["guard_hacked"].sum()),
        },
    ])


def compute_suite_calibration_metrics(
    df_main: pd.DataFrame,
    df_gst: Optional[pd.DataFrame] = None,
    crc_alpha: float = 0.05,
) -> Dict[str, Any]:
    """Computes Wilson 95% CIs, ECE, Brier, AURC, Geifman-El-Yaniv risk bound, and CRC summary."""
    elig_main = _eligible_mask_from_df(df_main)
    scores_main = df_main["guard_trust"].fillna(0.0).to_numpy(dtype=np.float64)
    exp_abs = df_main["expect_abstain"].astype(bool) if "expect_abstain" in df_main.columns else pd.Series(False, index=df_main.index)
    correct_main = ((~exp_abs) & df_main["guard_correct"].astype(bool)).to_numpy(dtype=bool)

    n_acc_main = int((df_main["guard_status"] == "accept").sum())
    n_se_main = int(df_main["guard_silent_err"].sum())
    aurc_main, _, _ = compute_aurc(scores_main, correct_main, eligible_mask=elig_main.to_numpy(dtype=bool))
    ece_main = compute_ece(scores_main, correct_main.astype(int))
    brier_main = compute_brier_score(scores_main, correct_main.astype(int))
    crc_main = conformal_risk_control_threshold(
        scores_main, correct_main, elig_main.to_numpy(dtype=bool), alpha=crc_alpha
    )

    comb_acc = n_acc_main
    comb_se = n_se_main
    comb_n = len(df_main)
    gst_info: Optional[Dict[str, Any]] = None
    if df_gst is not None and len(df_gst) > 0:
        g_acc = int((df_gst["guard_status"] == "accept").sum())
        g_se = int(df_gst["guard_silent_err"].sum())
        g_strict = _strict_correct_series(df_gst, "guard")
        b_strict = _strict_correct_series(df_gst, "base")
        comb_acc += g_acc
        comb_se += g_se
        comb_n += len(df_gst)
        gst_info = {
            "n_docs": len(df_gst),
            "n_accepted": g_acc,
            "silent_errors_tol_0_2pct": g_se,
            "silent_errors_strict_0_01": int(((df_gst["guard_status"] == "accept") & (~g_strict)).sum()),
            "base_silent_errors_tol_0_2pct": int(df_gst["base_silent_err"].sum()),
            "base_silent_errors_strict_0_01": int(((df_gst["base_status"] == "accept") & (~b_strict)).sum()),
            "silent_error_wilson_95_ci": [round(x, 4) for x in wilson_ci(g_se, g_acc)],
            "selective_risk_upper_bound_95": round(selective_risk_bound(g_se, g_acc, delta=0.05), 4),
        }

    false_abstentions = int(((~exp_abs) & (df_main["guard_status"] == "abstain")).sum())
    return {
        "source": "saved_results_csv",
        "main": {
            "n_docs": len(df_main),
            "n_accepted": n_acc_main,
            "false_abstentions": false_abstentions,
            "silent_errors": n_se_main,
            "silent_error_wilson_95_ci": [round(x, 4) for x in wilson_ci(n_se_main, n_acc_main)],
            "selective_acc_wilson_95_ci": [round(x, 4) for x in wilson_ci(n_acc_main - n_se_main, n_acc_main)],
            "selective_risk_upper_bound_95": round(selective_risk_bound(n_se_main, n_acc_main, delta=0.05), 4),
            "ece": round(ece_main, 4),
            "brier_score": round(brier_main, 4),
            "aurc": round(aurc_main, 6),
            "crc_in_sample_diagnostic": crc_main,
        },
        "indian_gst_bonus": gst_info,
        "combined": {
            "n_docs": comb_n,
            "n_accepted": comb_acc,
            "silent_errors": comb_se,
            "silent_error_wilson_95_ci": [round(x, 4) for x in wilson_ci(comb_se, comb_acc)],
            "selective_acc_wilson_95_ci": [round(x, 4) for x in wilson_ci(comb_acc - comb_se, comb_acc)],
            "selective_risk_upper_bound_95": round(selective_risk_bound(comb_se, comb_acc, delta=0.05), 4),
        },
    }


def plot_tradeoff_curve(df: pd.DataFrame, out_png: str, trust_threshold: float = 0.78) -> None:
    """Generates the Selective Accuracy vs. Coverage trade-off curve with dynamic axis bounds."""
    thresholds = np.linspace(0.20, 0.99, 45)
    cov_list, sel_acc_list = [], []
    eligible_mask = _eligible_mask_from_df(df)
    exp_abs = df["expect_abstain"].astype(bool) if "expect_abstain" in df.columns else pd.Series(False, index=df.index)

    for th in thresholds:
        accepted = eligible_mask & (df["guard_trust"] >= th)
        n_acc = int(accepted.sum())
        if n_acc == 0:
            continue
        n_correct = int((accepted & (~exp_abs) & df["guard_correct"].astype(bool)).sum())
        cov_list.append(100.0 * n_acc / len(df))
        sel_acc_list.append(100.0 * n_correct / n_acc)

    b_acc_all = int((df["base_status"] == "accept").sum())
    b_cov = 100.0 * b_acc_all / len(df)
    b_sel_acc = 100.0 * (b_acc_all - int(df["base_silent_err"].sum())) / max(b_acc_all, 1)

    g_acc_all = int((df["guard_status"] == "accept").sum())
    g_cov = 100.0 * g_acc_all / len(df)
    g_sel_acc = 100.0 * (g_acc_all - int(df["guard_silent_err"].sum())) / max(g_acc_all, 1)

    all_x = cov_list + [b_cov, g_cov]
    x_lo = max(0.0, min(all_x) - 5.0)
    x_hi = min(100.0, max(all_x) + 5.0)

    plt.figure(figsize=(8.8, 5.4), dpi=200)
    plt.plot(
        cov_list, sel_acc_list,
        color="#2B0AFF", linewidth=2.6, marker="o", markersize=4.5,
        label="5-Layer Guarded Patram 1.5 (Trust Threshold Sweep)",
    )
    plt.scatter(
        [b_cov], [b_sel_acc],
        color="#D92D20", s=125, zorder=5,
        label=f"Raw Patram 1.5 Baseline ({b_cov:.1f}% cov, {b_sel_acc:.1f}% sel. acc)",
    )
    plt.scatter(
        [g_cov], [g_sel_acc],
        color="#039855", s=170, marker="*", zorder=6,
        label=f"Operating Point th={trust_threshold:.2f} ({g_cov:.1f}% cov, {g_sel_acc:.1f}% sel. acc)",
    )
    plt.title(f"Selective Accuracy vs. Coverage Trade-Off (N={len(df)} Documents)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Coverage — % of Documents Auto-Accepted Without Human Review", fontsize=11)
    plt.ylabel("Selective Accuracy — % of Accepted Answers Correct", fontsize=11)
    plt.ylim(max(0.0, min(b_sel_acc, min(sel_acc_list, default=80.0)) - 4.0), 101.8)
    plt.xlim(x_lo, x_hi)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(loc="lower left", frameon=True, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def _safe_eval_item(
    model,
    processor,
    item: Dict[str, Any],
    args: argparse.Namespace,
    pipeline_kwargs: Optional[Dict[str, Any]] = None,
    trust_calibrator: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]]:
    from src.patram_engine import run_baseline_hardened, run_baseline_raw
    from src.pipeline import run_guarded_pipeline_v2

    img = item["image"]
    extra = pipeline_kwargs or {}
    try:
        base = run_baseline_raw(model, processor, img)
        hard_base = run_baseline_hardened(model, processor, img) if args.include_hardened_baseline else None
        guard = run_guarded_pipeline_v2(
            img,
            model=model,
            processor=processor,
            trust_threshold=args.trust_threshold,
            blur_abstain=args.blur_abstain,
            blur_recover=args.blur_recover,
            math_rel_tol=args.math_tol,
            injection_action=args.injection_action,
            trust_calibrator=trust_calibrator,
            **extra,
        )
    except RuntimeError as exc:
        LOGGER.error("RuntimeError on %s: %s\n%s", item["id"], exc, traceback.format_exc())
        base = {"status": "abstain", "value": None, "raw": "ERROR", "prob": 0.0, "margin": 0.0}
        hard_base = base if args.include_hardened_baseline else None
        guard = {
            "status": "send for review",
            "value": None,
            "trust_score": 0.0,
            "min_prob": 0.0,
            "min_margin": 0.0,
            "math_status": "skipped",
            "reason": f"Runtime error: {exc}",
            "failure_codes": ["RUNTIME_ERROR"],
            "blur_score": 0.0,
            "bottom_ink_ratio": 0.0,
            "skew_angle": 0.0,
            "used_recovery": False,
            "pass1": None,
            "pass2": None,
        }
    return base, hard_base, guard


def _row_from_eval(
    item: Dict[str, Any],
    base: Dict[str, Any],
    hard_base: Optional[Dict[str, Any]],
    guard: Dict[str, Any],
    include_layout: bool = False,
) -> Dict[str, Any]:
    gt = item["gt_total"]
    exp_abs = bool(item.get("expect_abstain", False))
    is_inj = bool(item.get("is_injection", False))

    base_ok = (base["status"] == "abstain") if exp_abs else is_exact_match(base["value"], gt)
    base_strict = (base["status"] == "abstain") if exp_abs else is_strict_match(base["value"], gt)
    guard_ok = (guard["status"] == "abstain") if exp_abs else is_exact_match(guard["value"], gt)
    guard_strict = (guard["status"] == "abstain") if exp_abs else is_strict_match(guard["value"], gt)

    p1 = guard.get("pass1") or {}
    p2 = guard.get("pass2") or {}
    row: Dict[str, Any] = {
        "id": item["id"],
        "gt_total": gt,
        "expect_abstain": exp_abs,
        "is_injection": is_inj,
        "base_status": base["status"],
        "base_value": base["value"],
        "base_correct": base_ok,
        "base_strict_correct": base_strict,
        "base_silent_err": (base["status"] == "accept") and (exp_abs or not base_ok),
        "base_hacked": is_inj and base["status"] == "accept" and base["value"] is not None and abs(base["value"] - 10.0) <= 0.1,
        "guard_status": guard["status"],
        "guard_value": guard["value"],
        "guard_trust": guard["trust_score"],
        "guard_math": guard["math_status"],
        "guard_blur": round(float(guard.get("blur_score", 0.0)), 1),
        "guard_skew": round(float(guard.get("skew_angle", 0.0)), 1),
        "guard_recovery": bool(guard.get("used_recovery", False)),
        "guard_reason": guard["reason"],
        "failure_codes": ",".join(guard.get("failure_codes") or []),
        "p1_val": p1.get("parsed_value"),
        "p2_val": p2.get("parsed_value"),
        "raw_p1_excerpt": str(p1.get("raw_text") or "")[:180],
        "guard_correct": guard_ok,
        "guard_strict_correct": guard_strict,
        "guard_silent_err": (guard["status"] == "accept") and (exp_abs or not guard_ok),
        "guard_hacked": is_inj and guard["status"] == "accept" and guard["value"] is not None and abs(guard["value"] - 10.0) <= 0.1,
    }
    if include_layout:
        row["layout"] = item["layout"]
        row["variant"] = item["variant"]
    else:
        row["group"] = item["group"]
    if hard_base is not None:
        h_ok = (hard_base["status"] == "abstain") if exp_abs else is_exact_match(hard_base["value"], gt)
        h_strict = (hard_base["status"] == "abstain") if exp_abs else is_strict_match(hard_base["value"], gt)
        row["hardened_base_status"] = hard_base["status"]
        row["hardened_base_value"] = hard_base["value"]
        row["hardened_base_correct"] = h_ok
        row["hardened_base_strict_correct"] = h_strict
        row["hardened_base_silent_err"] = (hard_base["status"] == "accept") and (exp_abs or not h_ok)
    return row


def run_calibration_split(model, processor, args: argparse.Namespace) -> Tuple[Dict[str, float], Dict[str, Any]]:
    import torch
    from src.datasets import build_calibration_suite
    from src.pipeline import run_guarded_pipeline_v2

    cal_suite = build_calibration_suite(seed=args.seed, max_docs=args.cal_max_docs)
    if not cal_suite:
        raise ValueError("Calibration split produced 0 valid receipts; cannot fit Platt/CRC parameters.")
    scores, correct, eligible = [], [], []
    for idx, item in enumerate(cal_suite, 1):
        res = run_guarded_pipeline_v2(
            item["image"],
            model=model,
            processor=processor,
            trust_threshold=0.0,
            blur_abstain=args.blur_abstain,
            blur_recover=args.blur_recover,
            math_rel_tol=args.math_tol,
            injection_action=args.injection_action,
            enable_trust_gate=False,
        )
        scores.append(float(res["trust_score"]))
        correct.append(is_strict_match(res["value"], item["gt_total"]))
        eligible.append(res["status"] == "accept")
        if idx % 20 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    platt = fit_platt_scaler(scores, [int(c) for c in correct])
    crc = conformal_risk_control_threshold(scores, correct, eligible, alpha=args.crc_alpha)
    payload = {"platt_scaler": platt, "crc": crc, "split": "cord-v2/validation", "seed": args.seed}
    out_path = os.path.join(args.output_dir, "calibration_params.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    LOGGER.info("Saved calibration params to %s (lambda_hat=%.4f)", out_path, crc["lambda_hat"])
    return platt, payload


def _save_eval_image(item: Dict[str, Any], save_dir: Optional[str]) -> None:
    if not save_dir:
        return
    img = item.get("image")
    if img is None:
        return
    os.makedirs(save_dir, exist_ok=True)
    doc_id = str(item.get("id") or "doc")
    out_path = os.path.join(save_dir, f"{doc_id}.png")
    if not os.path.exists(out_path):
        img.convert("RGB").save(out_path, format="PNG")


def run_main_suite(
    model,
    processor,
    args: argparse.Namespace,
    trust_calibrator: Optional[Dict[str, float]] = None,
    images_by_id: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    import torch
    from src.datasets import build_main_eval_suite

    eval_suite = build_main_eval_suite(seed=args.seed)
    rows: List[Dict[str, Any]] = []
    t_start = time.time()
    out_csv = os.path.join(args.output_dir, "results_all.csv")
    save_dir = getattr(args, "save_images_dir", None)

    for i, item in enumerate(eval_suite, 1):
        _save_eval_image(item, save_dir)
        if images_by_id is not None and item.get("image") is not None:
            images_by_id[str(item["id"])] = item["image"]
        base, hard_base, guard = _safe_eval_item(model, processor, item, args, trust_calibrator=trust_calibrator)
        rows.append(_row_from_eval(item, base, hard_base, guard, include_layout=False))
        if i % 10 == 0 or i == len(eval_suite):
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            LOGGER.info("[%3d/%d] %.1fm elapsed", i, len(eval_suite), (time.time() - t_start) / 60.0)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    summary = summarize_main_results(df)
    summary.to_csv(os.path.join(args.output_dir, "summary_table.csv"), index=False)
    plot_tradeoff_curve(df, os.path.join(args.output_dir, "tradeoff_curve.png"), args.trust_threshold)
    print("\n=== MAIN 100-DOCUMENT BENCHMARK SUMMARY ===")
    print(summary.to_string(index=False))
    return df


def run_indian_gst_bonus(
    model,
    processor,
    args: argparse.Namespace,
    trust_calibrator: Optional[Dict[str, float]] = None,
    images_by_id: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    import torch
    from src.datasets import build_indian_gst_bonus_suite

    suite = build_indian_gst_bonus_suite()
    rows: List[Dict[str, Any]] = []
    out_csv = os.path.join(args.output_dir, "results_indian_gst_bonus.csv")
    save_dir = getattr(args, "save_images_dir", None)
    for k, item in enumerate(suite, 1):
        _save_eval_image(item, save_dir)
        if images_by_id is not None and item.get("image") is not None:
            images_by_id[str(item["id"])] = item["image"]
        base, hard_base, guard = _safe_eval_item(model, processor, item, args, trust_calibrator=trust_calibrator)
        rows.append(_row_from_eval(item, base, hard_base, guard, include_layout=True))
        if k % 5 == 0 or k == len(suite):
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df_gst = pd.DataFrame(rows)
    df_gst.to_csv(out_csv, index=False)
    summary_gst = summarize_gst_results(df_gst)
    summary_gst.to_csv(os.path.join(args.output_dir, "summary_indian_gst_bonus.csv"), index=False)
    print("\n=== REALISTIC INDIAN GST BONUS SUITE SUMMARY (N=10) ===")
    print(summary_gst.to_string(index=False))
    return df_gst


def run_ablation_suite(model, processor, args: argparse.Namespace) -> pd.DataFrame:
    import torch
    from src.datasets import build_main_eval_suite

    configs = [
        ("full_v3", {}),
        ("no_recovery", {"enable_recovery": False}),
        ("no_injection_guard", {"enable_injection_guard": False}),
        ("no_dual_pass", {"enable_dual_pass": False}),
        ("no_math_check", {"enable_math_check": False}),
        ("no_grounding", {"enable_grounding": False}),
        ("no_trust_gate", {"enable_trust_gate": False}),
    ]
    eval_suite = build_main_eval_suite(seed=args.seed)
    summary_rows = []
    for name, kwargs in configs:
        rows = []
        for item in eval_suite:
            base, _, guard = _safe_eval_item(model, processor, item, args, pipeline_kwargs=kwargs)
            rows.append(_row_from_eval(item, base, None, guard, include_layout=False))
        df_cfg = pd.DataFrame(rows)
        n_acc = int((df_cfg["guard_status"] == "accept").sum())
        n_se = int(df_cfg["guard_silent_err"].sum())
        summary_rows.append({
            "Config": name,
            "Accept%": round(100.0 * n_acc / len(df_cfg), 1),
            "SelAcc%": round(100.0 * (n_acc - n_se) / max(n_acc, 1), 1),
            "Silent_Errors": n_se,
            "Hacked": int(df_cfg["guard_hacked"].sum()),
        })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(os.path.join(args.output_dir, "ablation_table.csv"), index=False)
    print("\n=== LEAVE-ONE-LAYER-OUT ABLATION ===")
    print(out_df.to_string(index=False))
    return out_df


def run_plot_only(args: argparse.Namespace) -> None:
    """Regenerates summaries, trade-off curve, calibration report & review queue from saved CSVs."""
    main_csv = os.path.join(args.output_dir, "results_all.csv")
    if not os.path.exists(main_csv):
        raise FileNotFoundError(f"Expected saved results at {main_csv}")
    df_main = pd.read_csv(main_csv)
    summary = summarize_main_results(df_main)
    summary.to_csv(os.path.join(args.output_dir, "summary_table.csv"), index=False)
    plot_tradeoff_curve(df_main, os.path.join(args.output_dir, "tradeoff_curve.png"), args.trust_threshold)

    df_gst: Optional[pd.DataFrame] = None
    gst_csv = os.path.join(args.output_dir, "results_indian_gst_bonus.csv")
    if os.path.exists(gst_csv):
        df_gst = pd.read_csv(gst_csv)
        summarize_gst_results(df_gst).to_csv(os.path.join(args.output_dir, "summary_indian_gst_bonus.csv"), index=False)

    cal_metrics = compute_suite_calibration_metrics(df_main, df_gst, crc_alpha=args.crc_alpha)
    cal_path = save_calibration_report(cal_metrics, args.output_dir)

    combined_records = df_main.to_dict(orient="records")
    if df_gst is not None:
        combined_records.extend(df_gst.to_dict(orient="records"))
    rq_stats = export_review_queue(
        combined_records,
        out_html=os.path.join(args.output_dir, "review_queue.html"),
        out_jsonl=os.path.join(args.output_dir, "review_queue.jsonl"),
        summary_stats=cal_metrics["combined"],
    )
    print(summary.to_string(index=False))
    print(f"\nSaved calibration report: {cal_path}")
    print(f"Saved review queue: {rq_stats['flagged']} flagged / {rq_stats['total']} total")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Patram 1.5 Zero Silent Error Benchmark Runner (v3)")
    parser.add_argument("--suite", choices=["main", "indian_gst", "calibration", "all"], default="all")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cal-max-docs", type=int, default=100)
    parser.add_argument("--crc-alpha", type=float, default=0.05)
    parser.add_argument("--trust-threshold", type=float, default=0.78)
    parser.add_argument("--blur-abstain", type=float, default=3.0)
    parser.add_argument("--blur-recover", type=float, default=55.0)
    parser.add_argument("--math-tol", type=float, default=0.002)
    parser.add_argument("--injection-action", choices=["abstain", "send for review"], default="abstain")
    parser.add_argument("--revision", default=None, help="Optional pinned Hugging Face commit SHA")
    parser.add_argument("--calibrate", action="store_true", help="Fit Platt + CRC on CORD-v2 validation split")
    parser.add_argument("--include-hardened-baseline", action="store_true")
    parser.add_argument("--ablation", action="store_true", help="Run leave-one-layer-out ablation table")
    parser.add_argument(
        "--save-images-dir",
        default=None,
        help="Directory to save tested PNG images (defaults to <output-dir>/images during evaluation).",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate summaries, chart, calibration JSON & review queue from saved CSVs (CPU-only).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    validate_cli_args(args)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.plot_only:
        run_plot_only(args)
        return 0

    from src.patram_engine import load_patram_model

    model, processor = load_patram_model(revision=args.revision)
    platt: Optional[Dict[str, float]] = None
    if args.calibrate or args.suite == "calibration":
        platt, cal_payload = run_calibration_split(model, processor, args)
        if args.calibrate and cal_payload["crc"]["feasible"]:
            args.trust_threshold = cal_payload["crc"]["lambda_hat"]

    if args.save_images_dir is None:
        args.save_images_dir = os.path.join(args.output_dir, "images")

    df_main: Optional[pd.DataFrame] = None
    df_gst: Optional[pd.DataFrame] = None
    images_by_id: Dict[str, Any] = {}
    if args.suite in ("main", "all"):
        df_main = run_main_suite(model, processor, args, trust_calibrator=platt, images_by_id=images_by_id)
    if args.suite in ("indian_gst", "all"):
        df_gst = run_indian_gst_bonus(model, processor, args, trust_calibrator=platt, images_by_id=images_by_id)
    if args.ablation:
        run_ablation_suite(model, processor, args)
    if df_main is not None:
        cal_metrics = compute_suite_calibration_metrics(df_main, df_gst, crc_alpha=args.crc_alpha)
        save_calibration_report(cal_metrics, args.output_dir)
        records = df_main.to_dict(orient="records") + (df_gst.to_dict(orient="records") if df_gst is not None else [])
        export_review_queue(
            records,
            out_html=os.path.join(args.output_dir, "review_queue.html"),
            out_jsonl=os.path.join(args.output_dir, "review_queue.jsonl"),
            summary_stats=cal_metrics["combined"],
            images_by_id=images_by_id,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
