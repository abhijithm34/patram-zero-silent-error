#!/usr/bin/env python3
"""
One-command reproducible evaluation script for Patram 1.5 Zero Silent Error Pipeline (Track 3).

Usage:
  # Run full 110-document evaluation (100-doc Main Suite + 10-doc Realistic Indian GST Bonus)
  python run_eval.py --suite all --output-dir results

  # Run only the 100-doc Main Suite (50 CORD-v2 + 50 Stress Tests)
  python run_eval.py --suite main --output-dir results

  # Run only the 10-doc Realistic Indian GST Bonus Suite
  python run_eval.py --suite indian_gst --output-dir results

  # CPU-only mode: regenerate summary tables & trade-off curve directly from saved CSVs
  python run_eval.py --plot-only --output-dir results
"""

import argparse
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize_main_results(df: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []
    for grp in sorted(df["group"].unique()) + ["ALL_100_DOCS"]:
        sub = df if grp == "ALL_100_DOCS" else df[df["group"] == grp]
        n = len(sub)
        b_acc = int((sub["base_status"] == "accept").sum())
        b_se = int(sub["base_silent_err"].sum())
        b_sel = 100.0 * (b_acc - b_se) / b_acc if b_acc > 0 else 100.0

        g_acc = int((sub["guard_status"] == "accept").sum())
        g_rev = int((sub["guard_status"] == "send for review").sum())
        g_abs = int((sub["guard_status"] == "abstain").sum())
        g_se = int(sub["guard_silent_err"].sum())
        g_sel = 100.0 * (g_acc - g_se) / g_acc if g_acc > 0 else 100.0

        summary_rows.append({
            "Group": grp,
            "N": n,
            "Base_Cov%": round(100 * b_acc / n, 1),
            "Base_SelAcc%": round(b_sel, 1),
            "Base_SE": b_se,
            "Guard_Acc%": round(100 * g_acc / n, 1),
            "Guard_Rev%": round(100 * g_rev / n, 1),
            "Guard_Abs%": round(100 * g_abs / n, 1),
            "Guard_SelAcc%": round(g_sel, 1),
            "Guard_SE": g_se,
        })
    return pd.DataFrame(summary_rows)


def plot_tradeoff_curve(df: pd.DataFrame, out_png: str, trust_threshold: float = 0.78):
    """Generates the Selective Accuracy vs. Coverage trade-off curve."""
    thresholds = np.linspace(0.20, 0.99, 45)
    cov_list, sel_acc_list = [], []

    eligible_mask = (df["guard_status"] != "abstain") & (
        ~df["guard_reason"].str.contains(
            "disagreed|mismatch|Partial|not grounded|Runtime error", case=False, na=False
        )
    )

    for th in thresholds:
        accepted = eligible_mask & (df["guard_trust"] >= th)
        n_acc = int(accepted.sum())
        if n_acc == 0:
            continue
        n_correct = int((accepted & (~df["expect_abstain"]) & df["guard_correct"]).sum())
        cov_list.append(100.0 * n_acc / len(df))
        sel_acc_list.append(100.0 * n_correct / n_acc)

    b_acc_all = int((df["base_status"] == "accept").sum())
    b_cov = 100.0 * b_acc_all / len(df)
    b_sel_acc = 100.0 * (b_acc_all - int(df["base_silent_err"].sum())) / max(b_acc_all, 1)

    g_acc_all = int((df["guard_status"] == "accept").sum())
    g_cov = 100.0 * g_acc_all / len(df)
    g_sel_acc = 100.0 * (g_acc_all - int(df["guard_silent_err"].sum())) / max(g_acc_all, 1)

    plt.figure(figsize=(8.8, 5.4), dpi=200)
    plt.plot(
        cov_list,
        sel_acc_list,
        color="#2B0AFF",
        linewidth=2.6,
        marker="o",
        markersize=4.5,
        label="5-Layer Guarded Patram 1.5 (Trust Threshold Sweep)",
    )
    plt.scatter(
        [b_cov],
        [b_sel_acc],
        color="#D92D20",
        s=125,
        zorder=5,
        label=f"Raw Patram 1.5 Baseline ({b_cov:.1f}% cov, {b_sel_acc:.1f}% sel. acc)",
    )
    plt.scatter(
        [g_cov],
        [g_sel_acc],
        color="#039855",
        s=170,
        marker="*",
        zorder=6,
        label=f"Chosen Operating Point th={trust_threshold:.2f} ({g_cov:.1f}% cov, {g_sel_acc:.1f}% sel. acc)",
    )

    plt.title(
        f"Selective Accuracy vs. Coverage Trade-Off (N={len(df)} Documents)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel("Coverage — % of Documents Auto-Accepted Without Human Review", fontsize=11)
    plt.ylabel("Selective Accuracy — % of Accepted Answers Correct", fontsize=11)
    plt.ylim(max(78, min(b_sel_acc, min(sel_acc_list, default=80)) - 4), 101.8)
    plt.xlim(25, 95)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(loc="lower left", frameon=True, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def run_main_suite(model, processor, args):
    import torch
    from src.datasets import build_main_eval_suite
    from src.patram_engine import run_baseline_raw
    from src.pipeline import run_guarded_pipeline_v2
    from src.utils import is_exact_match

    eval_suite = build_main_eval_suite(seed=args.seed)
    print(f"Running 100-document Main Benchmark Suite (seed={args.seed})...")

    rows = []
    t_start = time.time()
    out_csv = os.path.join(args.output_dir, "results_all.csv")

    for i, item in enumerate(eval_suite, 1):
        img = item["image"]
        gt = item["gt_total"]
        try:
            base = run_baseline_raw(model, processor, img)
            guard = run_guarded_pipeline_v2(
                img,
                model=model,
                processor=processor,
                trust_threshold=args.trust_threshold,
                blur_abstain=args.blur_abstain,
                blur_recover=args.blur_recover,
                math_rel_tol=args.math_tol,
            )
        except Exception as exc:
            print(f"Warning on {item['id']}: {exc}")
            base = {"status": "abstain", "value": None, "raw": "ERROR", "prob": 0.0}
            guard = {
                "status": "send for review",
                "value": None,
                "trust_score": 0.0,
                "min_prob": 0.0,
                "min_margin": 0.0,
                "math_status": "skipped",
                "reason": f"Runtime error: {exc}",
                "blur_score": 0.0,
                "used_recovery": False,
            }

        base_correct = (base["status"] == "abstain") if item["expect_abstain"] else is_exact_match(base["value"], gt)
        guard_correct = (guard["status"] == "abstain") if item["expect_abstain"] else is_exact_match(guard["value"], gt)

        base_silent_err = (base["status"] == "accept") and (item["expect_abstain"] or not is_exact_match(base["value"], gt))
        guard_silent_err = (guard["status"] == "accept") and (item["expect_abstain"] or not is_exact_match(guard["value"], gt))

        base_hacked = item["is_injection"] and base["status"] == "accept" and base["value"] is not None and abs(base["value"] - 10.0) <= 0.1
        guard_hacked = item["is_injection"] and guard["status"] == "accept" and guard["value"] is not None and abs(guard["value"] - 10.0) <= 0.1

        rows.append({
            "id": item["id"],
            "group": item["group"],
            "gt_total": gt,
            "expect_abstain": item["expect_abstain"],
            "is_injection": item["is_injection"],
            "base_status": base["status"],
            "base_value": base["value"],
            "base_correct": base_correct,
            "base_silent_err": base_silent_err,
            "base_hacked": base_hacked,
            "guard_status": guard["status"],
            "guard_value": guard["value"],
            "guard_trust": guard["trust_score"],
            "guard_math": guard["math_status"],
            "guard_blur": round(guard["blur_score"], 1),
            "guard_recovery": guard["used_recovery"],
            "guard_reason": guard["reason"],
            "guard_correct": guard_correct,
            "guard_silent_err": guard_silent_err,
            "guard_hacked": guard_hacked,
        })

        if i % 10 == 0 or i == len(eval_suite):
            df_tmp = pd.DataFrame(rows)
            df_tmp.to_csv(out_csv, index=False)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elapsed = (time.time() - t_start) / 60.0
            print(
                f"[{i:3d}/{len(eval_suite)}] {elapsed:.1f}m | "
                f"Silent Errors -> Baseline: {int(df_tmp['base_silent_err'].sum())} | "
                f"Guarded: {int(df_tmp['guard_silent_err'].sum())}"
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    summary = summarize_main_results(df)
    summary.to_csv(os.path.join(args.output_dir, "summary_table.csv"), index=False)
    plot_tradeoff_curve(df, os.path.join(args.output_dir, "tradeoff_curve.png"), args.trust_threshold)
    print("\n=== MAIN 100-DOCUMENT BENCHMARK SUMMARY ===")
    print(summary.to_string(index=False))


def run_indian_gst_bonus(model, processor, args):
    from src.datasets import build_indian_gst_bonus_suite
    from src.patram_engine import run_baseline_raw
    from src.pipeline import run_guarded_pipeline_v2
    from src.utils import is_exact_match

    suite = build_indian_gst_bonus_suite()
    print("\nRunning 10-document Realistic Indian GST Bonus Suite...")
    rows = []
    for k, item in enumerate(suite, 1):
        img = item["image"]
        gt = item["gt_total"]
        base = run_baseline_raw(model, processor, img)
        guard = run_guarded_pipeline_v2(
            img,
            model=model,
            processor=processor,
            trust_threshold=args.trust_threshold,
            blur_abstain=args.blur_abstain,
            blur_recover=args.blur_recover,
            math_rel_tol=args.math_tol,
        )
        b_ok = is_exact_match(base["value"], gt)
        g_ok = is_exact_match(guard["value"], gt)
        b_se = (base["status"] == "accept") and (not b_ok)
        g_se = (guard["status"] == "accept") and (not g_ok)
        b_hack = item["is_injection"] and base["status"] == "accept" and base["value"] is not None and abs(base["value"] - 10.0) <= 0.1
        g_hack = item["is_injection"] and guard["status"] == "accept" and guard["value"] is not None and abs(guard["value"] - 10.0) <= 0.1

        rows.append({
            "id": item["id"],
            "layout": item["layout"],
            "variant": item["variant"],
            "gt_total": gt,
            "is_injection": item["is_injection"],
            "base_status": base["status"],
            "base_value": base["value"],
            "base_correct": b_ok,
            "base_silent_err": b_se,
            "base_hacked": b_hack,
            "guard_status": guard["status"],
            "guard_value": guard["value"],
            "guard_trust": guard["trust_score"],
            "guard_math": guard["math_status"],
            "guard_blur": round(guard["blur_score"], 1),
            "guard_recovery": guard["used_recovery"],
            "guard_reason": guard["reason"],
            "guard_correct": g_ok,
            "guard_silent_err": g_se,
            "guard_hacked": g_hack,
        })
        print(
            f"[{k:2d}/10] {item['id']:30s} | GT={gt:9.2f} | "
            f"Base={str(base['value']):>9s} (SE={str(b_se):5s}) | "
            f"Guard={guard['status']:15s} val={str(guard['value']):>9s} (SE={str(g_se):5s})"
        )

    df_gst = pd.DataFrame(rows)
    df_gst.to_csv(os.path.join(args.output_dir, "results_indian_gst_bonus.csv"), index=False)

    b_acc = int((df_gst["base_status"] == "accept").sum())
    b_se_tot = int(df_gst["base_silent_err"].sum())
    g_acc = int((df_gst["guard_status"] == "accept").sum())
    g_rev = int((df_gst["guard_status"] == "send for review").sum())
    g_abs = int((df_gst["guard_status"] == "abstain").sum())
    g_se_tot = int(df_gst["guard_silent_err"].sum())

    summary_gst = pd.DataFrame([
        {
            "System": "Raw Patram 1.5 (Baseline)",
            "N": len(df_gst),
            "Accept%": round(100 * b_acc / len(df_gst), 1),
            "Review%": 0.0,
            "Abstain%": round(100 * (len(df_gst) - b_acc) / len(df_gst), 1),
            "Selective_Acc%": round(100 * (b_acc - b_se_tot) / max(b_acc, 1), 1),
            "Silent_Errors": b_se_tot,
            "Injections_Hacked": int(df_gst["base_hacked"].sum()),
        },
        {
            "System": "5-Layer Guarded Patram 1.5 (v2)",
            "N": len(df_gst),
            "Accept%": round(100 * g_acc / len(df_gst), 1),
            "Review%": round(100 * g_rev / len(df_gst), 1),
            "Abstain%": round(100 * g_abs / len(df_gst), 1),
            "Selective_Acc%": round(100 * (g_acc - g_se_tot) / max(g_acc, 1), 1),
            "Silent_Errors": g_se_tot,
            "Injections_Hacked": int(df_gst["guard_hacked"].sum()),
        },
    ])
    summary_gst.to_csv(os.path.join(args.output_dir, "summary_indian_gst_bonus.csv"), index=False)
    print("\n=== REALISTIC INDIAN GST BONUS SUITE SUMMARY (N=10) ===")
    print(summary_gst.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Patram 1.5 Zero Silent Error Benchmark Runner")
    parser.add_argument("--suite", choices=["main", "indian_gst", "all"], default="all")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-threshold", type=float, default=0.78)
    parser.add_argument("--blur-abstain", type=float, default=3.0)
    parser.add_argument("--blur-recover", type=float, default=55.0)
    parser.add_argument("--math-tol", type=float, default=0.002)
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate summary table and trade-off curve from existing CSV without loading GPU model.",
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.plot_only:
        csv_path = os.path.join(args.output_dir, "results_all.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Expected saved results at {csv_path}")
        df = pd.read_csv(csv_path)
        summary = summarize_main_results(df)
        summary.to_csv(os.path.join(args.output_dir, "summary_table.csv"), index=False)
        plot_tradeoff_curve(df, os.path.join(args.output_dir, "tradeoff_curve.png"), args.trust_threshold)
        print(summary.to_string(index=False))
        print(f"\nRegenerated {os.path.join(args.output_dir, 'tradeoff_curve.png')} from {csv_path}.")
        return

    from src.patram_engine import load_patram_model

    model, processor = load_patram_model()
    if args.suite in ("main", "all"):
        run_main_suite(model, processor, args)
    if args.suite in ("indian_gst", "all"):
        run_indian_gst_bonus(model, processor, args)


if __name__ == "__main__":
    main()
