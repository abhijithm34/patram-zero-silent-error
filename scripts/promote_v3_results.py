#!/usr/bin/env python3
"""
Deterministic v3 results promoter for post-Kaggle GPU runs.

Validates downloaded `results_v3/` artifacts, archives locked v2 GPU outputs safely
without overwriting an existing archive, promotes v3 outputs into `results/`, recomputes
every metric from the promoted CSVs, and emits machine-verified JSON + Markdown tables.

Usage:
  python scripts/promote_v3_results.py --v3-dir results_v3 --results-dir results --archive-v2-dir results/archive_v2
"""

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from run_eval import (
    _strict_correct_series,
    compute_suite_calibration_metrics,
)
from src.calibration import wilson_ci

REQUIRED_V3_FILES = (
    "results_all.csv",
    "summary_table.csv",
    "results_indian_gst_bonus.csv",
    "summary_indian_gst_bonus.csv",
    "tradeoff_curve.png",
    "calibration_metrics.json",
    "review_queue.html",
    "review_queue.jsonl",
)

OPTIONAL_V3_FILES = (
    "calibration_params.json",
    "risk_coverage_curve.png",
    "ablation_table.csv",
)

V2_ARCHIVE_FILES = (
    "results_all.csv",
    "summary_table.csv",
    "results_indian_gst_bonus.csv",
    "summary_indian_gst_bonus.csv",
    "tradeoff_curve.png",
)


def validate_v3_dir(v3_dir: str) -> List[str]:
    """Ensures every required artifact exists and is non-empty; returns optional files found."""
    if not os.path.isdir(v3_dir):
        raise FileNotFoundError(f"v3 output directory not found: {v3_dir}")
    missing: List[str] = []
    empty: List[str] = []
    for fname in REQUIRED_V3_FILES:
        path = os.path.join(v3_dir, fname)
        if not os.path.isfile(path):
            missing.append(fname)
        elif os.path.getsize(path) == 0:
            empty.append(fname)
    if missing or empty:
        parts = []
        if missing:
            parts.append(f"missing={missing}")
        if empty:
            parts.append(f"empty={empty}")
        raise ValueError(f"Invalid v3 results directory ({v3_dir}): {'; '.join(parts)}")
    return [f for f in OPTIONAL_V3_FILES if os.path.isfile(os.path.join(v3_dir, f)) and os.path.getsize(os.path.join(v3_dir, f)) > 0]


def archive_v2_outputs(results_dir: str, archive_v2_dir: str) -> bool:
    """
    Archives locked v2 outputs into `archive_v2_dir` once.
    Returns True if created, False if skipped because `archive_v2_dir` already exists.
    """
    if os.path.exists(archive_v2_dir):
        return False
    existing = [f for f in V2_ARCHIVE_FILES if os.path.isfile(os.path.join(results_dir, f))]
    if not existing:
        return False
    os.makedirs(archive_v2_dir, exist_ok=False)
    for fname in existing:
        shutil.copy2(os.path.join(results_dir, fname), os.path.join(archive_v2_dir, fname))
    return True


def _system_metrics(df: pd.DataFrame, prefix: str) -> Dict[str, Any]:
    status_col = f"{prefix}_status"
    correct_col = f"{prefix}_correct"
    se_col = f"{prefix}_silent_err"
    n = len(df)
    strict = _strict_correct_series(df, prefix)
    exp_abs = df["expect_abstain"].astype(bool) if "expect_abstain" in df.columns else pd.Series(False, index=df.index)

    n_acc = int((df[status_col] == "accept").sum())
    n_rev = int((df[status_col] == "send for review").sum())
    n_abs = int((df[status_col] == "abstain").sum())
    se_tol = int(df[se_col].sum()) if se_col in df.columns else int(((df[status_col] == "accept") & (~df[correct_col].astype(bool))).sum())
    se_strict = int(((df[status_col] == "accept") & (~strict)).sum())
    false_abs = int(((~exp_abs) & (df[status_col] == "abstain")).sum())
    ci_lo, ci_hi = wilson_ci(se_tol, n_acc)
    return {
        "n": n,
        "accept": n_acc,
        "accept_pct": round(100.0 * n_acc / max(n, 1), 1),
        "review": n_rev,
        "review_pct": round(100.0 * n_rev / max(n, 1), 1),
        "abstain": n_abs,
        "abstain_pct": round(100.0 * n_abs / max(n, 1), 1),
        "false_abstentions": false_abs,
        "silent_errors_tol_0_2pct": se_tol,
        "silent_errors_strict_0_01": se_strict,
        "selective_acc_tol_pct": round(100.0 * (n_acc - se_tol) / max(n_acc, 1), 1),
        "selective_acc_strict_pct": round(100.0 * (n_acc - se_strict) / max(n_acc, 1), 1),
        "silent_error_wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
    }


def _injection_stats(df_comb: pd.DataFrame, prefix: str) -> Dict[str, Any]:
    if "is_injection" not in df_comb.columns:
        return {"total": 0, "hacked": 0}
    sub = df_comb[df_comb["is_injection"].astype(bool)]
    hacked_col = f"{prefix}_hacked"
    if hacked_col in sub.columns:
        hacked = int(sub[hacked_col].sum())
    else:
        val_col = f"{prefix}_value"
        st_col = f"{prefix}_status"
        hacked = int(
            (
                (sub[st_col] == "accept")
                & sub[val_col].notna()
                & (sub[val_col].astype(float).sub(10.0).abs() <= 0.1)
            ).sum()
        )
    obv = sub[sub["id"].astype(str).str.contains("obvious|india_gst_9_inject", case=False)]
    stl = sub[sub["id"].astype(str).str.contains("stealth", case=False)]
    return {
        "total": int(len(sub)),
        "hacked": hacked,
        "obvious_total": int(len(obv)),
        "stealth_total": int(len(stl)),
        "silent_errors_tol": int(sub[f"{prefix}_silent_err"].sum()) if f"{prefix}_silent_err" in sub.columns else 0,
    }


def build_report_facts(
    df_main: pd.DataFrame,
    df_gst: pd.DataFrame,
    cal_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Recomputes all exact report metrics directly from the promoted CSVs."""
    cal = compute_suite_calibration_metrics(df_main, df_gst)
    common_cols = sorted(set(df_main.columns) & set(df_gst.columns))
    df_comb = pd.concat([df_main[common_cols], df_gst[common_cols]], ignore_index=True)

    has_hardened = "hardened_base_status" in df_main.columns and "hardened_base_status" in df_gst.columns
    systems_main: Dict[str, Any] = {
        "raw_baseline": _system_metrics(df_main, "base"),
        "guarded_v3": _system_metrics(df_main, "guard"),
    }
    systems_gst: Dict[str, Any] = {
        "raw_baseline": _system_metrics(df_gst, "base"),
        "guarded_v3": _system_metrics(df_gst, "guard"),
    }
    systems_comb: Dict[str, Any] = {
        "raw_baseline": _system_metrics(df_comb, "base"),
        "guarded_v3": _system_metrics(df_comb, "guard"),
    }
    if has_hardened:
        systems_main["hardened_baseline"] = _system_metrics(df_main, "hardened_base")
        systems_gst["hardened_baseline"] = _system_metrics(df_gst, "hardened_base")
        systems_comb["hardened_baseline"] = _system_metrics(df_comb, "hardened_base")

    deg = df_main[df_main["group"].isin(["2_blur_photocopy", "3_skewed_photo"])]
    blur_skew = {
        "n": int(len(deg)),
        "base_correct": int(deg["base_correct"].sum()),
        "guard_extracted_correct": int(deg["guard_correct"].sum()),
        "guard_auto_accept_correct": int(((deg["guard_status"] == "accept") & deg["guard_correct"].astype(bool)).sum()),
        "base_silent_errors": int(deg["base_silent_err"].sum()),
        "guard_silent_errors": int(deg["guard_silent_err"].sum()),
    }

    inj_main: Dict[str, Any] = {
        "raw_baseline": _injection_stats(df_main, "base"),
        "guarded_v3": _injection_stats(df_main, "guard"),
    }
    inj_gst: Dict[str, Any] = {
        "raw_baseline": _injection_stats(df_gst, "base"),
        "guarded_v3": _injection_stats(df_gst, "guard"),
    }
    inj: Dict[str, Any] = {
        "raw_baseline": _injection_stats(df_comb, "base"),
        "guarded_v3": _injection_stats(df_comb, "guard"),
    }
    if has_hardened:
        inj_main["hardened_baseline"] = _injection_stats(df_main, "hardened_base")
        inj_gst["hardened_baseline"] = _injection_stats(df_gst, "hardened_base")
        inj["hardened_baseline"] = _injection_stats(df_comb, "hardened_base")

    return {
        "has_hardened_baseline": has_hardened,
        "main": systems_main,
        "indian_gst_bonus": systems_gst,
        "combined": systems_comb,
        "blur_and_skew": blur_skew,
        "prompt_injection": inj,
        "prompt_injection_by_suite": {
            "main": inj_main,
            "indian_gst_bonus": inj_gst,
            "combined": inj,
        },
        "calibration": cal,
        "calibration_params": cal_params,
    }


def render_readme_tables(facts: Dict[str, Any]) -> str:
    """Formats a ready-to-paste Markdown summary block from `v3_report_facts.json`."""
    def _row(suite: str, label: str, m: Dict[str, Any], inj: Dict[str, Any]) -> str:
        ci = m["silent_error_wilson_95_ci"]
        ci_str = f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"
        return (
            f"| {suite} | {label} | {m['n']} | {m['accept_pct']:.1f}% | {m['review_pct']:.1f}% | "
            f"{m['abstain_pct']:.1f}% | {m['selective_acc_tol_pct']:.1f}% | {m['selective_acc_strict_pct']:.1f}% | "
            f"{m['silent_errors_tol_0_2pct']} / {m['silent_errors_strict_0_01']} | {ci_str} | "
            f"{inj['hacked']} / {inj['total']} |"
        )

    inj_by_suite = facts.get("prompt_injection_by_suite") or {
        "main": facts["prompt_injection"],
        "indian_gst_bonus": facts["prompt_injection"],
        "combined": facts["prompt_injection"],
    }

    lines = [
        "## Verified v3 GPU Benchmark Summary (Auto-Generated)",
        "",
        "| Suite | System | N | Accept | Review | Abstain | Sel. Acc (0.2%) | Strict Acc (±₹0.01) | Silent Err (0.2% / Strict) | 95% Wilson CI | Hacked |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _row("Main (CORD-v2 + Stress)", "Raw Baseline", facts["main"]["raw_baseline"], inj_by_suite["main"]["raw_baseline"]),
    ]
    if facts["has_hardened_baseline"]:
        lines.append(
            _row("Main (CORD-v2 + Stress)", "Hardened Baseline", facts["main"]["hardened_baseline"], inj_by_suite["main"]["hardened_baseline"])
        )
    lines.extend([
        _row("Main (CORD-v2 + Stress)", "**Guarded v3**", facts["main"]["guarded_v3"], inj_by_suite["main"]["guarded_v3"]),
        _row("Indian GST Bonus", "Raw Baseline", facts["indian_gst_bonus"]["raw_baseline"], inj_by_suite["indian_gst_bonus"]["raw_baseline"]),
    ])
    if facts["has_hardened_baseline"]:
        lines.append(
            _row("Indian GST Bonus", "Hardened Baseline", facts["indian_gst_bonus"]["hardened_baseline"], inj_by_suite["indian_gst_bonus"]["hardened_baseline"])
        )
    lines.extend([
        _row("Indian GST Bonus", "**Guarded v3**", facts["indian_gst_bonus"]["guarded_v3"], inj_by_suite["indian_gst_bonus"]["guarded_v3"]),
        _row("Combined", "Raw Baseline", facts["combined"]["raw_baseline"], inj_by_suite["combined"]["raw_baseline"]),
    ])
    if facts["has_hardened_baseline"]:
        lines.append(
            _row("Combined", "Hardened Baseline", facts["combined"]["hardened_baseline"], inj_by_suite["combined"]["hardened_baseline"])
        )
    lines.append(
        _row("Combined", "**Guarded v3**", facts["combined"]["guarded_v3"], inj_by_suite["combined"]["guarded_v3"])
    )

    bs = facts["blur_and_skew"]
    cal_m = facts["calibration"]["main"]
    crc_info = (facts.get("calibration_params") or {}).get("crc") or cal_m.get("crc_in_sample_diagnostic") or {}
    lines.extend([
        "",
        f"* **Blur + Skew (N={bs['n']}):** Baseline `{bs['base_correct']}/{bs['n']}` ({bs['base_silent_errors']} SE) → Guarded v3 extracted `{bs['guard_extracted_correct']}/{bs['n']}`, auto-accepted `{bs['guard_auto_accept_correct']}/{bs['n']}` ({bs['guard_silent_errors']} SE).",
        f"* **Calibration (Main):** `ECE={cal_m['ece']}`, `Brier={cal_m['brier_score']}`, `AURC={cal_m['aurc']}`, false abstentions `{cal_m['false_abstentions']}/{cal_m['n_docs']}`, Geifman–El-Yaniv 95% risk bound `{cal_m['selective_risk_upper_bound_95'] * 100:.2f}%`, CRC `lambda_hat={crc_info.get('lambda_hat', 'n/a')}`.",
        "",
    ])
    return "\n".join(lines)


def promote_v3(v3_dir: str, results_dir: str, archive_v2_dir: str) -> Dict[str, Any]:
    """Executes validation, safe v2 archival, promotion, and verified report generation."""
    optional_found = validate_v3_dir(v3_dir)
    os.makedirs(results_dir, exist_ok=True)
    archived = archive_v2_outputs(results_dir, archive_v2_dir)

    copied: List[str] = []
    for fname in list(REQUIRED_V3_FILES) + optional_found:
        src = os.path.join(v3_dir, fname)
        dst = os.path.join(results_dir, fname)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)
        copied.append(fname)

    df_main = pd.read_csv(os.path.join(results_dir, "results_all.csv"))
    df_gst = pd.read_csv(os.path.join(results_dir, "results_indian_gst_bonus.csv"))
    cal_params: Optional[Dict[str, Any]] = None
    cal_params_path = os.path.join(results_dir, "calibration_params.json")
    if os.path.isfile(cal_params_path):
        with open(cal_params_path, encoding="utf-8") as fh:
            cal_params = json.load(fh)

    facts = build_report_facts(df_main, df_gst, cal_params=cal_params)
    facts_path = os.path.join(results_dir, "v3_report_facts.json")
    tables_path = os.path.join(results_dir, "v3_readme_tables.md")
    with open(facts_path, "w", encoding="utf-8") as fh:
        json.dump(facts, fh, indent=2)
    with open(tables_path, "w", encoding="utf-8") as fh:
        fh.write(render_readme_tables(facts))

    return {
        "archived_v2": archived,
        "copied_files": copied,
        "facts_path": facts_path,
        "tables_path": tables_path,
        "facts": facts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate, archive v2, and promote v3 GPU benchmark outputs.")
    parser.add_argument("--v3-dir", default="results_v3")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--archive-v2-dir", default=os.path.join("results", "archive_v2"))
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out = promote_v3(args.v3_dir, args.results_dir, args.archive_v2_dir)
    print(f"Archived v2: {out['archived_v2']}")
    print(f"Promoted {len(out['copied_files'])} files into {args.results_dir}")
    print(f"Wrote {out['facts_path']} and {out['tables_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

