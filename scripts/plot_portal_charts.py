#!/usr/bin/env python3
"""
Generates a publication-ready Track 3 portal trade-off figure strictly from
verified CSV artifacts (zero fabricated data):
  - Panel A: Document disposition across N=110 (Accept / Send for Review / Abstain)
  - Panel B: Strict Selective Accuracy (±₹0.01) vs. % Not Auto-Accepted (Sent to Person + Abstained)

Usage:
  python scripts/plot_portal_charts.py --results-dir results --archive-v2-dir results/archive_v2
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from run_eval import _strict_correct_series


def _load_combined(results_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_main = pd.read_csv(os.path.join(results_dir, "results_all.csv"))
    df_gst = pd.read_csv(os.path.join(results_dir, "results_indian_gst_bonus.csv"))
    return df_main, df_gst


def _metrics_for(df_main: pd.DataFrame, df_gst: pd.DataFrame, prefix: str) -> Dict[str, float]:
    cols = sorted(set(df_main.columns) & set(df_gst.columns))
    df = pd.concat([df_main[cols], df_gst[cols]], ignore_index=True)
    n = float(len(df))
    st = df[f"{prefix}_status"].astype(str)
    strict = _strict_correct_series(df, prefix)
    n_acc = int((st == "accept").sum())
    n_rev = int((st == "send for review").sum())
    n_abs = int((st == "abstain").sum())
    n_se_strict = int(((st == "accept") & (~strict)).sum())
    sel_strict = 100.0 * (n_acc - n_se_strict) / max(n_acc, 1)
    return {
        "n": n,
        "accept_pct": 100.0 * n_acc / n,
        "review_pct": 100.0 * n_rev / n,
        "abstain_pct": 100.0 * n_abs / n,
        "not_accepted_pct": 100.0 * (n_rev + n_abs) / n,
        "strict_sel_acc": sel_strict,
        "strict_se": float(n_se_strict),
    }


def plot_human_workload_tradeoff(results_dir: str, archive_v2_dir: str, out_png: str) -> List[Tuple[str, Dict[str, float]]]:
    v3_m, v3_g = _load_combined(results_dir)
    systems: List[Tuple[str, Dict[str, float], str]] = [
        ("Raw\nPatram 1.5", _metrics_for(v3_m, v3_g, "base"), "#D92D20"),
    ]
    if "hardened_base_status" in v3_m.columns and "hardened_base_status" in v3_g.columns:
        systems.append(("Prompt-\nHardened", _metrics_for(v3_m, v3_g, "hardened_base"), "#D97706"))
    if os.path.isfile(os.path.join(archive_v2_dir, "results_all.csv")):
        v2_m, v2_g = _load_combined(archive_v2_dir)
        systems.append(("Guarded\nv2 (arch.)", _metrics_for(v2_m, v2_g, "guard"), "#4F46E5"))
    systems.append(("Guarded\nv3 (official)", _metrics_for(v3_m, v3_g, "guard"), "#039855"))

    labels = [s[0] for s in systems]
    acc = np.array([s[1]["accept_pct"] for s in systems])
    rev = np.array([s[1]["review_pct"] for s in systems])
    ab = np.array([s[1]["abstain_pct"] for s in systems])
    x = np.arange(len(systems))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Stacked disposition breakdown
    ax1.bar(x, acc, color="#039855", width=0.58, label="Auto-Accept")
    ax1.bar(x, rev, bottom=acc, color="#F59E0B", width=0.58, label="Send for Review (Human)")
    ax1.bar(x, ab, bottom=acc + rev, color="#DC2626", width=0.58, label="Abstain")
    for i in range(len(systems)):
        if acc[i] >= 12:
            ax1.text(x[i], acc[i] / 2, f"{acc[i]:.1f}%", ha="center", va="center", color="#fff", fontsize=9, fontweight="bold")
        if rev[i] >= 10:
            ax1.text(x[i], acc[i] + rev[i] / 2, f"{rev[i]:.1f}%", ha="center", va="center", color="#111827", fontsize=9, fontweight="bold")
        if ab[i] >= 8:
            ax1.text(x[i], acc[i] + rev[i] + ab[i] / 2, f"{ab[i]:.1f}%", ha="center", va="center", color="#fff", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Share of Documents (% of N=110)", fontsize=10.5)
    ax1.set_title("A. Document Disposition Breakdown (N=110)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=9)

    # Panel B: Strict Selective Accuracy vs % Not Auto-Accepted (Human Review + Abstain)
    offsets = {
        "Raw\nPatram 1.5": (16, -24),
        "Prompt-\nHardened": (16, 12),
        "Guarded\nv2 (arch.)": (-130, -34),
        "Guarded\nv3 (official)": (-44, -76),
    }
    for name, m, color in systems:
        marker = "*" if "v3" in name else "o"
        size = 240 if "v3" in name else 130
        ax2.scatter([m["not_accepted_pct"]], [m["strict_sel_acc"]], color=color, s=size, marker=marker, zorder=5, edgecolor="#111827", linewidth=0.6)
        dx, dy = offsets.get(name, (8, 8))
        short = name.replace("-\n", "-").replace("\n", " ")
        se_int = int(m["strict_se"])
        txt = f"{short}\n{m['strict_sel_acc']:.1f}% ({se_int} strict SE)\n{m['review_pct']:.1f}% rev, {m['abstain_pct']:.1f}% abs"
        ax2.annotate(
            txt,
            xy=(m["not_accepted_pct"], m["strict_sel_acc"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            color="#111827",
            arrowprops=dict(arrowstyle="-", color=color, lw=1.0, shrinkA=2, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec=color, lw=1.0),
        )

    ax2.set_xlim(0, 65)
    ax2.set_ylim(79, 103.5)
    ax2.set_xlabel("% Not Auto-Accepted (Sent for Review + Abstained)", fontsize=10.5)
    ax2.set_ylabel("Strict Selective Accuracy on Accepted (±₹0.01)", fontsize=10.5)
    ax2.set_title("B. Accepted Accuracy vs. Human-Review Share", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()
    return [(n, m) for n, m, _ in systems]


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Track 3 accepted-accuracy vs human-review share chart.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--archive-v2-dir", default=os.path.join("results", "archive_v2"))
    parser.add_argument("--out", default=os.path.join("results", "human_workload_tradeoff.png"))
    args = parser.parse_args()
    rows = plot_human_workload_tradeoff(args.results_dir, args.archive_v2_dir, args.out)
    print(f"Saved {args.out}")
    for name, m in rows:
        short = name.replace("\n", " ")
        print(
            f"  {short:20s}: accept={m['accept_pct']:5.1f}% | review={m['review_pct']:5.1f}% | "
            f"abstain={m['abstain_pct']:5.1f}% | strict_sel_acc={m['strict_sel_acc']:5.1f}% | strict_se={int(m['strict_se'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

