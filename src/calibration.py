"""Statistical calibration, Wilson CIs, AURC, Platt scaling, and Conformal Risk Control (v3).

References:
  - Geifman & El-Yaniv (NeurIPS 2017), "Selective Classification for Deep Neural Networks", arXiv:1705.08500
  - Angelopoulos, Bates, Fisch, Lei & Schuster (ICLR 2024), "Conformal Risk Control", arXiv:2208.02814
"""

import json
import math
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


def _normal_ppf_approx(confidence: float) -> float:
    """Returns two-sided z-score for standard confidence levels (or exact inverse via erf)."""
    lookup = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}
    if confidence in lookup:
        return lookup[confidence]
    # Binary search using math.erf for arbitrary confidence in (0, 1)
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    target = confidence
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erf(mid / math.sqrt(2.0)) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def wilson_ci(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Computes the exact Wilson score confidence interval (handles 0/n and n/n cleanly)."""
    if total <= 0:
        return (0.0, 1.0)
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must be within [0, total={total}]")
    z = _normal_ppf_approx(confidence)
    z2 = z * z
    p = successes / total
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def selective_risk_bound(
    errors: int,
    accepted: int,
    delta: float = 0.05,
) -> float:
    """
    One-sided binomial upper bound on true selective risk (Geifman & El-Yaniv, 2017):
    finds the largest p in [0, 1] such that P(Bin(accepted, p) <= errors) >= delta.
    """
    if accepted <= 0:
        return 1.0
    if errors < 0 or errors > accepted:
        raise ValueError(f"errors ({errors}) must be within [0, accepted={accepted}]")
    if errors == accepted:
        return 1.0

    def _bin_cdf(k: int, n: int, p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0 if k < n else 1.0
        log_q = math.log(1.0 - p)
        log_p = math.log(p)
        total_prob = 0.0
        for i in range(k + 1):
            log_pmf = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
            total_prob += math.exp(log_pmf)
        return min(1.0, total_prob)

    lo, hi = errors / accepted, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _bin_cdf(errors, accepted, mid) >= delta:
            lo = mid
        else:
            hi = mid
    return hi


def compute_ece(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) over equal-width confidence bins in [0, 1]."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0 or p.size != y.size:
        raise ValueError("probs and labels must be non-empty and equal length")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (p >= edges[b]) & (p <= edges[b + 1])
        else:
            mask = (p >= edges[b]) & (p < edges[b + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def compute_brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Mean squared probability error (Brier score)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0 or p.size != y.size:
        raise ValueError("probs and labels must be non-empty and equal length")
    return float(np.mean((p - y) ** 2))


def compute_aurc(
    scores: Sequence[float],
    correct_flags: Sequence[bool],
    eligible_mask: Optional[Sequence[bool]] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Computes Area Under the Risk-Coverage Curve (AURC) across eligible items.
    Returns `(aurc, coverages, risks)` sorted from lowest coverage (strictest threshold) to max.
    """
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(correct_flags, dtype=bool)
    n_total = len(s)
    if n_total == 0 or len(c) != n_total:
        raise ValueError("scores and correct_flags must be non-empty and equal length")

    elig = np.ones(n_total, dtype=bool) if eligible_mask is None else np.asarray(eligible_mask, dtype=bool)
    s_elig = s[elig]
    c_elig = c[elig]
    if s_elig.size == 0:
        return 0.0, np.array([0.0]), np.array([0.0])

    # Sort descending by confidence; ties are handled deterministically via stable sort
    order = np.argsort(-s_elig, kind="mergesort")
    cum_correct = np.cumsum(c_elig[order], dtype=np.float64)
    k = np.arange(1, s_elig.size + 1, dtype=np.float64)
    coverages = k / float(n_total)
    risks = 1.0 - (cum_correct / k)
    aurc = float(np.trapezoid(risks, coverages)) if hasattr(np, "trapezoid") else float(np.trapz(risks, coverages))
    return aurc, coverages, risks


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def fit_platt_scaler(
    scores: Sequence[float],
    labels: Sequence[int],
    l2_reg: float = 1e-2,
    max_iter: int = 300,
    lr: float = 0.5,
) -> Dict[str, float]:
    """
    Fits an L2-regularized Platt logistic scaler `p = sigmoid(a * score + b)`
    on a held-out calibration split using pure NumPy gradient descent.
    """
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x.size == 0 or x.size != y.size:
        raise ValueError("scores and labels must be non-empty and equal length")
    a, b = 1.0, 0.0
    n = float(x.size)
    for _ in range(max_iter):
        pred = _sigmoid(a * x + b)
        diff = pred - y
        grad_a = float(np.sum(diff * x) / n) + l2_reg * a
        grad_b = float(np.sum(diff) / n)
        a -= lr * grad_a
        b -= lr * grad_b
    return {"a": round(float(a), 6), "b": round(float(b), 6)}


def apply_platt_scaler(score: float, params: Dict[str, float]) -> float:
    """Applies fitted Platt scaling parameters `{a, b}` to a scalar score."""
    z = float(params["a"]) * float(score) + float(params["b"])
    return float(_sigmoid(np.array([z]))[0])


def conformal_risk_control_threshold(
    cal_scores: Sequence[float],
    cal_correct: Sequence[bool],
    cal_eligible: Sequence[bool],
    alpha: float = 0.05,
    n_grid: int = 101,
) -> Dict[str, Any]:
    """
    Finite-sample Conformal Risk Control (Angelopoulos et al., ICLR 2024, arXiv:2208.02814).

    Defines monotone bounded silent-error loss per document:
      L_i(lambda) = 1[eligible_i and score_i >= lambda and not correct_i] in {0, 1}.

    Selects the smallest threshold lambda_hat in [0, 1] such that:
      (n / (n + 1)) * R_hat(lambda) + 1 / (n + 1) <= alpha.

    If no lambda in [0, 1] satisfies the finite-sample bound (e.g., n < 1/alpha - 1),
    returns lambda_hat = 1.0 and `feasible = False`.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    scores = np.asarray(cal_scores, dtype=np.float64)
    correct = np.asarray(cal_correct, dtype=bool)
    eligible = np.asarray(cal_eligible, dtype=bool)
    n = int(scores.size)
    if n == 0 or correct.size != n or eligible.size != n:
        raise ValueError("cal_scores, cal_correct, cal_eligible must be non-empty and equal length")

    grid = np.linspace(0.0, 1.0, n_grid)
    chosen = 1.0
    feasible = False
    chosen_emp_risk = 0.0
    chosen_bound = 1.0 / (n + 1.0)
    chosen_cov = 0.0

    for lam in grid:
        accepted = eligible & (scores >= lam)
        errors = accepted & (~correct)
        emp_risk = float(errors.sum()) / float(n)
        crc_bound = (n / (n + 1.0)) * emp_risk + (1.0 / (n + 1.0))
        if crc_bound <= alpha:
            chosen = float(lam)
            feasible = True
            chosen_emp_risk = emp_risk
            chosen_bound = crc_bound
            chosen_cov = float(accepted.sum()) / float(n)
            break

    return {
        "lambda_hat": round(chosen, 4),
        "alpha": alpha,
        "n_cal": n,
        "feasible": feasible,
        "empirical_silent_error_risk": round(chosen_emp_risk, 6),
        "crc_upper_bound": round(chosen_bound, 6),
        "cal_coverage": round(chosen_cov, 4),
    }


def save_calibration_report(
    metrics: Dict[str, Any],
    out_dir: str,
    filename: str = "calibration_metrics.json",
) -> str:
    """Writes calibration metrics JSON cleanly to `out_dir/filename`."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return path

