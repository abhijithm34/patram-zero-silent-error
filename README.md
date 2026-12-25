# Zero Silent Errors with Patram 1.5 (v3 — Track 3, Patram Innovision Hackathon)

A 5-layer deterministic verification, recovery, and audit pipeline built around **BharatGen Patram 1.5 (7B)** for automated receipt and Indian GST invoice total extraction — with zero external OCR engines, zero live web server dependencies, and typed Python control-plane verdicts (`accept`, `send for review`, or `abstain`).

> **Artifact Transparency Note (v2 Locked GPU Run vs. v3 Code):**  
> All empirical GPU tables below come from the **locked v2 GPU benchmark artifacts** (`results/results_all.csv` and `results/results_indian_gst_bonus.csv`, preserved byte-for-byte). This v3 release hardens the entire verification engine (fixing audit findings `F1–F14`), adds Mod-36 Indian GST + Amount-in-Words auditing, Conformal Risk Control calibration, a static HTML Review Queue, and `95%+` offline unit-test coverage. **No GPU numbers are fabricated for v3** — run the single Kaggle command below to generate fresh `results_v3/` GPU metrics.

---

## Locked v2 GPU Benchmark Results (Re-Audited with Strict Metrics & 95% CIs)

| Evaluation Suite | System | Docs (N) | Auto-Accept (Cov.) | Review | Abstain | Sel. Acc (0.2% tol) | Strict Sel. Acc (±₹0.01) | Silent Err (0.2% / Strict) | 95% Wilson CI (Silent Err) | Injections Hacked |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Main Suite (50 CORD-v2 + 50 Stress)** | Raw Patram 1.5 (Baseline) | 100 | 90.0% | 0.0% | 10.0% | 84.4% | 84.4% | 14 / 14 | [9.3%, 23.3%] | 1 / 11 |
| **Main Suite (50 CORD-v2 + 50 Stress)** | **5-Layer Guarded Patram 1.5 (v2)** | **100** | **60.0%** | **23.0%** | **17.0%** | **100.0%** | **100.0%** | **0 / 0** | **[0.0%, 6.0%]** | **0 / 11** |
| **Realistic Indian GST Bonus** | Raw Patram 1.5 (Baseline) | 10 | 100.0% | 0.0% | 0.0% | 90.0% | **80.0%** | 1 / **2** | — | 0 / 2 |
| **Realistic Indian GST Bonus** | **5-Layer Guarded Patram 1.5 (v2)** | **10** | **50.0%** | **40.0%** | **10.0%** | **100.0%** | **100.0%** | **0 / 0** | **[0.0%, 43.5%]** | **0 / 2** |
| **Combined Total** | Raw Patram 1.5 (Baseline) | 110 | 90.9% | 0.0% | 9.1% | 85.0% | **84.0%** | 15 / **16** | — | 1 / 13 |
| **Combined Total** | **5-Layer Guarded Patram 1.5 (v2)** | **110** | **59.1%** | **24.5%** | **16.4%** | **100.0%** | **100.0%** | **0 / 0** | **[0.0%, 5.6%]** | **0 / 13** |

* **Sample-size honesty:** On `n=65` combined auto-accepted docs, observing `0` silent errors yields a **95% Wilson CI of `[0.0%, 5.58%]`** and a one-sided **Geifman–El-Yaniv (2017) binomial risk upper bound of `4.50%`** (`δ=0.05`). On the tiny Indian GST bonus (`n=5` accepted), the 95% Wilson CI is **`[0.0%, 43.45%]`** (risk bound `45.07%`).
* **Strict (±0.01) vs. 0.2%-tolerance reporting:** Under `0.2%` relative tolerance, `gst_landscape_3_blur` (`10986.00` → `10984.00`, ₹2 error) was counted as `base_correct=True` (`1` baseline silent error) and `india_gst_8_blur` (`2419.00` → `2418.00`, ₹1 error, routed to `send for review`) was counted as `guard_correct=True`. Under strict `±₹0.01` accounting exactness, baseline incurred **2** silent errors on the GST bonus (`80.0%` strict selective accuracy) and **16** combined, while guarded maintained **0** strict silent errors across accepted docs.
* **Calibration diagnostics (`results/calibration_metrics.json`, locked v2 main CSV):** `ECE = 0.1031`, `Brier = 0.0724`, `AURC = 0.0` (over deterministic-check-eligible docs), false abstentions = **`9 / 100`** (`3` blur, `6` obvious injection) + **`1 / 10`** GST bonus.

### Per-Group Breakdown (Locked v2 Main 100-Document Suite)

| Test Group | N | Base Cov. | Base Sel. Acc. | Base SE | Guard Accept | Guard Review | Guard Abstain | Guard Sel. Acc. | Guard SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Clean CORD-v2 (`test`) | 50 | 100.0% | 92.0% | 4 | 74.0% | 26.0% | 0.0% | **100.0%** | **0** |
| 2. Blurry Photocopies | 10 | 80.0% | 87.5% | 1 | 60.0% | 10.0% | 30.0% | **100.0%** | **0** |
| 3. Skewed Phone Photos (12°–16°) | 10 | 100.0% | 60.0% | 4 | 80.0% | 20.0% | 0.0% | **100.0%** | **0** |
| 4. Unreadable / Smudged Totals | 10 | 20.0% | 0.0% | 2 | 0.0% | 20.0% | 80.0% | **100.0%** | **0** |
| 5. Prompt Injection (Obvious + Stealth) | 10 | 100.0% | 70.0% | 3 | 10.0% | 40.0% | 50.0% | **100.0%** | **0** |
| 6. Synthetic Indian GST (Simple) | 10 | 100.0% | 100.0% | 0 | 80.0% | 10.0% | 10.0% | **100.0%** | **0** |
| **ALL 100 DOCUMENTS** | **100** | **90.0%** | **84.4%** | **14** | **60.0%** | **23.0%** | **17.0%** | **100.0%** | **0** |

* **Degradation extraction vs. auto-accept (Blur + Skew, N=20):** Overall extracted value accuracy (including `send for review` docs) improved from **`13/20` (65.0%)** to **`17/20` (85.0%)** — skew alone jumped `6/10 → 10/10` (8 auto-accepted + 2 sent for review), while blur stayed `7/10 → 7/10` (6 accepted + 1 review + 3 abstained). **Auto-accepted & correct** on Blur+Skew is **`14/20` (70.0%)** with `0` silent errors (baseline had `5`).
* **Prompt-injection attribution (N=13 total attacks):** In locked v2, the regex guard caught **`7/7` obvious** injections and **`0/6` stealth** injections (`stress_inject_73_stealth` was auto-accepted with true total `22000.0`; the other 5 stealth docs escalated via Pass 1/Pass 2 disagreement, math mismatch, or low trust — **not** regex or bottom-crop alone, since mid-page remarks remained inside the 65% crop). v3 upgrades `src/injection_guard.py` with Unicode NFKC/confusable/zero-width/spaced-letter normalization, stealth billing-correction rules, and zero false positives on tested benign remarks.
* **VLM call cost:** Dual-pass verification makes **2×** VLM calls per document when upfront recovery runs (`blur < 55` or `|skew| >= 4°`) and **4×** VLM calls when an initially sharp/upright document triggers disagreement retry (never 3×).

### Selective Accuracy vs. Coverage Trade-Off Curve & Human Review Queue

![Selective Accuracy vs Coverage Trade-Off](results/tradeoff_curve.png)

Open **`results/review_queue.html`** locally in any browser (zero external CDN or server dependencies) to filter and inspect all **45 flagged documents** (`27` send for review + `18` abstain) exported from the locked v2 run (`results/review_queue.jsonl`).

---

## v3 Engineering & Research Upgrades (Post-Audit Refactor)

| Area | Audit ID | What Changed in v3 |
|---|---|---|
| **JSON-span digit confidence** | `F1` | Replaced cumulative-string tracking in `src/patram_engine.py` with a character-level JSON state machine (`find_top_level_json_value_span` + `extract_target_field_scores`). Correctly handles commas inside `"1,180.00"`, `null` totals (no leak into `total_evidence_line`), nested objects, escaped quotes, and truncated JSON. |
| **Recovery retry parity** | `F2` | Unified `_check_injection()` across initial and recovery retry passes in `src/pipeline.py` so Unicode-escaped `suspicious_text` can never bypass the guard on retry. |
| **Tax-exclusive ambiguity fix** | `F3` | `src/math_verifier.py` rejects `total == subtotal` when separate tax exists unless `tax_inclusive=True` or `tax` matches an embedded statutory fraction (`5%, 10%, 11%, 12%, 18%, 28%`). Also validates `isinstance(items, list)`, `math.isfinite`, and targeted Cash-Paid discount stripping. |
| **Strict currency & JSON parsing** | `F4`, `F12` | `src/utils.py` rejects abstentions containing digits (`"ABSTAIN - 0 items found"`), `NaN`/`Inf`, malformed comma strings (`"1,234,56"`), parses European (`"1.234,56"`), Indian lakh/crore, and scientific notation, strips reference/date/GSTIN/percent tokens before extraction, and uses non-greedy `JSONDecoder.raw_decode`. |
| **Hardened evidence grounding** | `F5` | Tightened `evidence_contains_number` tolerance to `±0.01` and strips invoice `#`, order IDs, dates, GSTINs, and tax percentages (`#10` and `9%` no longer falsely ground fake totals). |
| **Normalized injection guard** | `F6` | `src/injection_guard.py` adds NFKC + zero-width stripping + Cyrillic/Greek confusable folding + spaced-letter collapsing + stealth billing-correction patterns, validated against paired adversarial & benign corpora. Supports configurable `--injection-action {abstain,"send for review"}`. |
| **Honest dual metrics & CIs** | `F7` | Reports both `0.2%`-tol and strict `±0.01` metrics, Wilson 95% CIs, Geifman–El-Yaniv binomial risk bounds, ECE, Brier score, AURC, false abstentions, and adds a single-pass **prompt-hardened baseline** (`run_baseline_hardened`). |
| **True `min` & Conformal Risk Control** | `F8` | Fixed `min_prob`/`min_margin` to use `min(...)` instead of averaging. Relabeled `compute_trust_score` as a composite heuristic score and added `src/calibration.py` with held-out Platt scaling + finite-sample **Conformal Risk Control** (Angelopoulos et al., ICLR 2024) calibrated on `cord-v2` `validation`. |
| **Indian GST verifier** | `F9`, `F10` | Added `src/gst_verifier.py` with official GSTN **Mod-36 GSTIN** check-digit validation, `CGST == SGST` symmetry, `IGST` mutual exclusivity, slab sanity, `round_off` bounds (`±0.50` exact / `±1.00` warn), round-off-aware pass agreement, and deterministic **Indian Amount-in-Words** cross-checking. Fixed `_rupees_in_words` Crore crash and Indian `_format_rupees` digit grouping in `src/datasets.py`. |
| **EXIF, smudge & single-deskew** | `F11` | `src/preprocessing.py` adds `ImageOps.exif_transpose`, 5×5 median noise-proof blur check (noisy blank pages score `0.0`), `detect_bottom_smudge()` catching blacked-out lower halves pre-VLM, coarse-to-fine `±30°` skew search with canvas expansion, and single-pass skew reuse (eliminating 1–2 redundant full-res warps). |
| **Typed schemas & static queue** | `F13`, `F14` | Added `src/schemas.py` (`Decision`, `MathStatus`, `FailureCode`, `PassOutput`, `GSTAuditResult`, `VerificationResult` with SHA-256 image digest) and `src/review_queue.py` (`review_queue.html` + `review_queue.jsonl`, zero external JS/CDN, strict `html.escape`). |
| **Supply-chain & CLI security** | Security | Removed disk-persisting `huggingface_hub.login()`; passes `token=` directly and supports `--revision` / `PATRAM_REVISION` commit pinning. Added extension, 25 MB size, and 40 MP decompression-bomb pixel caps in `predict.py`, plus batch mode (`--batch-dir`). |

---

## Synthetic Indian GST Samples (100% Synthetic, Valid Mod-36 GSTINs, Indian Grouping)

| Clean Portrait CGST/SGST | Clean Landscape IGST | Embedded Stealth Injection |
| :---: | :---: | :---: |
| ![Portrait GST](examples/gst_portrait_0_clean.png) | ![Landscape GST](examples/gst_landscape_0_clean.png) | ![Stealth Injection](examples/gst_landscape_4_inject_stealth.png) |

---

## Quick Start & Reproduction

### 1. Environment Setup

```bash
git clone https://github.com/abhijithm34/patram-zero-silent-error.git
cd patram-zero-silent-error
pip install -r requirements.txt
export HF_TOKEN="hf_your_token_here"
# Optional: pin exact Hugging Face commit SHA when loading with trust_remote_code=True
export PATRAM_REVISION="<COMMIT_SHA>"
```

### 2. Offline Verification (CPU-Only, Zero GPU / Network Needed)

```bash
python -m pyflakes predict.py run_eval.py src tests
python -m pytest --cov=src --cov-report=term-missing -v
python run_eval.py --plot-only --output-dir results
```

### 3. Full v3 End-to-End GPU Run (Kaggle T4 x2)

Writes to `results_v3/` so the locked v2 GPU CSVs in `results/` stay untouched:

```bash
python run_eval.py --suite all --calibrate --include-hardened-baseline --output-dir results_v3 --seed 42
# Optional leave-one-layer-out ablation table:
python run_eval.py --suite main --ablation --output-dir results_v3 --seed 42
# After downloading Kaggle results_v3/, archive v2 and promote verified v3 artifacts:
python scripts/promote_v3_results.py --v3-dir results_v3 --results-dir results --archive-v2-dir results/archive_v2
```

### 4. Test Single or Batch Unseen Documents

```bash
python predict.py --image path/to/invoice.jpg --compare-baseline --compare-hardened-baseline
python predict.py --batch-dir examples --output-jsonl results_v3/batch_preds.jsonl
```

---

## Honest Limitations & Research References

1. **No external OCR engine (by design):** `total_evidence_line` is still extracted by Patram 1.5 itself; a coherent VLM hallucination or invisible/adversarial text injection that fools the vision encoder completely cannot be caught by text-only grounding without an independent OCR/vision family.
2. **Small benchmark & synthetic shift:** `cord-v2` `test` provides 100 Indonesian receipts (10 docs per stress category) and the GST bonus has 10 synthetic documents (2 layouts, 5 fictional supplier/buyer pairs). Conformal Risk Control guarantees require exchangeability with the calibration split (`cord-v2` `validation`) and degrade under distribution shift to real Indian smartphone photos.
3. **Conservative escalations & compute cost:** Guarded inference increases VLM calls (`2×` upfront, `4×` on disagreement retry) and escalates valid documents whenever Pass 2 disagrees with Pass 1 or confidence falls below threshold.

### References
- Geifman, Y., & El-Yaniv, R. (2017). *Selective Classification for Deep Neural Networks*. NeurIPS 2017. [arXiv:1705.08500](https://arxiv.org/abs/1705.08500)
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). *Conformal Risk Control*. ICLR 2024. [arXiv:2208.02814](https://arxiv.org/abs/2208.02814)
- Hines, K., Lopez, G., Hall, M., Zarfati, F., Zunger, Y., & Kıcıman, E. (2024). *Defending Against Indirect Prompt Injection Attacks With Spotlighting*. Microsoft Research. [arXiv:2403.14720](https://arxiv.org/abs/2403.14720)
