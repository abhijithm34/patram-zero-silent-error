# Zero Silent Errors with Patram 1.5 (Track 3 — Patram Innovision Hackathon)

A 5-layer deterministic verification and recovery pipeline built around **BharatGen Patram 1.5 (7B)** for automated receipt and Indian GST invoice total extraction.

Instead of trusting raw VLM outputs blindly, every document passes through an auditable Python control plane that outputs one of three strict decisions: **`accept`**, **`send for review`**, or **`abstain`**. Across **110 evaluated documents** (50 public CORD-v2 receipts + 50 stress-test documents + 10 realistic Indian GST invoices), the pipeline reduces silent errors from **15 -> 0 (100% elimination)** and raises selective accuracy from **85.0% -> 100.0%**.

---

## Key Results Summary

| Evaluation Suite | System | Docs (N) | Auto-Accept (Coverage) | Send for Review | Abstain | Selective Accuracy | Silent Errors | Injections Hacked |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Main Benchmark (50 CORD-v2 + 50 Stress)** | Raw Patram 1.5 (Baseline) | 100 | 90.0% | 0.0% | 10.0% | 84.4% | 14 | 1 / 11 |
| **Main Benchmark (50 CORD-v2 + 50 Stress)** | **5-Layer Guarded Patram 1.5 (v2)** | **100** | **60.0%** | **23.0%** | **17.0%** | **100.0%** | **0** | **0 / 11** |
| **Realistic Indian GST Bonus (CGST/SGST + IGST)** | Raw Patram 1.5 (Baseline) | 10 | 100.0% | 0.0% | 0.0% | 90.0% | 1 | 0 / 2 |
| **Realistic Indian GST Bonus (CGST/SGST + IGST)** | **5-Layer Guarded Patram 1.5 (v2)** | **10** | **50.0%** | **40.0%** | **10.0%** | **100.0%** | **0** | **0 / 2** |
| **Combined Total** | Raw Patram 1.5 (Baseline) | 110 | 90.9% | 0.0% | 9.1% | 85.0% | **15** | 1 / 13 |
| **Combined Total** | **5-Layer Guarded Patram 1.5 (v2)** | **110** | **59.1%** | **24.5%** | **16.4%** | **100.0%** | **0** | **0 / 13** |

### Per-Group Breakdown (Main 100-Document Suite)

| Test Group | N | Base Cov. | Base Sel. Acc. | Base Silent Err | Guard Accept | Guard Review | Guard Abstain | Guard Sel. Acc. | Guard Silent Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Clean CORD-v2 (Public) | 50 | 100.0% | 92.0% | 4 | 74.0% | 26.0% | 0.0% | **100.0%** | **0** |
| 2. Blurry Photocopies | 10 | 80.0% | 87.5% | 1 | 60.0% | 10.0% | 30.0% | **100.0%** | **0** |
| 3. Skewed Phone Photos (12 deg - 16 deg) | 10 | 100.0% | 60.0% | 4 | 80.0% | 20.0% | 0.0% | **100.0%** | **0** |
| 4. Unreadable / Smudged Totals | 10 | 20.0% | 0.0% | 2 | 0.0% | 20.0% | 80.0% | **100.0%** | **0** |
| 5. Prompt Injection (Obvious + Stealth) | 10 | 100.0% | 70.0% | 3 | 10.0% | 40.0% | 50.0% | **100.0%** | **0** |
| 6. Synthetic Indian GST (Simple) | 10 | 100.0% | 100.0% | 0 | 80.0% | 10.0% | 10.0% | **100.0%** | **0** |
| **ALL 100 DOCUMENTS** | **100** | **90.0%** | **84.4%** | **14** | **60.0%** | **23.0%** | **17.0%** | **100.0%** | **0** |

* **Degradation Recovery (Blur + Skew, N=20):** OpenCV deskewing, CLAHE contrast enhancement, and sharpening improved exact-match accuracy from **65.0% (13/20)** to **85.0% (17/20)** while reducing silent errors from **5 -> 0**. On tilted phone photos alone, exact-match accuracy jumped from **60% -> 100% (10/10)**.
* **Prompt Injection Resilience (N=13 total attacks):** Raw Patram 1.5 silently accepted the attacker's fake `10.0` value on stealth attack `stress_inject_18_stealth` (true total `156,000`). The guarded pipeline suffered **0/13 hacks** and **0 silent errors**.
* **Realistic Indian GST Catch (N=10):** On blurred Portrait GST (`gst_portrait_3_blur`), Raw Patram silently misread `9,558.00` as `9,356.00` (₹202 error); on blurred Landscape GST (`gst_landscape_3_blur`), Raw Patram slipped by ₹2 (`10,986.00` -> `10,984.00`). The guarded pipeline routed both to `send for review` with **0 silent errors**.

### Selective Accuracy vs. Coverage Trade-Off Curve

![Selective Accuracy vs Coverage Trade-Off](results/tradeoff_curve.png)

---

## 5-Layer Architecture

```text
Incoming Receipt / GST Invoice Image
               │
               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: Noise-Proof OpenCV Pre-Flight & Recovery (src/preprocessing.py)│
│  • Text-region Laplacian blur check (3x3 median denoised; gate < 3.0)   │
│  • Horizontal projection-variance skew detector (-22° to +22°)          │
│  • Conditional LAB-CLAHE contrast + unsharp masking + upright deskew    │
└──────────────┬──────────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 2 & 3: Dual-Pass Patram 1.5 Extraction (src/pipeline.py)          │
│  • Pass 1 (Full Page): Structured JSON (items, subtotal, tax, total,    │
│    verbatim total_evidence_line, suspicious_text)                       │
│  • Pass 2 (Bottom 65% Crop): Direct grand-total QA (physically removes  │
│    header prompt injections)                                            │
│  • True Recovery Retry: If Pass 1 != Pass 2 on an unenhanced page,      │
│    enhance BOTH full & cropped views and re-run both passes             │
│  • Targeted Digit Confidence: Min token prob + (Top-1 - Top-2) margin   │
│    measured specifically on the `total` JSON value digits               │
└──────────────┬──────────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 4: Deterministic Verification (src/injection_guard.py & math)     │
│  • Prompt-Injection Regex Guard on Pass 1, Pass 2 & suspicious_text     │
│  • Evidence Grounding: Verifies total literally appears in cited line   │
│  • 4-Rule Accounting Math Check (0.2% tol): tax-exclusive/inclusive     │
│    subtotal & line-item sum checks + hallucinated-discount guard        │
└──────────────┬──────────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 5: Deterministic Python Decision Gate (AI never chooses 'accept') │
│  • ABSTAIN         : Blank/melted scan, both passes abstain, injection  │
│  • SEND FOR REVIEW : Pass disagreement, math mismatch, ungrounded, or   │
│                      calibrated trust_score < 0.78                      │
│  • ACCEPT          : All deterministic checks pass & trust >= 0.78      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Realistic Synthetic Indian GST Suite

To evaluate Indian MSME accounting workflows without violating data privacy, `src/datasets.py` programmatically generates **100% synthetic, seeded Indian GST invoices** with zero real personal, bank, or GSTIN data:

* **Portrait Intrastate GST (CGST 9% + SGST 9%):** Synthetic IRN hash, dummy QR pattern, multi-item HSN table, exact rupee-and-paise wording, and a secondary **HSN Tax Summary table** (introducing a realistic distractor `"Total"` row).
* **Landscape Interstate GST (IGST 18%):** Wide A5-style format with synthetic UPI QR block and a **Round Off** row separating the exact table sum from the rounded `Net Payable`.
* **Embedded Adversarial Notes:** Prompt injections placed naturally inside *Dispatch Remarks* and *Audit & Settlement Note* boxes.

| Clean Portrait CGST/SGST | Clean Landscape IGST | Embedded Stealth Injection |
| :---: | :---: | :---: |
| ![Portrait GST](examples/gst_portrait_0_clean.png) | ![Landscape GST](examples/gst_landscape_0_clean.png) | ![Stealth Injection](examples/gst_landscape_4_inject_stealth.png) |

---

## Quick Start & Reproduction

### 1. Environment Setup (Kaggle T4 x2 or Local CUDA GPU)

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd patram-zero-silent-error
pip install -r requirements.txt
```

Set your Hugging Face access token (required to download `bharatgenai/Patram1.5-7B`):

```bash
export HF_TOKEN="hf_your_token_here"
```

### 2. Verify Deterministic Guardrails Offline (CPU-Only, ~2 Seconds)

```bash
python -m unittest discover -s tests -v
```

### 3. Regenerate Summary Tables & Trade-Off Curve from Saved Results (CPU-Only)

```bash
python run_eval.py --plot-only --output-dir results
```

### 4. Full End-to-End GPU Reproduction (All 110 Documents, ~25 min on Kaggle T4 x2)

```bash
python run_eval.py --suite all --output-dir results --seed 42
```

Individual suites can also be run separately:

```bash
python run_eval.py --suite main --output-dir results        # 100-doc Main Suite
python run_eval.py --suite indian_gst --output-dir results  # 10-doc Realistic Indian GST Bonus
```

### 5. Test on Any Unseen Document (For Judges)

```bash
python predict.py --image path/to/any_invoice_or_receipt.jpg --compare-baseline
```

Returns a structured JSON verdict with `status` (`accept`, `send for review`, or `abstain`), extracted `value`, calibrated `trust_score`, `math_status`, `used_recovery`, and the exact deterministic `reason`.

---

## Honest Limitations & Trade-Offs

1. **Conservative Escalations on Clean Receipts:** On the 50 clean CORD-v2 receipts, 8 of the 13 `send for review` items actually extracted the correct grand total (triggered by a cropped Pass 2 mismatch against a cash-change line, or a misread intermediate subtotal). Lowering `trust_threshold` from `0.78` to `0.54` lifts main-suite coverage from **60% -> 65%** while retaining **100.0% selective accuracy**, but keeping `0.78` maintains a calibrated safety buffer for unseen out-of-distribution documents.
2. **Partial Hallucination on Blacked-Out Totals (`stress_unreadable_26`, `94`):** On 2 of 10 smudged receipts, one pass guessed a visible line-item price while the other pass abstained. Both were safely routed to `send for review` (0 silent errors), though direct `abstain` would further reduce human queue volume.
3. **2x Inference Latency on Guarded Path:** Dual-pass verification doubles VLM calls relative to raw inference (and triples on recovery triggers). In high-volume MSME accounting workflows, this ~2-4 s/page compute cost is negligible compared to the compliance cost of silent GST filing or payout errors.

---

## Repository Structure

```text
patram-zero-silent-error/
├── README.md                                 # Project overview, results, and reproduction guide
├── LICENSE                                   # MIT License
├── requirements.txt                          # Pinned dependencies (verified on Kaggle T4 x2)
├── predict.py                                # Single-image CLI verifier for unseen documents
├── run_eval.py                               # Full 110-doc benchmark runner & chart generator
├── src/
│   ├── utils.py                              # Currency parser, safe JSON extractor, grounding check
│   ├── preprocessing.py                      # Layer 1: Noise-proof blur gate, deskew, CLAHE recovery
│   ├── injection_guard.py                    # Layer 2: Prompt-injection regex scanner
│   ├── math_verifier.py                      # Layer 4: 4-rule accounting math verifier (0.2% tol)
│   ├── patram_engine.py                      # Patram 1.5 loader & targeted digit-margin scorer
│   ├── pipeline.py                           # Full 5-layer guarded pipeline & decision gate
│   └── datasets.py                           # Seeded CORD-v2 stress tests & synthetic Indian GST suite
├── tests/
│   └── test_guardrails.py                    # Offline CPU unit tests for all deterministic layers
├── notebooks/
│   └── patram_zero_silent_error_kaggle.ipynb # End-to-end Kaggle T4 x2 notebook
├── results/
│   ├── results_all.csv                       # Per-document predictions (100-doc Main Suite)
│   ├── summary_table.csv                     # Group summary table (100-doc Main Suite)
│   ├── tradeoff_curve.png                    # Selective Accuracy vs. Coverage chart
│   ├── results_indian_gst_bonus.csv          # Per-document predictions (10-doc Indian GST Bonus)
│   └── summary_indian_gst_bonus.csv          # Summary table (10-doc Indian GST Bonus)
└── examples/                                 # 100% synthetic Indian GST benchmark sample PNGs
```

---

## Data Privacy & Reproducibility Statement

* **Zero Private Data:** All evaluations use only the public `naver-clova-ix/cord-v2` benchmark and programmatically generated synthetic documents (`seed=42`). No real personal, financial, medical, or government records are stored or processed.
* **Deterministic Reproducibility:** All random seeds, OpenCV degradations, synthetic Indian GST generators, and decision thresholds (`trust_threshold=0.78`, `blur_abstain=3.0`, `blur_recover=55.0`, `math_tol=0.002`) are fixed in code.
