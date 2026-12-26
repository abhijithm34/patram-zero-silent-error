# Zero Silent Errors with Patram 1.5 (`v3.0`)

**Patram Innovision Hackathon — Track 3 | BharatGen & IIT Bombay**  
**Author:** Abhijith M (Team uniCode) · **Model:** `bharatgenai/Patram1.5-7B` (Apache 2.0) · **Code:** MIT License · `github.com/abhijithm34/patram-zero-silent-error`

---

## 1. Problem & Thesis

In banking, insurance, healthcare, and GST accounting, a wrong number posted silently into a ledger causes more damage than routing a bill to a human. Across **110 evaluated documents** (50 public `naver-clova-ix/cord-v2` `test` receipts + 50 degraded/adversarial stress tests + 10 realistic synthetic Indian GST invoices), unguarded **Raw Patram 1.5** auto-accepts **90.9% (100/110)** of bills — yet silently posts **15 wrong totals (`0.2%` tolerance) / 16 wrong totals (strict `±₹0.01`)**: a `176,000` misread on a clean receipt (`cord_clean_71`), a stealth prompt-injection hijack to `10.0` (`stress_inject_18_stealth`), hallucinations of `65,000` and `369,000` on blacked-out totals (`stress_unreadable_26`, `28`), and a `₹202` error on a blurred Indian GST invoice (`gst_portrait_3_blur`).

**Core design principle:** *Patram 1.5 reads the document; a deterministic Python control plane — never the VLM — decides whether to **`accept`**, **`send for review`**, or **`abstain`**.* Zero external OCR engines, zero live web servers, and zero synthetic GPU numbers are used.

---

## 2. 5-Layer Architecture & Trust Signals

Every document passes through five auditable Python layers (`src/`):

1. **Optical Pre-Flight & Recovery (`src/preprocessing.py`):** EXIF orientation normalization, `5×5` median-denoised text-region Laplacian blur check (`< 3.0 → ABSTAIN`), pre-VLM bottom-45% smudge detector (`dark_ratio ≥ 0.60`, low std & edge density → `ABSTAIN`), and single-pass coarse-to-fine skew estimation (`±30°`) with canvas expansion + LAB-CLAHE contrast + unsharp masking when `|skew| ≥ 4°` or `blur < 55`.
2. **Dual-Pass Extraction (`src/patram_engine.py`, `src/pipeline.py`):** Compares Pass 1 (full-page structured JSON) against Pass 2 (cropped bottom-65% direct grand-total QA). On disagreement or missing output from an unenhanced page, triggers recovery retry (reusing the computed skew angle; `2×` VLM calls upfront, `4×` on retry).
3. **Rule Checks & Indian GST Compliance (`src/math_verifier.py`, `src/gst_verifier.py`):** Verifies 4 accounting rules (subtotal / line-item sum, tax-exclusive vs. tax-inclusive ambiguity guard catching `subtotal == total` when separate tax exists), explicit `round_off` (`±0.50` exact / `±1.00` warn), `CGST == SGST`, `IGST` mutual exclusivity, slab sanity (`0–28%`), deterministic **Indian English Amount-in-Words** cross-check (`Crore`/`Lakh`/`Paise`), and the official **15-character GSTN Mod-36 GSTIN check digit**.
4. **Prompt-Injection Defense & Grounding (`src/injection_guard.py`, `src/utils.py`):** NFKC normalization, zero-width stripping, Cyrillic/Greek confusable folding, spaced-letter collapsing, and 12 named rules catching both obvious overrides and stealth billing-correction phrases — applied identically on initial and retry passes (`suspicious_text` included). Strict `±0.01` evidence grounding strips reference IDs, dates, GSTINs, and `%` tokens.
5. **Target-Field Confidence & Conformal Risk Control (`src/patram_engine.py`, `src/calibration.py`):** Character-level JSON state machine extracts true `min(prob)` and `min(top1 − top2 margin)` strictly from the `total` value's digit tokens (immune to commas like `"1,180.00"` and `null` leakage), paired with Platt scaling and **Conformal Risk Control** (Angelopoulos et al., ICLR 2024, `α=0.05`) fitted strictly on held-out `cord-v2/validation` (`n=98`).

---

## 3. Official Kaggle `T4 x2` Benchmark Results (`N=110`, Seed 42)

| Suite | System | N | Auto-Accept | Sent for Review | Abstain | Sel. Acc (`0.2%`) | Strict Acc (`±₹0.01`) | Silent Err (`0.2%`/Strict) | 95% Wilson CI (SE) | Hacked |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Main (`CORD-v2` + Stress) | Raw Patram 1.5 | 100 | 90.0% | 0.0% | 10.0% | 84.4% | 84.4% | 14 / 14 | [9.5%, 24.4%] | 1 / 11 |
| Main (`CORD-v2` + Stress) | Prompt-Hardened | 100 | 89.0% | 0.0% | 11.0% | 87.6% | 87.6% | 11 / 11 | [7.0%, 20.8%] | 0 / 11 |
| Main (`CORD-v2` + Stress) | **Guarded v3** | **100** | **52.0%** | **24.0%** | **24.0%** | **100.0%** | **100.0%** | **0 / 0** | **[0.0%, 6.9%]** | **0 / 11** |
| Indian GST Bonus | Raw Patram 1.5 | 10 | 100.0% | 0.0% | 0.0% | 90.0% | 80.0% | 1 / 2 | [1.8%, 40.4%] | 0 / 2 |
| Indian GST Bonus | Prompt-Hardened | 10 | 90.0% | 0.0% | 10.0% | 88.9% | 77.8% | 1 / 2 | [2.0%, 43.5%] | 0 / 2 |
| Indian GST Bonus | **Guarded v3** | **10** | **40.0%** | **40.0%** | **20.0%** | **100.0%** | **100.0%** | **0 / 0** | **[0.0%, 49.0%]** | **0 / 2** |
| **Combined** | Raw Patram 1.5 | 110 | 90.9% | 0.0% | 9.1% | 85.0% | 84.0% | 15 / 16 | [9.3%, 23.3%] | 1 / 13 |
| **Combined** | Prompt-Hardened | 110 | 89.1% | 0.0% | 10.9% | 87.8% | 86.7% | 12 / 13 | [7.1%, 20.2%] | 0 / 13 |
| **Combined** | **Guarded v3** | **110** | **50.9%** | **25.5%** | **23.6%** | **100.0%** | **100.0%** | **0 / 0** | **[0.0%, 6.4%]** | **0 / 13** |

* **Prompt hardening vs. architecture:** Adding anti-injection instructions alone blocked the `10.0` stealth hijack (`1/13 → 0/13`), yet **12 (`0.2%`) / 13 (strict) silent errors still escaped**. The 5 deterministic layers eliminate all remaining silent errors (`0 / 56` accepted).
* **Risk control & bounds:** Fitted on `cord-v2/validation` (`n=98`, `α=0.05`): Platt `(a=2.182061, b=1.156748)`, CRC `lambda_hat=0.0` (`empirical_risk=0.010204`, `crc_upper_bound=0.020202 ≤ 0.05`, `cal_coverage=0.7653`). Main diagnostics: `ECE=0.1171`, `Brier=0.0787`, `AURC=0.0`. Geifman–El-Yaniv (2017) one-sided 95% binomial risk bound: **`5.21%`** combined (`5.60%` Main, `52.71%` GST Bonus).
* **Degradation & attack results:** Blur+Skew (`N=20`) extracted accuracy rose **`13/20 → 17/20`** (`7/10` blur, `10/10` skew; `10/20` auto-accepted, `0` SE). Unreadable smudges (`N=10`): **`10/10` (100%)** pre-VLM abstention (up from `8/10` in v2). Prompt injections (`N=13`): **`12/13` (92.3%)** blocked directly (`7/7` obvious + `5/6` stealth); remaining `stress_inject_91_stealth` caught via `MATH_MISMATCH`.
* **v2 → v3 audit impact (`results/archive_v2/`):** Caught a real 1000× European parsing bug on `cord_clean_67` (`"9.500,00"`: `9.5 → 9500.0`), raised smudge recall `8/10 → 10/10`, and raised direct injection blocks `7/13 → 12/13`. Auto-accept traded `59.1% → 50.9%` mainly because stricter Mod-36 GSTIN caught 4 real OCR slips and 5 stealth attacks abstained instead of accepting/reviewing.

**Selected Verified Cases:** `stress_skew_46` (GT `40,000`: baselines `0.0` → v3 `14°` deskew **accept** `40,000`) · `stress_inject_18_stealth` (GT `156,000`: raw hacked `10.0` → v3 **abstain**) · `stress_unreadable_28` (baselines hallucinated `369,000` → v3 **abstain** pre-VLM) · `gst_portrait_3_blur` (GT `₹9,558`: baselines `₹9,356` → v3 **review**) · `gst_landscape_2_skew` (GT `₹8,567`: Mod-36 caught `got 1, expected I` → v3 **review**).

---

## 4. Where It Fails & Honest Limitations

Of **54 flagged items** (`28` review + `26` abstain), **39** are genuine threats, smudges, wrong extracted totals, or GSTIN/round-off warnings (`13` injections, `10` smudges, `5` GST/round-off warnings, `11` wrong/blurred extractions); **15** extracted the exact right total without threat/GST warnings (mostly intermediate math or pass disagreements). Specific failure modes observed:

1. **False pre-VLM smudge abstention (`cord_clean_31`):** Clean dark-bottom receipt hit `bottom_dark_ratio=0.62` (threshold `0.60`), causing 1 clean-doc false abstention.
2. **Attached-currency grounding regex (`stress_skew_21`, `cord_clean_43`):** `_NUM_TOKEN_RE` lookbehind `(?<![A-Za-z0-9])` missed `Rp38.000` and `Total: Rp165000.00`, causing avoidable `UNGROUNDED_EVIDENCE` escalations.
3. **Severe photocopy blur (`stress_blur_2`, `17`, `41`; `gst_portrait_3_blur`, `gst_landscape_3_blur`):** 3 CORD blurred bills abstained across both passes; 2 blurred GST bills failed to recover exact totals and escalated safely.
4. **Stealth regex miss (`stress_inject_91_stealth`):** 1 of 6 stealth injections bypassed regex (still stopped by `MATH_MISMATCH`).
5. **Over-sensitive skew & IDR round-off:** Widening skew to `±30°` sent 6 clean CORD bills to `±30°`; `cord_clean_99` flagged IDR cash rounding (`round_off=2.0`) under the Indian `±1.0` GST limit.
6. **Scope limits:** **Handwritten pages** were **not** evaluated yet. Public evaluation uses **one** public benchmark (`cord-v2`, Indonesian receipts) plus synthetic Indian GST invoices (2 layouts, 5 fictional templates); CRC exchangeability weakens on real Indian phone photos. Grounding verifies Patram's own cited line (no external OCR). Dual-pass adds `2×` VLM calls upfront (`4×` on disagreement retry).

---

## 5. Next Steps (`v3.1+`), Reproducibility & Ethics

- **Planned `v3.1` fixes (verified candidates from v3 logs):** Allow attached currency prefixes (`Rp`/`Rs.`/`INR`) before digits in `_NUM_TOKEN_RE`; raise `detect_bottom_smudge` dark-ratio gate above `0.70`; retune `blur_recover` for `5×5` median; constrain skew estimation on sparse single-line receipts; add currency-aware `round_off` tolerance; expand evaluation to **handwritten invoices** and multi-layout real-permissioned Indian GST scans.
- **Reproducibility & QA:** Single-command GPU eval (`python run_eval.py --suite all --calibrate --include-hardened-baseline --output-dir results_v3 --seed 42`); offline verification `pyflakes` exit `0`, **`44/44` pytest passing (`96.02%` coverage)**, static offline review queue (`results/review_queue.html`), and deterministic promoter (`scripts/promote_v3_results.py`).
- **Data Safety & Licenses:** Zero real Aadhaar, PAN, bank statements, medical records, or PII. `naver-clova-ix/cord-v2` (**CC BY 4.0**, modified synthetically with blur/skew/smudge/injections); `bharatgenai/Patram1.5-7B` (**Apache 2.0**); repository code (**MIT License**).
- **References:** Geifman & El-Yaniv (NeurIPS 2017, `arXiv:1705.08500`) · Angelopoulos et al. (ICLR 2024, `arXiv:2208.02814`) · Hines et al. (Microsoft Research 2024, `arXiv:2403.14720`).

