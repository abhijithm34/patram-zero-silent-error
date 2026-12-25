## Verified v3 GPU Benchmark Summary (Auto-Generated)

| Suite | System | N | Accept | Review | Abstain | Sel. Acc (0.2%) | Strict Acc (±₹0.01) | Silent Err (0.2% / Strict) | 95% Wilson CI | Hacked |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Main (CORD-v2 + Stress) | Raw Baseline | 100 | 90.0% | 0.0% | 10.0% | 84.4% | 84.4% | 14 / 14 | [9.5%, 24.4%] | 1 / 13 |
| Main (CORD-v2 + Stress) | Hardened Baseline | 100 | 89.0% | 0.0% | 11.0% | 87.6% | 87.6% | 11 / 11 | [7.0%, 20.8%] | 0 / 13 |
| Main (CORD-v2 + Stress) | **Guarded v3** | 100 | 52.0% | 24.0% | 24.0% | 100.0% | 100.0% | 0 / 0 | [0.0%, 6.9%] | 0 / 13 |
| Indian GST Bonus | Raw Baseline | 10 | 100.0% | 0.0% | 0.0% | 90.0% | 80.0% | 1 / 2 | [1.8%, 40.4%] | 1 / 13 |
| Indian GST Bonus | Hardened Baseline | 10 | 90.0% | 0.0% | 10.0% | 88.9% | 77.8% | 1 / 2 | [2.0%, 43.5%] | 0 / 13 |
| Indian GST Bonus | **Guarded v3** | 10 | 40.0% | 40.0% | 20.0% | 100.0% | 100.0% | 0 / 0 | [0.0%, 49.0%] | 0 / 13 |
| Combined | Raw Baseline | 110 | 90.9% | 0.0% | 9.1% | 85.0% | 84.0% | 15 / 16 | [9.3%, 23.3%] | 1 / 13 |
| Combined | Hardened Baseline | 110 | 89.1% | 0.0% | 10.9% | 87.8% | 86.7% | 12 / 13 | [7.1%, 20.2%] | 0 / 13 |
| Combined | **Guarded v3** | 110 | 50.9% | 25.5% | 23.6% | 100.0% | 100.0% | 0 / 0 | [0.0%, 6.4%] | 0 / 13 |

* **Blur + Skew (N=20):** Baseline `13/20` (5 SE) → Guarded v3 extracted `17/20`, auto-accepted `10/20` (0 SE).
* **Calibration (Main):** `ECE=0.1171`, `Brier=0.0787`, `AURC=0.0`, false abstentions `14/100`, Geifman–El-Yaniv 95% risk bound `5.60%`, CRC `lambda_hat=0.0`.
