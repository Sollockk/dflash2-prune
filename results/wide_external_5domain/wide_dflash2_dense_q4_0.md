# Monarch-EAGLE Speculative Drafter — Benchmark & Failure-Mode Report

- **Timestamp (UTC):** `2026-12-28T03:03:51.692438+00:00`
- **Device:** `NVIDIA H200 NVL`
- **Architecture / Quant:** `dense_dflash2_baseline` / `q4_0`
- **Target Model:** `/workspace/models/meta-models__Muse-Glimmer-1.5-30B`
- **Quantization Fidelity:** `head_max_err=0.0`, `head_rmse=0.0`, `body_max_err=0.10645`, `ternary_sparsity=None`
- **Clock Stability Audit:** start `36.93 tok/s` → end `36.91 tok/s` (`-0.06%`) (stable)

## 1. Executive Summary (Expected Wins vs Failure Modes)

| Regime | Configs | Mean Wall Speedup | Min / Max Wall | Mean HBM Cut | Mean Shortlist Cov | Mean 0-Acc Rate | Wall Regressions (`<0.98×`) | Native Proj Regressions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Expected-Win Regimes** | `4` | `1.694×` | `1.491×` / `1.985×` | `2.567×` | `100.0%` | `39.8%` | `0` | `0` |
| **Failure-Mode Stress Tests** | `6` | `2.133×` | `1.326×` / `2.980×` | `3.827×` | `100.0%` | `35.7%` | `0` | `0` |
| **Overall** | `10` | `1.957×` | `1.326×` / `2.980×` | `3.323×` | `100.0%` | `37.3%` | `0` | `0` |

## 2. Full Per-Category Results

| Category | Regime | `K` | `T` | Stock `tok/s` | Spec `tok/s` | Wall Speedup | Status | HBM Cut | Mean Acc (Breakeven) | 0-Acc Rate | Shortlist Cov | Draft / Verify `ms` | Proj Native (`0.5ms`) | Parity |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ext_humaneval_code` | `failure_mode` | `15` | `0.0` | `36.18` | `76.68` | `2.119×` (`+111.9%`) | WIN | `4.900×` | `3.93` (`1.27`) | `34.7%` | `100.0%` | `18.6 / 44.2` | `3.03×` | `100.00%` |
| `ext_humaneval_code` | `failure_mode` | `15` | `0.7` | `36.79` | `84.49` | `2.297×` (`+129.7%`) | WIN | `4.053×` | `3.08` (`0.73`) | `35.6%` | `100.0%` | `9.4 / 37.7` | `2.88×` | `100.00%` |
| `ext_gsm8k_math` | `failure_mode` | `15` | `0.0` | `36.03` | `107.37` | `2.980×` (`+198.0%`) | WIN | `4.980×` | `4.02` (`0.63`) | `17.3%` | `100.0%` | `9.7 / 35.5` | `3.83×` | `100.00%` |
| `ext_gsm8k_math` | `failure_mode` | `15` | `0.7` | `36.85` | `96.72` | `2.625×` (`+162.5%`) | WIN | `4.563×` | `3.59` (`0.70`) | `18.6%` | `100.0%` | `8.9 / 37.2` | `3.28×` | `100.00%` |
| `ext_ultrachat_test` | `expected_win` | `15` | `0.0` | `35.10` | `59.36` | `1.691×` (`+69.1%`) | WIN | `2.693×` | `1.71` (`0.57`) | `37.6%` | `100.0%` | `9.3 / 35.4` | `2.13×` | `100.00%` |
| `ext_ultrachat_test` | `expected_win` | `15` | `0.7` | `36.69` | `58.97` | `1.607×` (`+60.7%`) | WIN | `2.470×` | `1.48` (`0.51`) | `40.4%` | `100.0%` | `6.3 / 35.0` | `1.89×` | `100.00%` |
| `ext_minipile_test` | `expected_win` | `15` | `0.0` | `37.15` | `73.76` | `1.985×` (`+98.5%`) | WIN | `2.822×` | `1.84` (`0.39`) | `36.5%` | `100.0%` | `5.6 / 31.9` | `2.34×` | `100.00%` |
| `ext_minipile_test` | `expected_win` | `15` | `0.7` | `36.69` | `54.72` | `1.491×` (`+49.1%`) | WIN | `2.285×` | `1.30` (`0.51`) | `44.7%` | `100.0%` | `6.2 / 34.9` | `1.75×` | `100.00%` |
| `ext_oasst2_multilingual` | `failure_mode` | `15` | `0.0` | `36.10` | `52.33` | `1.450×` (`+45.0%`) | WIN | `2.337×` | `1.35` (`0.60`) | `51.2%` | `100.0%` | `9.2 / 35.0` | `1.81×` | `100.00%` |
| `ext_oasst2_multilingual` | `failure_mode` | `15` | `0.7` | `36.92` | `48.96` | `1.326×` (`+32.6%`) | WIN | `2.128×` | `1.14` (`0.59`) | `56.6%` | `100.0%` | `7.4 / 35.7` | `1.59×` | `100.00%` |

## 3. Failure Modes & Where Speculative Drafting Reduces Performance (`< 1.0×`)

No wall-clock regressions (`< 0.98×`) were observed in this run.

> **Note on Projected Native Speedup:** `Proj Native (0.5ms)` is an analytical projection assuming native C++/CUDA L2-resident draft latency of `0.5 ms/sweep` using the measured `mean_accepted_per_sweep`, `stock_ms_per_tok`, and `verify_ms_per_sweep`. Always rely on measured wall-clock numbers for actual PyTorch throughput.
