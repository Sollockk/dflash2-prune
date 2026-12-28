# Monarch-EAGLE Speculative Drafter — Benchmark & Failure-Mode Report

- **Timestamp (UTC):** `2026-12-28T03:16:23.224897+00:00`
- **Device:** `NVIDIA H200 NVL`
- **Architecture / Quant:** `monarch_mlp_dflash2` / `q4_0`
- **Target Model:** `/workspace/models/meta-models__Muse-Glimmer-1.5-30B`
- **Quantization Fidelity:** `head_max_err=0.0`, `head_rmse=0.0`, `body_max_err=0.10791`, `ternary_sparsity=None`
- **Clock Stability Audit:** start `36.1 tok/s` → end `36.05 tok/s` (`-0.14%`) (stable)

## 1. Executive Summary (Expected Wins vs Failure Modes)

| Regime | Configs | Mean Wall Speedup | Min / Max Wall | Mean HBM Cut | Mean Shortlist Cov | Mean 0-Acc Rate | Wall Regressions (`<0.98×`) | Native Proj Regressions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Expected-Win Regimes** | `4` | `1.495×` | `1.355×` / `1.737×` | `2.285×` | `100.0%` | `44.3%` | `0` | `0` |
| **Failure-Mode Stress Tests** | `6` | `1.805×` | `1.109×` / `2.417×` | `3.245×` | `100.0%` | `39.9%` | `0` | `0` |
| **Overall** | `10` | `1.681×` | `1.109×` / `2.417×` | `2.861×` | `100.0%` | `41.6%` | `0` | `0` |

## 2. Full Per-Category Results

| Category | Regime | `K` | `T` | Stock `tok/s` | Spec `tok/s` | Wall Speedup | Status | HBM Cut | Mean Acc (Breakeven) | 0-Acc Rate | Shortlist Cov | Draft / Verify `ms` | Proj Native (`0.5ms`) | Parity |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ext_humaneval_code` | `failure_mode` | `15` | `0.0` | `35.57` | `66.76` | `1.877×` (`+87.7%`) | WIN | `4.293×` | `3.32` (`1.25`) | `35.8%` | `100.0%` | `19.0 / 44.4` | `2.69×` | `100.00%` |
| `ext_humaneval_code` | `failure_mode` | `15` | `0.7` | `35.96` | `72.48` | `2.015×` (`+101.5%`) | WIN | `3.536×` | `2.56` (`0.72`) | `37.1%` | `100.0%` | `9.9 / 38.1` | `2.54×` | `100.00%` |
| `ext_gsm8k_math` | `failure_mode` | `15` | `0.0` | `35.22` | `85.14` | `2.417×` (`+141.7%`) | WIN | `4.075×` | `3.10` (`0.65`) | `24.3%` | `100.0%` | `10.6 / 36.3` | `3.14×` | `100.00%` |
| `ext_gsm8k_math` | `failure_mode` | `15` | `0.7` | `36.05` | `75.99` | `2.108×` (`+110.8%`) | WIN | `3.663×` | `2.69` (`0.71`) | `25.2%` | `100.0%` | `9.6 / 37.8` | `2.65×` | `100.00%` |
| `ext_ultrachat_test` | `expected_win` | `15` | `0.0` | `34.30` | `52.41` | `1.528×` (`+52.8%`) | WIN | `2.400×` | `1.41` (`0.55`) | `42.8%` | `100.0%` | `9.6 / 35.6` | `1.93×` | `100.00%` |
| `ext_ultrachat_test` | `expected_win` | `15` | `0.7` | `35.88` | `48.79` | `1.360×` (`+36.0%`) | WIN | `2.120×` | `1.12` (`0.54`) | `46.6%` | `100.0%` | `7.2 / 35.7` | `1.62×` | `100.00%` |
| `ext_minipile_test` | `expected_win` | `15` | `0.0` | `36.29` | `63.05` | `1.737×` (`+73.7%`) | WIN | `2.507×` | `1.52` (`0.42`) | `41.6%` | `100.0%` | `6.5 / 32.6` | `2.08×` | `100.00%` |
| `ext_minipile_test` | `expected_win` | `15` | `0.7` | `35.94` | `48.69` | `1.355×` (`+35.5%`) | WIN | `2.114×` | `1.13` (`0.54`) | `46.3%` | `100.0%` | `7.1 / 35.8` | `1.62×` | `100.00%` |
| `ext_oasst2_multilingual` | `failure_mode` | `15` | `0.0` | `35.25` | `45.90` | `1.302×` (`+30.2%`) | WIN | `2.091×` | `1.10` (`0.59`) | `55.7%` | `100.0%` | `9.8 / 35.4` | `1.65×` | `100.00%` |
| `ext_oasst2_multilingual` | `failure_mode` | `15` | `0.7` | `36.12` | `40.07` | `1.109×` (`+10.9%`) | WIN | `1.812×` | `0.82` (`0.62`) | `61.0%` | `100.0%` | `8.4 / 36.5` | `1.35×` | `100.00%` |

## 3. Failure Modes & Where Speculative Drafting Reduces Performance (`< 1.0×`)

No wall-clock regressions (`< 0.98×`) were observed in this run.

> **Note on Projected Native Speedup:** `Proj Native (0.5ms)` is an analytical projection assuming native C++/CUDA L2-resident draft latency of `0.5 ms/sweep` using the measured `mean_accepted_per_sweep`, `stock_ms_per_tok`, and `verify_ms_per_sweep`. Always rely on measured wall-clock numbers for actual PyTorch throughput.
