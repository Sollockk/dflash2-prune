# Monarch-EAGLE Speculative Drafter — Benchmark & Failure-Mode Report

- **Timestamp (UTC):** `2026-12-28T02:47:29.707438+00:00`
- **Device:** `NVIDIA H200 NVL`
- **Architecture / Quant:** `dense_dflash2_baseline` / `q4_0`
- **Target Model:** `/workspace/models/meta-models__Muse-Glimmer-1.5-30B`
- **Quantization Fidelity:** `head_max_err=0.0`, `head_rmse=0.0`, `body_max_err=0.10645`, `ternary_sparsity=None`
- **Clock Stability Audit:** start `36.32 tok/s` → end `36.31 tok/s` (`-0.03%`) (stable)

## 1. Executive Summary (Expected Wins vs Failure Modes)

| Regime | Configs | Mean Wall Speedup | Min / Max Wall | Mean HBM Cut | Mean Shortlist Cov | Mean 0-Acc Rate | Wall Regressions (`<0.98×`) | Native Proj Regressions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Expected-Win Regimes** | `6` | `2.976×` | `0.851×` / `6.971×` | `5.658×` | `100.0%` | `28.7%` | `1` | `0` |
| **Failure-Mode Stress Tests** | `14` | `1.881×` | `1.013×` / `4.465×` | `3.727×` | `100.0%` | `32.0%` | `0` | `0` |
| **Overall** | `20` | `2.210×` | `0.851×` / `6.971×` | `4.306×` | `100.0%` | `31.0%` | `1` | `0` |

## 2. Full Per-Category Results

| Category | Regime | `K` | `T` | Stock `tok/s` | Spec `tok/s` | Wall Speedup | Status | HBM Cut | Mean Acc (Breakeven) | 0-Acc Rate | Shortlist Cov | Draft / Verify `ms` | Proj Native (`0.5ms`) | Parity |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `conversational_chat` | `expected_win` | `15` | `0.0` | `36.54` | `31.08` | `0.851×` (`-14.9%`) | **REGRESSION (<1.0x)** | `2.100×` | `1.12` (`1.46`) | `43.3%` | `100.0%` | `21.0 / 46.3` | `1.23×` | `100.00%` |
| `conversational_chat` | `expected_win` | `15` | `0.7` | `36.02` | `49.09` | `1.363×` (`+36.3%`) | WIN | `2.400×` | `1.43` (`0.74`) | `34.3%` | `100.0%` | `9.9 / 38.3` | `1.73×` | `100.00%` |
| `encyclopedic_prose` | `expected_win` | `15` | `0.0` | `35.38` | `40.11` | `1.134×` (`+13.4%`) | WIN | `2.000×` | `1.02` (`0.75`) | `48.4%` | `100.0%` | `11.8 / 37.6` | `1.49×` | `100.00%` |
| `encyclopedic_prose` | `expected_win` | `15` | `0.7` | `36.16` | `50.62` | `1.400×` (`+40.0%`) | WIN | `2.250×` | `1.26` (`0.58`) | `41.1%` | `100.0%` | `7.7 / 36.1` | `1.70×` | `100.00%` |
| `repetitive_boilerplate` | `expected_win` | `15` | `0.0` | `28.40` | `174.26` | `6.136×` (`+513.6%`) | WIN | `12.600×` | `11.70` (`0.88`) | `5.0%` | `100.0%` | `20.3 / 45.9` | `9.58×` | `100.00%` |
| `repetitive_boilerplate` | `expected_win` | `15` | `0.7` | `36.07` | `251.48` | `6.971×` (`+597.1%`) | WIN | `12.600×` | `11.70` (`0.57`) | `0.0%` | `100.0%` | `7.6 / 36.0` | `9.55×` | `100.00%` |
| `code_symbols` | `failure_mode` | `15` | `0.0` | `35.97` | `60.06` | `1.670×` (`+67.0%`) | WIN | `3.938×` | `2.97` (`1.31`) | `31.2%` | `100.0%` | `19.0 / 45.2` | `2.40×` | `100.00%` |
| `code_symbols` | `failure_mode` | `15` | `0.7` | `36.02` | `83.29` | `2.313×` (`+131.3%`) | WIN | `4.421×` | `3.49` (`0.84`) | `28.1%` | `100.0%` | `11.3 / 39.9` | `3.06×` | `100.00%` |
| `math_symbolic` | `failure_mode` | `15` | `0.0` | `34.83` | `97.68` | `2.804×` (`+180.4%`) | WIN | `4.941×` | `4.00` (`0.69`) | `17.6%` | `100.0%` | `11.4 / 37.1` | `3.78×` | `100.00%` |
| `math_symbolic` | `failure_mode` | `15` | `0.7` | `36.10` | `76.22` | `2.112×` (`+111.2%`) | WIN | `3.761×` | `2.81` (`0.73`) | `23.9%` | `100.0%` | `9.8 / 38.1` | `2.71×` | `100.00%` |
| `multilingual_oos` | `failure_mode` | `15` | `0.0` | `36.10` | `36.56` | `1.013×` (`+1.3%`) | NEUTRAL | `1.714×` | `0.72` (`0.68`) | `59.9%` | `100.0%` | `10.2 / 36.3` | `1.28×` | `100.00%` |
| `multilingual_oos` | `failure_mode` | `15` | `0.7` | `36.08` | `36.59` | `1.014×` (`+1.4%`) | NEUTRAL | `1.658×` | `0.66` (`0.62`) | `55.9%` | `100.0%` | `8.2 / 36.7` | `1.23×` | `100.00%` |
| `high_entropy_creative` | `failure_mode` | `15` | `0.0` | `33.01` | `45.21` | `1.370×` (`+37.0%`) | WIN | `2.270×` | `1.28` (`0.64`) | `54.0%` | `100.0%` | `11.8 / 37.9` | `1.78×` | `100.00%` |
| `high_entropy_creative` | `failure_mode` | `15` | `0.7` | `36.17` | `38.51` | `1.065×` (`+6.5%`) | WIN | `1.895×` | `0.92` (`0.77`) | `48.9%` | `100.0%` | `10.2 / 38.6` | `1.35×` | `100.00%` |
| `random_unpredictable` | `failure_mode` | `15` | `0.0` | `34.60` | `48.05` | `1.389×` (`+38.9%`) | WIN | `2.447×` | `1.48` (`0.74`) | `44.7%` | `100.0%` | `12.0 / 38.2` | `1.84×` | `100.00%` |
| `random_unpredictable` | `failure_mode` | `15` | `0.7` | `36.03` | `48.10` | `1.335×` (`+33.5%`) | WIN | `2.400×` | `1.41` (`0.77`) | `40.9%` | `100.0%` | `10.3 / 38.9` | `1.69×` | `100.00%` |
| `long_context` | `failure_mode` | `15` | `0.0` | `19.77` | `88.28` | `4.465×` (`+346.5%`) | WIN | `9.000×` | `8.14` (`0.69`) | `0.0%` | `100.0%` | `28.7 / 56.9` | `8.01×` | `100.00%` |
| `long_context` | `failure_mode` | `15` | `0.7` | `34.03` | `98.32` | `2.889×` (`+188.9%`) | WIN | `7.875×` | `6.94` (`1.24`) | `18.8%` | `100.0%` | `17.4 / 48.4` | `4.75×` | `100.00%` |
| `short_generation` | `failure_mode` | `15` | `0.0` | `29.23` | `37.19` | `1.272×` (`+27.2%`) | WIN | `2.857×` | `2.00` (`1.21`) | `9.5%` | `100.0%` | `25.4 / 50.3` | `2.01×` | `100.00%` |
| `short_generation` | `failure_mode` | `15` | `0.7` | `35.94` | `58.57` | `1.630×` (`+63.0%`) | WIN | `3.000×` | `2.15` (`0.73`) | `15.0%` | `100.0%` | `10.8 / 37.3` | `2.30×` | `100.00%` |

## 3. Failure Modes & Where Speculative Drafting Reduces Performance (`< 1.0×`)

**1 / 20** benchmark configurations showed a **net wall-clock slowdown (`< 0.98×`)**. Disable or auto-bypass speculative drafting when operating in these regimes:

- **`conversational_chat` (`K=15`, `T=0.0`):** `0.851×` wall (`-14.9%`), `HBM_cut=2.100×`, `mean_acc=1.12` (breakeven `1.46`), `shortlist_cov=100.0%`, `0-acc=43.3%` — **Eager Python draft overhead pushes wall <1.0x (native C++/CUDA @0.5ms projects 1.23x)**

> **Note on Projected Native Speedup:** `Proj Native (0.5ms)` is an analytical projection assuming native C++/CUDA L2-resident draft latency of `0.5 ms/sweep` using the measured `mean_accepted_per_sweep`, `stock_ms_per_tok`, and `verify_ms_per_sweep`. Always rely on measured wall-clock numbers for actual PyTorch throughput.
