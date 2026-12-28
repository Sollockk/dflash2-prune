# Monarch-EAGLE Speculative Drafter — Benchmark & Failure-Mode Report

- **Timestamp (UTC):** `2026-12-28T02:51:54.077450+00:00`
- **Device:** `NVIDIA H200 NVL`
- **Architecture / Quant:** `monarch_mlp_dflash2` / `q4_0`
- **Target Model:** `/workspace/models/meta-models__Muse-Glimmer-1.5-30B`
- **Quantization Fidelity:** `head_max_err=0.0`, `head_rmse=0.0`, `body_max_err=0.10791`, `ternary_sparsity=None`
- **Clock Stability Audit:** start `36.28 tok/s` → end `36.28 tok/s` (`-0.02%`) (stable)

## 1. Executive Summary (Expected Wins vs Failure Modes)

| Regime | Configs | Mean Wall Speedup | Min / Max Wall | Mean HBM Cut | Mean Shortlist Cov | Mean 0-Acc Rate | Wall Regressions (`<0.98×`) | Native Proj Regressions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Expected-Win Regimes** | `6` | `2.061×` | `0.734×` / `4.932×` | `4.336×` | `100.0%` | `37.0%` | `2` | `0` |
| **Failure-Mode Stress Tests** | `14` | `1.497×` | `0.835×` / `3.323×` | `2.802×` | `100.0%` | `43.0%` | `3` | `0` |
| **Overall** | `20` | `1.666×` | `0.734×` / `4.932×` | `3.262×` | `100.0%` | `41.2%` | `5` | `0` |

## 2. Full Per-Category Results

| Category | Regime | `K` | `T` | Stock `tok/s` | Spec `tok/s` | Wall Speedup | Status | HBM Cut | Mean Acc (Breakeven) | 0-Acc Rate | Shortlist Cov | Draft / Verify `ms` | Proj Native (`0.5ms`) | Parity |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `conversational_chat` | `expected_win` | `15` | `0.0` | `36.50` | `26.80` | `0.734×` (`-26.6%`) | **REGRESSION (<1.0x)** | `1.787×` | `0.79` (`1.43`) | `53.9%` | `100.0%` | `21.0 / 45.6` | `1.06×` | `100.00%` |
| `conversational_chat` | `expected_win` | `15` | `0.7` | `35.97` | `38.59` | `1.073×` (`+7.3%`) | WIN | `1.839×` | `0.85` (`0.70`) | `49.6%` | `100.0%` | `9.8 / 37.5` | `1.35×` | `100.00%` |
| `encyclopedic_prose` | `expected_win` | `15` | `0.0` | `35.36` | `34.52` | `0.976×` (`-2.4%`) | **REGRESSION (<1.0x)** | `1.703×` | `0.72` (`0.73`) | `56.8%` | `100.0%` | `11.9 / 37.1` | `1.28×` | `100.00%` |
| `encyclopedic_prose` | `expected_win` | `15` | `0.7` | `36.12` | `39.44` | `1.092×` (`+9.2%`) | WIN | `1.787×` | `0.79` (`0.62`) | `51.1%` | `100.0%` | `8.6 / 36.3` | `1.34×` | `100.00%` |
| `repetitive_boilerplate` | `expected_win` | `15` | `0.0` | `28.48` | `140.49` | `4.932×` (`+393.2%`) | WIN | `10.500×` | `9.54` (`0.99`) | `4.2%` | `100.0%` | `22.5 / 47.4` | `7.69×` | `100.00%` |
| `repetitive_boilerplate` | `expected_win` | `15` | `0.7` | `36.04` | `128.18` | `3.557×` (`+255.7%`) | WIN | `8.400×` | `7.50` (`1.22`) | `6.7%` | `100.0%` | `17.3 / 44.4` | `5.22×` | `100.00%` |
| `code_symbols` | `failure_mode` | `15` | `0.0` | `35.93` | `52.71` | `1.467×` (`+46.7%`) | WIN | `3.231×` | `2.27` (`1.17`) | `30.8%` | `100.0%` | `17.4 / 42.9` | `2.08×` | `100.00%` |
| `code_symbols` | `failure_mode` | `15` | `0.7` | `35.97` | `46.41` | `1.290×` (`+29.0%`) | WIN | `2.571×` | `1.61` (`0.97`) | `37.8%` | `100.0%` | `13.4 / 41.3` | `1.73×` | `100.00%` |
| `math_symbolic` | `failure_mode` | `15` | `0.0` | `34.83` | `78.54` | `2.255×` (`+125.5%`) | WIN | `3.600×` | `2.64` (`0.55`) | `25.7%` | `100.0%` | `9.6 / 34.8` | `2.94×` | `100.00%` |
| `math_symbolic` | `failure_mode` | `15` | `0.7` | `36.06` | `59.70` | `1.655×` (`+65.5%`) | WIN | `2.897×` | `1.93` (`0.71`) | `34.5%` | `100.0%` | `9.9 / 37.7` | `2.11×` | `100.00%` |
| `multilingual_oos` | `failure_mode` | `15` | `0.0` | `36.05` | `30.10` | `0.835×` (`-16.5%`) | **REGRESSION (<1.0x)** | `1.416×` | `0.42` (`0.69`) | `71.9%` | `100.0%` | `10.7 / 36.1` | `1.06×` | `100.00%` |
| `multilingual_oos` | `failure_mode` | `15` | `0.7` | `35.99` | `31.29` | `0.869×` (`-13.1%`) | **REGRESSION (<1.0x)** | `1.392×` | `0.40` (`0.59`) | `70.7%` | `100.0%` | `8.2 / 36.0` | `1.05×` | `100.00%` |
| `high_entropy_creative` | `failure_mode` | `15` | `0.0` | `34.32` | `39.82` | `1.160×` (`+16.0%`) | WIN | `2.000×` | `1.02` (`0.71`) | `55.6%` | `100.0%` | `12.2 / 37.6` | `1.53×` | `100.00%` |
| `high_entropy_creative` | `failure_mode` | `15` | `0.7` | `36.13` | `33.13` | `0.917×` (`-8.3%`) | **REGRESSION (<1.0x)** | `1.626×` | `0.63` (`0.76`) | `65.2%` | `100.0%` | `10.6 / 38.2` | `1.16×` | `100.00%` |
| `random_unpredictable` | `failure_mode` | `15` | `0.0` | `34.54` | `39.00` | `1.129×` (`+12.9%`) | WIN | `1.938×` | `0.96` (`0.70`) | `58.5%` | `100.0%` | `11.9 / 37.4` | `1.49×` | `100.00%` |
| `random_unpredictable` | `failure_mode` | `15` | `0.7` | `36.00` | `38.69` | `1.075×` (`+7.5%`) | WIN | `1.826×` | `0.83` (`0.68`) | `50.7%` | `100.0%` | `9.4 / 37.3` | `1.34×` | `100.00%` |
| `long_context` | `failure_mode` | `15` | `0.0` | `19.61` | `65.18` | `3.323×` (`+232.3%`) | WIN | `6.300×` | `5.40` (`0.68`) | `5.0%` | `100.0%` | `29.0 / 56.6` | `5.68×` | `100.00%` |
| `long_context` | `failure_mode` | `15` | `0.7` | `33.88` | `85.52` | `2.524×` (`+152.4%`) | WIN | `5.727×` | `4.82` (`0.91`) | `13.6%` | `100.0%` | `13.0 / 43.5` | `3.88×` | `100.00%` |
| `short_generation` | `failure_mode` | `15` | `0.0` | `29.19` | `30.65` | `1.050×` (`+5.0%`) | WIN | `2.400×` | `1.52` (`1.28`) | `36.0%` | `100.0%` | `27.0 / 51.2` | `1.66×` | `100.00%` |
| `short_generation` | `failure_mode` | `15` | `0.7` | `35.93` | `50.79` | `1.414×` (`+41.4%`) | WIN | `2.308×` | `1.39` (`0.56`) | `46.2%` | `100.0%` | `8.7 / 34.7` | `1.87×` | `100.00%` |

## 3. Failure Modes & Where Speculative Drafting Reduces Performance (`< 1.0×`)

**5 / 20** benchmark configurations showed a **net wall-clock slowdown (`< 0.98×`)**. Disable or auto-bypass speculative drafting when operating in these regimes:

- **`conversational_chat` (`K=15`, `T=0.0`):** `0.734×` wall (`-26.6%`), `HBM_cut=1.787×`, `mean_acc=0.79` (breakeven `1.43`), `shortlist_cov=100.0%`, `0-acc=53.9%` — **Eager Python draft overhead pushes wall <1.0x (native C++/CUDA @0.5ms projects 1.06x)**
- **`encyclopedic_prose` (`K=15`, `T=0.0`):** `0.976×` wall (`-2.4%`), `HBM_cut=1.703×`, `mean_acc=0.72` (breakeven `0.73`), `shortlist_cov=100.0%`, `0-acc=56.8%` — **Eager Python draft overhead pushes wall <1.0x (native C++/CUDA @0.5ms projects 1.28x)**
- **`multilingual_oos` (`K=15`, `T=0.0`):** `0.835×` wall (`-16.5%`), `HBM_cut=1.416×`, `mean_acc=0.42` (breakeven `0.69`), `shortlist_cov=100.0%`, `0-acc=71.9%` — **Eager Python draft overhead pushes wall <1.0x (native C++/CUDA @0.5ms projects 1.06x)**
- **`multilingual_oos` (`K=15`, `T=0.7`):** `0.869×` wall (`-13.1%`), `HBM_cut=1.392×`, `mean_acc=0.40` (breakeven `0.59`), `shortlist_cov=100.0%`, `0-acc=70.7%` — **High-temperature rejection sampling (T=0.7) lowered acceptance; Eager Python draft overhead pushes wall <1.0x (native C++/CUDA @0.5ms projects 1.05x)**
- **`high_entropy_creative` (`K=15`, `T=0.7`):** `0.917×` wall (`-8.3%`), `HBM_cut=1.626×`, `mean_acc=0.63` (breakeven `0.76`), `shortlist_cov=100.0%`, `0-acc=65.2%` — **High-temperature rejection sampling (T=0.7) lowered acceptance; Eager Python draft overhead pushes wall <1.0x (native C++/CUDA @0.5ms projects 1.16x)**

> **Note on Projected Native Speedup:** `Proj Native (0.5ms)` is an analytical projection assuming native C++/CUDA L2-resident draft latency of `0.5 ms/sweep` using the measured `mean_accepted_per_sweep`, `stock_ms_per_tok`, and `verify_ms_per_sweep`. Always rely on measured wall-clock numbers for actual PyTorch throughput.
