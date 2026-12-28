# Head-to-Head Drafter Comparison: `dflash2_dense_q4` vs `option_b_v4_q4`

Each cell shows **`Wall Speedup` / `HBM Cut` (`mean_acc`, `K`)** for that drafter's best `K` on `(category, T)`. Regressions (`< 0.98×` wall) are marked with `[REG]`.

| Category | `T` | `dflash2_dense_q4` | `option_b_v4_q4` | Best HBM Cut |
|---|---:|---:|---:|---|
| `ext_gsm8k_math` | `0.0` | `2.98×` / `4.98×` (`acc=4.02`, `K=15`) | `2.42×` / `4.08×` (`acc=3.10`, `K=15`) | **dflash2_dense_q4** |
| `ext_gsm8k_math` | `0.7` | `2.62×` / `4.56×` (`acc=3.59`, `K=15`) | `2.11×` / `3.66×` (`acc=2.69`, `K=15`) | **dflash2_dense_q4** |
| `ext_humaneval_code` | `0.0` | `2.12×` / `4.90×` (`acc=3.93`, `K=15`) | `1.88×` / `4.29×` (`acc=3.32`, `K=15`) | **dflash2_dense_q4** |
| `ext_humaneval_code` | `0.7` | `2.30×` / `4.05×` (`acc=3.08`, `K=15`) | `2.02×` / `3.54×` (`acc=2.56`, `K=15`) | **dflash2_dense_q4** |
| `ext_minipile_test` | `0.0` | `1.99×` / `2.82×` (`acc=1.84`, `K=15`) | `1.74×` / `2.51×` (`acc=1.52`, `K=15`) | **dflash2_dense_q4** |
| `ext_minipile_test` | `0.7` | `1.49×` / `2.29×` (`acc=1.30`, `K=15`) | `1.35×` / `2.11×` (`acc=1.13`, `K=15`) | **dflash2_dense_q4** |
| `ext_oasst2_multilingual` | `0.0` | `1.45×` / `2.34×` (`acc=1.35`, `K=15`) | `1.30×` / `2.09×` (`acc=1.10`, `K=15`) | **dflash2_dense_q4** |
| `ext_oasst2_multilingual` | `0.7` | `1.33×` / `2.13×` (`acc=1.14`, `K=15`) | `1.11×` / `1.81×` (`acc=0.82`, `K=15`) | **dflash2_dense_q4** |
| `ext_ultrachat_test` | `0.0` | `1.69×` / `2.69×` (`acc=1.71`, `K=15`) | `1.53×` / `2.40×` (`acc=1.41`, `K=15`) | **dflash2_dense_q4** |
| `ext_ultrachat_test` | `0.7` | `1.61×` / `2.47×` (`acc=1.48`, `K=15`) | `1.36×` / `2.12×` (`acc=1.12`, `K=15`) | **dflash2_dense_q4** |

## Summary Rollup

| Drafter | Mean HBM Cut (Matched) | Mean Wall Speedup | Wall Regressions (`<0.98×`) | Best-HBM Wins |
|---|---:|---:|---:|---:|
| `dflash2_dense_q4` | `3.323×` | `1.957×` | `0/10` | `10` |
| `option_b_v4_q4` | `2.861×` | `1.681×` | `0/10` | `0` |
