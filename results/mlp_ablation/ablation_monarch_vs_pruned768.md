# `dflash2-prune`: Controlled Monarch-Removal & MLP-Zero Ablation

- **Device:** `NVIDIA H200 NVL`
- **Checkpoint:** `/workspace/ckpts/glimmer30b_monarch_mlp_dflash2_b2_r768_best.pt`
- **Evaluation Suite:** `wide_external_5domain_8p_128tok` (`10` configs across `5` unseen external domains)

## 1. Overall Ablation Summary

| Config | Deployed Size (`MiB`) | Mean HBM Cut | vs `768+Monarch` | Mean Acc | Acc Delta | Mean Wall | Regressions | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v4_768_plus_monarch` | `551.2` | **`2.923×`** | `100.0%` | `1.940` | `+0.000` | `1.784×` | `0/10` | `100.00%` |
| `v4_768_only_no_monarch` | `508.6` | **`2.942×`** | `100.7%` | `1.957` | `+0.017` | `2.109×` | `0/10` | `100.00%` |
| `v4_mlp_zero_floor` | `467.4` | **`1.293×`** | `44.2%` | `0.295` | `-1.645` | `0.943×` | `8/10` | `100.00%` |
| `v4_q3_lin_q8_sel_768_only` | `419.0` | **`2.866×`** | `98.0%` | `1.882` | `-0.058` | `2.081×` | `0/10` | `100.00%` |

## 2. Per-Domain HBM Sweep Cut (`T=0.0` / `T=0.7`)

| Config | Size (`MiB`) | `ext_humaneval_code` | `ext_gsm8k_math` | `ext_ultrachat_test` | `ext_minipile_test` | `ext_oasst2_multilingual` |
|---|---:|---:|---:|---:|---:|---:|
| `v4_768_plus_monarch` | `551.2` | 4.70× / 3.26× | 3.82× / 3.72× | 2.24× / 2.23× | 2.53× / 2.09× | 2.47× / 2.18× |
| `v4_768_only_no_monarch` | `508.6` | 4.91× / 3.07× | 3.95× / 3.71× | 2.30× / 2.28× | 2.54× / 2.02× | 2.53× / 2.10× |
| `v4_mlp_zero_floor` | `467.4` | 1.61× / 1.39× | 1.48× / 1.39× | 1.19× / 1.15× | 1.30× / 1.22× | 1.12× / 1.08× |
| `v4_q3_lin_q8_sel_768_only` | `419.0` | 4.73× / 3.21× | 3.89× / 3.42× | 2.19× / 2.29× | 2.44× / 2.12× | 2.45× / 1.95× |
