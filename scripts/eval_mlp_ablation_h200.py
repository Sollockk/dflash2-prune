#!/usr/bin/env python3
"""Controlled 4-way inference ablation for `dflash2-prune`:
  1. `v4_768_plus_monarch`       (Q4_0 linears + Q8_0 selector + F16 Monarch = 551.2 MiB)
  2. `v4_768_only_no_monarch`    (Q4_0 linears + Q8_0 selector, Monarch zeroed = 508.6 MiB)
  3. `v4_mlp_zero_floor`         (Q4_0 linears + Q8_0 selector, ALL MLP zeroed = 467.4 MiB)
  4. `v4_q3_lin_q8_sel_768_only` (Q3_0 linears + Q8_0 selector, Monarch zeroed = 418.4 MiB)

Directly falsifies whether the 4.0%-7.6% Monarch branch is vestigial at inference, measures
the exact HBM-cut gain contributed by the 96%-pruned SwiGLU (768 vs 0), and verifies the
~418 MiB drop-in Q3_lin + Q8_sel sweet spot across all 5 unseen external wide-text splits.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from dflash2_prune.bench_prompts import BenchmarkCategory, load_wide_external_categories
from dflash2_prune.benchmark import _run_dflash2_prompts
from dflash2_prune.benchmark_core import _TinyFallbackTargetLM, _run_stock_prompts
from dflash2_prune.glimmer_loader import load_glimmer_text_only_from_pretrained, make_tiny_glimmer_text_model
from dflash2_prune.model import (
    MonarchGeneralFFN,
    MonarchMLPDFlash2,
    MonarchMLPDFlash2Config,
    apply_dflash2_granular_quantization,
)


ABLATION_CONFIGS: list[dict[str, Any]] = [
    {"label": "v4_768_plus_monarch",       "linear_q": "q4_0", "selector_q": "q8_0", "monarch_q": "bf16", "zero_monarch": False, "zero_lr": False},
    {"label": "v4_768_only_no_monarch",    "linear_q": "q4_0", "selector_q": "q8_0", "monarch_q": "bf16", "zero_monarch": True,  "zero_lr": False},
    {"label": "v4_mlp_zero_floor",         "linear_q": "q4_0", "selector_q": "q8_0", "monarch_q": "bf16", "zero_monarch": True,  "zero_lr": True},
    {"label": "v4_q3_lin_q8_sel_768_only", "linear_q": "q3_0", "selector_q": "q8_0", "monarch_q": "bf16", "zero_monarch": True,  "zero_lr": False},
]


@torch.no_grad()
def _apply_ablation_zeros(model: MonarchMLPDFlash2, *, zero_monarch: bool, zero_lr: bool) -> float:
    """Zero out Monarch and/or pruned-SwiGLU branches in-place; returns subtracted deployed MiB."""
    sub_mib = 0.0
    for mod in model.modules():
        if isinstance(mod, MonarchGeneralFFN):
            if zero_monarch and mod.num_branches > 0:
                for pname in ("v1", "v2", "g1_w", "g2_w"):
                    p = getattr(mod, pname)
                    if p is not None:
                        p.zero_()
                        sub_mib += p.numel() * 2.0 / (1024 ** 2)
            if zero_lr and mod.lr_gate is not None and mod.lr_up is not None and mod.lr_down is not None:
                for lm in (mod.lr_gate, mod.lr_up, mod.lr_down):
                    lm.weight.zero_()
                    sub_mib += lm.weight.numel() * 0.5625 / (1024 ** 2)
    return round(sub_mib, 2)


def render_ablation_markdown(report: dict[str, Any]) -> str:
    rows = report["configs"]
    ref_hbm = rows[0]["mean_hbm_cut_x"]
    ref_acc = rows[0]["mean_acc_per_sweep"]
    lines: list[str] = [
        "# `dflash2-prune`: Controlled Monarch-Removal & MLP-Zero Ablation",
        "",
        f"- **Device:** `{report['device']}`",
        f"- **Checkpoint:** `{report['checkpoint']}`",
        f"- **Evaluation Suite:** `{report['eval_suite']}` (`{report['n_configs']}` configs across `{len(report['categories'])}` unseen external domains)",
        "",
        "## 1. Overall Ablation Summary",
        "",
        "| Config | Est. Packed Size (`MiB`) | Mean HBM Cut | vs `768+Monarch` | Mean Acc | Acc Delta | Mean Wall | Regressions | Greedy Parity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        rel = (r["mean_hbm_cut_x"] / max(1e-9, ref_hbm)) * 100.0
        ad = r["mean_acc_per_sweep"] - ref_acc
        pstr = f"`{r['min_parity'] * 100:.2f}%`" if r.get("min_parity") is not None else "`N/A`"
        lines.append(
            f"| `{r['label']}` | `{r['effective_deployed_mib']:.1f}` | **`{r['mean_hbm_cut_x']:.3f}×`** | "
            f"`{rel:.1f}%` | `{r['mean_acc_per_sweep']:.3f}` | `{ad:+.3f}` | `{r['mean_wall_speedup_x']:.3f}×` | "
            f"`{r['regressions_wall']}/{report['n_configs']}` | {pstr} |"
        )
    lines.extend(["", "## 2. Per-Domain HBM Sweep Cut (`T=0.0` / `T=0.7`)", ""])
    cats = report["categories"]
    lines.append("| Config | Size (`MiB`) | " + " | ".join(f"`{c}`" for c in cats) + " |")
    lines.append("|---|---:|" + "|".join(["---:"] * len(cats)) + "|")
    for r in rows:
        cells = [" / ".join(f"{x['hbm_sweep_cut_x']:.2f}×" for x in r["rows"] if x["category"] == c) for c in cats]
        lines.append(f"| `{r['label']}` | `{r['effective_deployed_mib']:.1f}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_ablation(
    *,
    target_model: Any,
    drafter_cfg: MonarchMLPDFlash2Config,
    base_sd: dict[str, torch.Tensor],
    categories_with_prompts: list[tuple[BenchmarkCategory, list[list[int]]]],
    temperatures: tuple[float, ...] = (0.0, 0.7),
    top_p: float = 0.9,
    default_gen_len: int = 128,
    warmup_prompts: int = 4,
    checkpoint_label: str = "",
    eval_suite_label: str = "",
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    n_layers = len(target_model.model.layers)
    tids = [min(t, n_layers - 1) for t in drafter_cfg.target_layer_ids]
    drafter_cfg.target_layer_ids = tuple(tids)

    tap_bufs: dict[int, list[torch.Tensor]] = {tid: [] for tid in tids}
    dummy_e: list[torch.Tensor] = []
    dummy_m: list[torch.Tensor] = []
    hooks = [
        target_model.model.layers[tid].register_forward_hook(
            lambda _m, _i, o, t=tid: tap_bufs[t].append((o[0] if isinstance(o, tuple) else o).detach())
        )
        for tid in set(tids)
    ]

    try:
        warmup_pool = [p for _, ps in categories_with_prompts for p in ps][: max(1, warmup_prompts)]
        if warmup_prompts > 0 and warmup_pool:
            _run_stock_prompts(
                warmup_pool, target_model, gen_len=min(64, default_gen_len),
                temperature=0.0, top_p=1.0, early_buf=dummy_e, mid_buf=dummy_m, device=device,
            )

        print(f"[ablation] Running Stock baseline ONCE across {len(categories_with_prompts)} domains x {len(temperatures)} temps...")
        stock_cache: dict[tuple[str, float], tuple[list[list[int]], list[float], int]] = {}
        t0 = time.perf_counter()
        for cat, prompt_ids in categories_with_prompts:
            if not prompt_ids:
                continue
            g_len = cat.gen_len_override or default_gen_len
            for temp in temperatures:
                outs, secs, _ = _run_stock_prompts(
                    prompt_ids, target_model, gen_len=g_len,
                    temperature=temp, top_p=top_p, early_buf=dummy_e, mid_buf=dummy_m, device=device,
                )
                stock_cache[(cat.name, temp)] = (outs, secs, g_len)
        print(f"[ablation] Stock baseline cached in {(time.perf_counter() - t0) / 60.0:.2f}m.")

        drafter = MonarchMLPDFlash2(drafter_cfg).to(device=device, dtype=dtype).eval()
        out_configs: list[dict[str, Any]] = []
        for idx, ac in enumerate(ABLATION_CONFIGS, start=1):
            tp0 = time.perf_counter()
            drafter.load_state_dict(base_sd, strict=False)
            drafter = drafter.to(device=device, dtype=dtype).eval()
            qinfo = apply_dflash2_granular_quantization(
                drafter, linear_quant=ac["linear_q"], selector_quant=ac["selector_q"], monarch_quant=ac["monarch_q"]
            )
            sub_mib = _apply_ablation_zeros(drafter, zero_monarch=ac["zero_monarch"], zero_lr=ac["zero_lr"])
            eff_mib = round(max(0.0, qinfo["deployed_mib"] - sub_mib), 2)

            rows: list[dict[str, Any]] = []
            for cat, prompt_ids in categories_with_prompts:
                if not prompt_ids:
                    continue
                for temp in temperatures:
                    stock_outs, stock_secs, g_len = stock_cache[(cat.name, temp)]
                    r = _run_dflash2_prompts(
                        prompt_ids, stock_outs, stock_secs, target_model, drafter,
                        short_ids=None, vocab_to_short=None, short_id_set=None,
                        block_size=drafter.block_size, gen_len=g_len, temperature=temp, top_p=top_p,
                        tap_bufs=tap_bufs, device=device,
                    )
                    r["category"] = cat.name
                    r["regime"] = cat.regime
                    rows.append(r)

            mean_hbm = round(statistics.mean(r["hbm_sweep_cut_x"] for r in rows), 3)
            mean_acc = round(statistics.mean(r["mean_accepted_per_sweep"] for r in rows), 3)
            mean_wall = round(statistics.mean(r["wall_speedup_x"] for r in rows), 3)
            reg = sum(1 for r in rows if r["wall_speedup_x"] < 0.98)
            greedy_pars = [r["exact_verifier_parity"] for r in rows if r.get("exact_verifier_parity") is not None]
            min_par = round(min(greedy_pars), 4) if greedy_pars else None
            par_str = f"{min_par*100:.2f}%" if min_par is not None else "N/A"
            print(
                f"  [{idx}/{len(ABLATION_CONFIGS)}] {ac['label']:26s} | {eff_mib:6.1f} MiB | "
                f"HBM={mean_hbm:.3f}x | acc={mean_acc:.3f} | wall={mean_wall:.3f}x | "
                f"reg={reg}/{len(rows)} | greedy_parity={par_str} ({(time.perf_counter()-tp0)/60:.2f}m)"
            )
            out_configs.append({
                **ac,
                "quant_info": qinfo,
                "effective_deployed_mib": eff_mib,
                "mean_hbm_cut_x": mean_hbm,
                "mean_acc_per_sweep": mean_acc,
                "mean_wall_speedup_x": mean_wall,
                "regressions_wall": reg,
                "min_parity": min_par,
                "rows": rows,
            })
    finally:
        for h in hooks:
            h.remove()

    return {
        "schema_version": "dflash2_prune_ablation_v1",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "checkpoint": checkpoint_label,
        "eval_suite": eval_suite_label,
        "categories": [c.name for c, ps in categories_with_prompts if ps],
        "n_configs": len(out_configs[0]["rows"]) if out_configs else 0,
        "configs": out_configs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Controlled 4-way Monarch-removal & MLP-zero ablation")
    ap.add_argument("--tiny-smoke", action="store_true")
    ap.add_argument("--model-dir", type=str, default="")
    ap.add_argument("--dflash2-checkpoint", type=str, default="")
    ap.add_argument("--max-prompts-per-cat", type=int, default=8)
    ap.add_argument("--prompt-len", type=int, default=192)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.0, 0.7])
    ap.add_argument("--warmup-prompts", type=int, default=4)
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--out-md", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if args.tiny_smoke:
        torch.manual_seed(55)
        vocab_size, d_slow = 512, 128
        try:
            tiny = make_tiny_glimmer_text_model(
                num_layers=4, hidden_size=d_slow, intermediate_size=256,
                num_attention_heads=8, num_key_value_heads=2, head_dim=16,
                vocab_size=vocab_size, sliding_window=32, seed=55,
            )
        except ImportError:
            tiny = _TinyFallbackTargetLM(num_layers=4, hidden_size=d_slow, vocab_size=vocab_size, seed=55)
        tiny = tiny.to(device=device, dtype=dtype).eval()
        cfg = MonarchMLPDFlash2Config(
            hidden_size=d_slow, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, vocab_size=vocab_size, block_size=8, mask_token_id=vocab_size - 1,
            target_layer_ids=(0, 2), conv_group_size=16, selector_rank=32, selector_top_k=8,
            monarch_branches=2, monarch_low_rank=32, max_rope=512,
        )
        sd = {k: v.detach().clone() for k, v in MonarchMLPDFlash2(cfg).state_dict().items()}
        cats = [(BenchmarkCategory("smoke", "expected_win", "smoke", "", ()), [[(i * 5 + j) % 256 for j in range(24)] for i in range(2)])]
        report = run_ablation(
            target_model=tiny, drafter_cfg=cfg, base_sd=sd, categories_with_prompts=cats,
            temperatures=(0.0, 0.7), default_gen_len=24, warmup_prompts=1,
            checkpoint_label="tiny_smoke", eval_suite_label="tiny_smoke", device=device, dtype=dtype,
        )
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        target_model, _ = load_glimmer_text_only_from_pretrained(args.model_dir, dtype=dtype, device=device)
        ckpt = torch.load(args.dflash2_checkpoint, map_location="cpu", weights_only=False)
        cfg_d = dict(ckpt["config"])
        if "target_layer_ids" in cfg_d:
            cfg_d["target_layer_ids"] = tuple(cfg_d["target_layer_ids"])
        cfg = MonarchMLPDFlash2Config(**cfg_d)
        cats = load_wide_external_categories(
            tok, n_prompts=args.max_prompts_per_cat, prompt_len=args.prompt_len, gen_len=args.gen_len
        )
        report = run_ablation(
            target_model=target_model, drafter_cfg=cfg, base_sd=ckpt["state_dict"],
            categories_with_prompts=cats, temperatures=tuple(args.temperatures),
            default_gen_len=args.gen_len, warmup_prompts=args.warmup_prompts,
            checkpoint_label=str(args.dflash2_checkpoint),
            eval_suite_label=f"wide_external_5domain_{args.max_prompts_per_cat}p_{args.gen_len}tok",
            device=device, dtype=dtype,
        )

    md = render_ablation_markdown(report)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
