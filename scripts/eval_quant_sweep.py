#!/usr/bin/env python3
"""Fast single-pass quantization sensitivity sweep for Option B (`MonarchMLPDFlash2`).

Tests how well the Monarch butterfly + top-r LoRA-SwiGLU FFNs retain speculative decoding
acceptance when dense non-MLP layers (attention, 5-tap fc, dynamic convs, lr_*),
CandidateSelector codebooks, and the Monarch tensors themselves are quantized across
`bf16`, `Q8_0`, `Q4_0`, `Q3_0`, and `Q2_0` (block-32 affine).

Runs the Stock 30B baseline ONCE and reloads the small Option B checkpoint from CPU RAM
for each quantization preset, so an 8-config sweep over 5 unseen external HF test splits
finishes in ~20 minutes on 1x H200!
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
from dflash2_prune.benchmark_core import _TinyFallbackTargetLM, _run_stock_prompts
from dflash2_prune.model import (
    MonarchMLPDFlash2,
    MonarchMLPDFlash2Config,
    apply_dflash2_granular_quantization,
)
from dflash2_prune.benchmark import _run_dflash2_prompts
from dflash2_prune.glimmer_loader import load_glimmer_text_only_from_pretrained, make_tiny_glimmer_text_model


DEFAULT_PRESETS: list[tuple[str, str, str, str]] = [
    # (label, linear_quant, selector_quant, monarch_quant)
    ("bf16_ref",            "bf16", "bf16", "bf16"),
    ("q8_all",              "q8_0", "q8_0", "q8_0"),
    ("q4_lin_q8_sel_f16_m", "q4_0", "q8_0", "bf16"),
    ("q4_lin_q4_sel_f16_m", "q4_0", "q4_0", "bf16"),
    ("q4_lin_q4_sel_q8_m",  "q4_0", "q4_0", "q8_0"),
    ("q4_all_incl_monarch", "q4_0", "q4_0", "q4_0"),
    ("q3_lin_q4_sel_f16_m", "q3_0", "q4_0", "bf16"),
    ("q2_lin_q4_sel_f16_m", "q2_0", "q4_0", "bf16"),
]


def render_quant_sweep_markdown(report: dict[str, Any]) -> str:
    presets = report["presets"]
    bf16_hbm = next((p["mean_hbm_cut_x"] for p in presets if p["label"] == "bf16_ref"), presets[0]["mean_hbm_cut_x"])
    bf16_acc = next((p["mean_acc_per_sweep"] for p in presets if p["label"] == "bf16_ref"), presets[0]["mean_acc_per_sweep"])

    lines: list[str] = [
        "# Option B (`MonarchMLPDFlash2`) Quantization Sensitivity Sweep",
        "",
        f"- **Device:** `{report['device']}`",
        f"- **Checkpoint:** `{report['checkpoint']}`",
        f"- **Evaluation Suite:** `{report['eval_suite']}` (`{report['n_configs']}` configs across `{len(report['categories'])}` domains)",
        "",
        "## 1. Overall Retention vs Unquantized `bf16`",
        "",
        "| Preset | Linears | Selector | Monarch | Size (`MiB`) | Mean HBM Cut | vs `bf16` | Mean Acc | Acc Delta | Mean Wall | Regressions | Parity | `lin/sel/mon` RMSE |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in presets:
        rel_hbm = (p["mean_hbm_cut_x"] / max(1e-9, bf16_hbm)) * 100.0
        acc_delta = p["mean_acc_per_sweep"] - bf16_acc
        q = p["quant_info"]
        rmses = f"`{q['linear_rmse']:.4f}` / `{q['selector_rmse']:.4f}` / `{q['monarch_rmse']:.4f}`"
        pstr = f"`{p['min_parity'] * 100:.2f}%`" if p.get("min_parity") is not None else "`N/A`"
        lines.append(
            f"| `{p['label']}` | `{q['linear_quant']}` | `{q['selector_quant']}` | `{q['monarch_quant']}` | "
            f"`{q['deployed_mib']:.1f}` | **`{p['mean_hbm_cut_x']:.3f}×`** | `{rel_hbm:.1f}%` | "
            f"`{p['mean_acc_per_sweep']:.3f}` | `{acc_delta:+.3f}` | `{p['mean_wall_speedup_x']:.3f}×` | "
            f"`{p['regressions_wall']}/{report['n_configs']}` | {pstr} | {rmses} |"
        )

    lines.extend(["", "## 2. Per-Domain HBM Sweep Cut (`T=0.0` / `T=0.7`)", ""])
    cats = report["categories"]
    header = "| Preset | Size (`MiB`) | " + " | ".join(f"`{c}`" for c in cats) + " |"
    sep = "|---|---:|" + "|".join(["---:"] * len(cats)) + "|"
    lines.extend([header, sep])
    for p in presets:
        cells = []
        for c in cats:
            vals = [f"{r['hbm_sweep_cut_x']:.2f}×" for r in p["rows"] if r["category"] == c]
            cells.append(" / ".join(vals))
        lines.append(f"| `{p['label']}` | `{p['quant_info']['deployed_mib']:.1f}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_quant_sweep(
    *,
    target_model: Any,
    drafter_cfg: MonarchMLPDFlash2Config,
    base_state_dict: dict[str, torch.Tensor],
    categories_with_prompts: list[tuple[BenchmarkCategory, list[list[int]]]],
    presets: list[tuple[str, str, str, str]],
    temperatures: tuple[float, ...] = (0.0, 0.7),
    top_p: float = 0.9,
    default_gen_len: int = 128,
    warmup_prompts: int = 4,
    checkpoint_label: str = "",
    eval_suite_label: str = "wide_external_5domain",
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
        # Warmup GPU clocks ONCE
        warmup_pool = [p for _, ps in categories_with_prompts for p in ps][: max(1, warmup_prompts)]
        if warmup_prompts > 0 and warmup_pool:
            _run_stock_prompts(
                warmup_pool, target_model, gen_len=min(64, default_gen_len),
                temperature=0.0, top_p=1.0, early_buf=dummy_e, mid_buf=dummy_m, device=device,
            )

        # Run Stock target baseline ONCE and cache outputs + timings!
        print(f"[quant-sweep] Running Stock baseline ONCE across {len(categories_with_prompts)} domains x {len(temperatures)} temps...")
        stock_cache: dict[tuple[str, float], tuple[list[list[int]], list[float], int]] = {}
        t_stock0 = time.perf_counter()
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
        print(f"[quant-sweep] Stock baseline cached in {(time.perf_counter() - t_stock0) / 60.0:.2f}m.")

        # Allocate ONE drafter instance and reload CPU weights before each quant preset
        drafter = MonarchMLPDFlash2(drafter_cfg).to(device=device, dtype=dtype).eval()
        preset_results: list[dict[str, Any]] = []

        for idx, (label, q_lin, q_sel, q_mon) in enumerate(presets, start=1):
            t_p0 = time.perf_counter()
            drafter.load_state_dict(base_state_dict, strict=False)
            drafter = drafter.to(device=device, dtype=dtype).eval()
            qinfo = apply_dflash2_granular_quantization(
                drafter, linear_quant=q_lin, selector_quant=q_sel, monarch_quant=q_mon
            )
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
            reg_wall = sum(1 for r in rows if r["wall_speedup_x"] < 0.98)
            greedy_pars = [r["exact_verifier_parity"] for r in rows if r.get("exact_verifier_parity") is not None]
            min_par = round(min(greedy_pars), 4) if greedy_pars else None
            par_str = f"{min_par*100:.2f}%" if min_par is not None else "N/A"
            el_m = (time.perf_counter() - t_p0) / 60.0
            print(
                f"  [{idx}/{len(presets)}] {label:20s} | {qinfo['deployed_mib']:6.1f} MiB | "
                f"HBM={mean_hbm:.3f}x | acc={mean_acc:.3f} | wall={mean_wall:.3f}x | "
                f"reg={reg_wall}/{len(rows)} | greedy_parity={par_str} ({el_m:.2f}m)"
            )
            preset_results.append({
                "label": label,
                "quant_info": qinfo,
                "mean_hbm_cut_x": mean_hbm,
                "mean_acc_per_sweep": mean_acc,
                "mean_wall_speedup_x": mean_wall,
                "regressions_wall": reg_wall,
                "min_parity": min_par,
                "rows": rows,
            })
    finally:
        for h in hooks:
            h.remove()

    return {
        "schema_version": "monarch_dflash2_quant_sweep_v1",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "checkpoint": checkpoint_label,
        "eval_suite": eval_suite_label,
        "categories": [c.name for c, ps in categories_with_prompts if ps],
        "n_configs": len(preset_results[0]["rows"]) if preset_results else 0,
        "presets": preset_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Option B Monarch-DFlash2 Granular Quantization Sensitivity Sweep")
    ap.add_argument("--tiny-smoke", action="store_true", help="Zero-download local smoke test of all 8 quant presets")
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
        torch.manual_seed(99)
        vocab_size, d_slow = 512, 128
        try:
            tiny = make_tiny_glimmer_text_model(
                num_layers=4, hidden_size=d_slow, intermediate_size=256,
                num_attention_heads=8, num_key_value_heads=2, head_dim=16,
                vocab_size=vocab_size, sliding_window=32, seed=99,
            )
        except ImportError:
            tiny = _TinyFallbackTargetLM(num_layers=4, hidden_size=d_slow, vocab_size=vocab_size, seed=99)
        tiny = tiny.to(device=device, dtype=dtype).eval()
        cfg = MonarchMLPDFlash2Config(
            hidden_size=d_slow, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, vocab_size=vocab_size, block_size=8, mask_token_id=vocab_size - 1,
            target_layer_ids=(0, 2), conv_group_size=16, selector_rank=32, selector_top_k=8,
            monarch_branches=2, monarch_low_rank=32, max_rope=512,
        )
        m0 = MonarchMLPDFlash2(cfg)
        sd = {k: v.detach().clone() for k, v in m0.state_dict().items()}
        cats = [
            (BenchmarkCategory("smoke_a", "expected_win", "smoke", "", ()), [[(i * 5 + j) % 256 for j in range(24)] for i in range(2)]),
            (BenchmarkCategory("smoke_b", "failure_mode", "smoke", "", ()), [[256 + ((i * 7 + j) % 240) for j in range(24)] for i in range(2)]),
        ]
        report = run_quant_sweep(
            target_model=tiny, drafter_cfg=cfg, base_state_dict=sd,
            categories_with_prompts=cats, presets=DEFAULT_PRESETS,
            temperatures=(0.0, 0.7), default_gen_len=24, warmup_prompts=1,
            checkpoint_label="tiny_smoke", eval_suite_label="tiny_smoke",
            device=device, dtype=dtype,
        )
    else:
        if not args.model_dir or not args.dflash2_checkpoint:
            raise SystemExit("--model-dir and --dflash2-checkpoint are required (or pass --tiny-smoke).")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        target_model, _ = load_glimmer_text_only_from_pretrained(args.model_dir, dtype=dtype, device=device)
        ckpt = torch.load(args.dflash2_checkpoint, map_location="cpu", weights_only=False)
        cfg_dict = dict(ckpt["config"])
        if "target_layer_ids" in cfg_dict:
            cfg_dict["target_layer_ids"] = tuple(cfg_dict["target_layer_ids"])
        drafter_cfg = MonarchMLPDFlash2Config(**cfg_dict)
        base_sd = ckpt["state_dict"]
        cats = load_wide_external_categories(
            tok, n_prompts=args.max_prompts_per_cat, prompt_len=args.prompt_len, gen_len=args.gen_len
        )
        report = run_quant_sweep(
            target_model=target_model, drafter_cfg=drafter_cfg, base_state_dict=base_sd,
            categories_with_prompts=cats, presets=DEFAULT_PRESETS,
            temperatures=tuple(args.temperatures), default_gen_len=args.gen_len,
            warmup_prompts=args.warmup_prompts,
            checkpoint_label=str(args.dflash2_checkpoint),
            eval_suite_label=f"wide_external_5domain_{args.max_prompts_per_cat}p_{args.gen_len}tok",
            device=device, dtype=dtype,
        )

    md = render_quant_sweep_markdown(report)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
