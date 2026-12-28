#!/usr/bin/env python3
"""CLI runner for 10-regime failure-mode and 5-domain wide-text external DFlash 2 benchmarks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from dflash2_prune.bench_prompts import get_builtin_categories, load_hf_categories, load_wide_external_categories
from dflash2_prune.benchmark import run_dflash2_benchmark_suite, run_tiny_dflash2_smoke
from dflash2_prune.benchmark_core import _tokenize_category, compare_many_reports_markdown, render_markdown_report
from dflash2_prune.glimmer_loader import load_glimmer_text_only_from_pretrained
from dflash2_prune.model import load_dflash2_baseline, load_dflash2_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="DFlash 2 Failure-Mode & Wide-Text External Benchmark Suite")
    ap.add_argument("--tiny-smoke", type=str, default="", choices=["", "b", "dense"])
    ap.add_argument("--model-dir", type=str, default="")
    ap.add_argument("--dflash2-checkpoint", type=str, default="", help="Pruned .pt checkpoint")
    ap.add_argument("--dflash2-baseline", type=str, default="", help="Standard safetensors dir (dense teacher or exported pruned model)")
    ap.add_argument("--quant-mode", type=str, default="q4_0", choices=["bf16", "f16", "q8_0", "q4_0"])
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.0, 0.7])
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--categories", type=str, nargs="*", default=None)
    ap.add_argument("--wide-hf-eval", action="store_true", help="Run 5 unseen external HF test splits (HumanEval, GSM8K, UltraChat, MiniPile, OASST2)")
    ap.add_argument("--use-hf-datasets", action="store_true")
    ap.add_argument("--max-prompts-per-cat", type=int, default=12)
    ap.add_argument("--prompt-len", type=int, default=192)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--warmup-prompts", type=int, default=4)
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--out-md", type=str, default="")
    ap.add_argument("--compare-json", type=str, nargs="+", default=None)
    ap.add_argument("--compare-labels", type=str, nargs="+", default=None)
    args = ap.parse_args()

    if args.compare_json:
        reps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare_json]
        md = compare_many_reports_markdown(reps, labels=args.compare_labels)
        if args.out_md:
            Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_md).write_text(md, encoding="utf-8")
        print(md)
        return

    if args.tiny_smoke:
        report = run_tiny_dflash2_smoke(option=args.tiny_smoke, quant_mode=args.quant_mode)
    else:
        if not args.model_dir or bool(args.dflash2_checkpoint) == bool(args.dflash2_baseline):
            raise SystemExit("Provide --model-dir and exactly one of --dflash2-checkpoint or --dflash2-baseline (or --tiny-smoke).")
        from transformers import AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        target_model, _ = load_glimmer_text_only_from_pretrained(args.model_dir, dtype=dtype, device=device)

        if args.wide_hf_eval:
            cats_with_prompts = load_wide_external_categories(
                tok, n_prompts=max(4, args.max_prompts_per_cat), prompt_len=args.prompt_len, gen_len=args.gen_len
            )
        else:
            cats = get_builtin_categories(args.categories)
            cats_with_prompts = [
                (c, _tokenize_category(c, tok, default_prompt_len=args.prompt_len, max_prompts=args.max_prompts_per_cat))
                for c in cats
            ]
            if args.use_hf_datasets:
                cats_with_prompts.extend(load_hf_categories(tok, n_prompts=max(4, args.max_prompts_per_cat), prompt_len=args.prompt_len))

        if args.dflash2_checkpoint:
            df_model, short_ids_list, cfg, qinfo = load_dflash2_checkpoint(
                args.dflash2_checkpoint, device=device, dtype=dtype, quant_mode=args.quant_mode
            )
            meta = {"arch": cfg.get("arch", "pruned_dflash2"), "checkpoint": str(args.dflash2_checkpoint), "target_model": args.model_dir, **qinfo}
        else:
            df_model, base_meta, qinfo = load_dflash2_baseline(
                args.dflash2_baseline, device=device, dtype=dtype, quant_mode=args.quant_mode
            )
            short_ids_list = None
            meta = {**base_meta, "target_model": args.model_dir, **qinfo}

        report = run_dflash2_benchmark_suite(
            target_model, df_model,
            categories_with_prompts=cats_with_prompts,
            short_ids_list=short_ids_list,
            temperatures=tuple(args.temperatures),
            top_p=args.top_p,
            default_gen_len=args.gen_len,
            warmup_prompts=args.warmup_prompts,
            meta=meta,
            device=device,
        )

    md = render_markdown_report(report)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
