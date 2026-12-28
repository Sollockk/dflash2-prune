"""Failure-mode benchmark integration for Option B (`MonarchMLPDFlash2`) & Option A (`L2MonarchDFlash2`).

Emits the exact same `monarch_eagle_bench_v1` JSON schema as `monarch_eagle.benchmark`, so
`scripts/benchmark_drafter.py --compare-json` compares autoregressive `monarch2048` / `BitMonarch-4096`
directly against parallel block-diffusion Option B & Option A across all 10 failure-mode regimes!
"""
from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone
from typing import Any

import torch
import torch.nn as nn

from dflash2_prune.bench_prompts import BenchmarkCategory
from dflash2_prune.benchmark_core import (
    _TinyFallbackTargetLM,
    _percentile,
    _run_stock_prompts,
    _sync,
    classify_speedup,
    diagnose_row,
    logits_to_probs,
    sample_from_probs,
)
from dflash2_prune.model import (
    DFlashKVCache,
    DenseDFlash2,
    L2MonarchDFlash2,
    L2MonarchDFlash2Config,
    MonarchMLPDFlash2,
    MonarchMLPDFlash2Config,
    apply_dflash2_quantization,
    dflash2_rejection_verify,
)
from dflash2_prune.glimmer_loader import glimmer_lm_head_logits, make_tiny_glimmer_text_model
from dflash2_prune.quant import crop_glimmer_cache


def _run_dflash2_prompts(
    prompts_ids: list[list[int]],
    stock_outputs: list[list[int]],
    stock_per_prompt_sec: list[float],
    target_model: Any,
    drafter: MonarchMLPDFlash2 | L2MonarchDFlash2,
    *,
    short_ids: torch.Tensor | None,
    vocab_to_short: torch.Tensor | None,
    short_id_set: set[int] | None,
    block_size: int,
    gen_len: int,
    temperature: float,
    top_p: float,
    tap_bufs: dict[int, list[torch.Tensor]],
    device: torch.device,
    native_draft_ms_proj: float = 0.8,
    seed: int = 1234,
) -> dict[str, Any]:
    emb_w = target_model.model.embed_tokens
    gen_rng = torch.Generator(device=device)
    gen_rng.manual_seed(seed + 31)
    is_option_a = isinstance(drafter, L2MonarchDFlash2)
    tids = drafter.target_layer_ids
    gamma_max = block_size - 1

    tot_accepted = 0
    tot_sweeps = 0
    zero_accept_sweeps = 0
    pos_accept_hits = [0] * gamma_max
    pos_attempts = [0] * gamma_max
    per_sweep_acc: list[int] = []
    per_prompt_speedups: list[float] = []

    verifier_parity_matches = 0
    verifier_parity_total = 0
    exact_matches_vs_1tok = 0
    tot_tokens_checked = 0
    target_emitted_in_shortlist = 0
    target_emitted_total = 0

    draft_sec_acc = 0.0
    verify_sec_acc = 0.0

    _sync(device)
    t_all0 = time.perf_counter()
    with torch.inference_mode():
        for b_i, p_raw in enumerate(prompts_ids):
            p_ids = torch.tensor([p_raw], device=device, dtype=torch.long)
            prompt_len = p_ids.shape[1]
            _sync(device)
            tp0 = time.perf_counter()

            for b in tap_bufs.values():
                b.clear()
            out = target_model.model(input_ids=p_ids, use_cache=True)
            kv_tgt = out.past_key_values
            lg0 = glimmer_lm_head_logits(
                target_model.lm_head, out.last_hidden_state[:, -1:, :], target_model.config, cast_fp32=True
            )
            if temperature <= 0.0:
                first_tok = int(lg0[0, 0].argmax().item())
            else:
                first_tok = sample_from_probs(logits_to_probs(lg0[0, 0], temperature, top_p), generator=gen_rng)

            gen = [first_tok]
            cur_tgt_len = prompt_len
            cur_taps = [tap_bufs[tid][0] for tid in tids]
            dft_kv = DFlashKVCache(len(drafter.layers))

            while len(gen) < gen_len:
                verify_size = min(block_size, gen_len - len(gen) + 1)
                gamma = verify_size - 1
                anchor_tok = gen[-1]

                _sync(device)
                td0 = time.perf_counter()
                blk_in = torch.full((1, verify_size), int(drafter.mask_token_id), device=device, dtype=torch.long)
                blk_in[0, 0] = anchor_tok
                noise_emb = emb_w(blk_in)

                if is_option_a:
                    assert short_ids is not None and vocab_to_short is not None
                    h_all = drafter(
                        noise_embedding_slow=noise_emb,
                        tap_tensors=cur_taps,
                        start_pos=cur_tgt_len,
                        past_key_values=dft_kv,
                    )
                    dft_kv.crop(cur_tgt_len)
                    h_draft = h_all[:, 1:, :]
                    anc_short = vocab_to_short[torch.tensor([anchor_tok], device=device)].clamp(min=0)
                    draft_toks_t, draft_indices, draft_probs = drafter.propose(
                        h_draft, anc_short, short_ids, temperature=temperature, generator=gen_rng
                    )
                else:
                    taps_cat = torch.cat(cur_taps, dim=-1)
                    h_all = drafter(
                        noise_embedding=noise_emb,
                        target_hidden=taps_cat,
                        start_pos=cur_tgt_len,
                        past_key_values=dft_kv,
                    )
                    dft_kv.crop(cur_tgt_len)
                    h_draft = h_all[:, 1:, :]
                    anc_t = torch.tensor([anchor_tok], device=device, dtype=torch.long)
                    draft_toks_t, draft_indices, draft_probs = drafter.propose(
                        h_draft, anc_t, target_model.lm_head, temperature=temperature, generator=gen_rng
                    )

                verify_in = torch.cat([torch.tensor([[anchor_tok]], device=device, dtype=torch.long), draft_toks_t], dim=1)
                _sync(device)
                draft_sec_acc += time.perf_counter() - td0

                _sync(device)
                tv0 = time.perf_counter()
                for b in tap_bufs.values():
                    b.clear()
                out_v = target_model.model(input_ids=verify_in, past_key_values=kv_tgt, use_cache=True)
                kv_tgt = out_v.past_key_values
                tgt_lg = glimmer_lm_head_logits(
                    target_model.lm_head, out_v.last_hidden_state, target_model.config, cast_fp32=True
                )
                if temperature > 0.0:
                    tgt_probs = torch.stack(
                        [logits_to_probs(tgt_lg[0, j], temperature=temperature, top_p=top_p) for j in range(verify_size)],
                        dim=0,
                    ).unsqueeze(0)
                    n_acc, bonus = dflash2_rejection_verify(
                        draft_toks_t, tgt_probs, draft_probs, draft_indices, temperature=temperature, generator=gen_rng
                    )
                    emitted = draft_toks_t[0, :n_acc].tolist() + [bonus]
                    parity_ok = len(emitted)
                else:
                    n_acc, bonus = dflash2_rejection_verify(
                        draft_toks_t, tgt_lg, None, None, temperature=0.0, generator=gen_rng
                    )
                    emitted = draft_toks_t[0, :n_acc].tolist() + [bonus]
                    post = tgt_lg[0].argmax(dim=-1).tolist()
                    parity_ok = sum(1 for a, b in zip(emitted, post[: n_acc + 1]) if a == b)
                _sync(device)
                verify_sec_acc += time.perf_counter() - tv0

                for j in range(gamma):
                    pos_attempts[j] += 1
                    if j < n_acc:
                        pos_accept_hits[j] += 1
                if n_acc == 0:
                    zero_accept_sweeps += 1
                per_sweep_acc.append(n_acc)

                produced = 1 + n_acc
                for tk in emitted:
                    if len(gen) < gen_len:
                        gen.append(tk)
                        target_emitted_total += 1
                        if short_id_set is None or tk in short_id_set:
                            target_emitted_in_shortlist += 1
                verifier_parity_matches += parity_ok
                verifier_parity_total += len(emitted)
                tot_accepted += n_acc
                tot_sweeps += 1

                cur_tgt_len += produced
                kv_tgt = crop_glimmer_cache(kv_tgt, cur_tgt_len)
                cur_taps = [tap_bufs[tid][0][:, :produced, :] for tid in tids]

            _sync(device)
            p_spec_sec = time.perf_counter() - tp0
            per_prompt_speedups.append(stock_per_prompt_sec[b_i] / max(1e-9, p_spec_sec))
            if temperature <= 0.0:
                for a, b in zip(gen[:gen_len], stock_outputs[b_i][:gen_len]):
                    tot_tokens_checked += 1
                    exact_matches_vs_1tok += int(a == b)

    _sync(device)
    total_spec_sec = time.perf_counter() - t_all0
    n_prompts = len(prompts_ids)
    total_stock_sec = sum(stock_per_prompt_sec)
    stock_tps = (n_prompts * gen_len) / max(1e-9, total_stock_sec)
    spec_tps = (n_prompts * gen_len) / max(1e-9, total_spec_sec)
    wall_speedup = spec_tps / max(1e-9, stock_tps)

    mean_acc = tot_accepted / max(1, tot_sweeps)
    hbm_cut = (n_prompts * max(1, gen_len - 1)) / max(1, tot_sweeps)
    draft_ms = draft_sec_acc * 1000.0 / max(1, tot_sweeps)
    verify_ms = verify_sec_acc * 1000.0 / max(1, tot_sweeps)
    stock_ms_per_tok = total_stock_sec * 1000.0 / max(1, n_prompts * gen_len)
    verify_overhead_pct = ((verify_ms - stock_ms_per_tok) / max(1e-6, stock_ms_per_tok)) * 100.0
    empirical_breakeven_acc = ((draft_ms + verify_ms) / max(1e-6, stock_ms_per_tok)) - 1.0
    projected_native_speedup = ((1.0 + mean_acc) * stock_ms_per_tok) / max(1e-6, native_draft_ms_proj + verify_ms)

    shortlist_cov = target_emitted_in_shortlist / max(1, target_emitted_total)
    zero_acc_rate = zero_accept_sweeps / max(1, tot_sweeps)

    return {
        "n_prompts": n_prompts,
        "gen_len": gen_len,
        "K": gamma_max,
        "temperature": temperature,
        "top_p": top_p,
        "stock_tok_s": round(stock_tps, 2),
        "spec_tok_s": round(spec_tps, 2),
        "wall_speedup_x": round(wall_speedup, 3),
        "wall_delta_pct": round((wall_speedup - 1.0) * 100.0, 1),
        "status": classify_speedup(wall_speedup),
        "p10_prompt_speedup_x": round(_percentile(per_prompt_speedups, 0.10), 3),
        "median_prompt_speedup_x": round(statistics.median(per_prompt_speedups) if per_prompt_speedups else 0.0, 3),
        "p90_prompt_speedup_x": round(_percentile(per_prompt_speedups, 0.90), 3),
        "mean_accepted_per_sweep": round(mean_acc, 3),
        "median_accepted_per_sweep": round(statistics.median(per_sweep_acc) if per_sweep_acc else 0.0, 3),
        "hbm_sweep_cut_x": round(hbm_cut, 3),
        "total_slow_sweeps": tot_sweeps,
        "zero_accept_sweep_rate": round(zero_acc_rate, 4),
        "pos_accept_rates": {f"pos_{j + 1}": round(pos_accept_hits[j] / max(1, pos_attempts[j]), 4) for j in range(gamma_max)},
        "target_shortlist_coverage": round(shortlist_cov, 4),
        "stock_ms_per_tok": round(stock_ms_per_tok, 2),
        "draft_ms_per_sweep": round(draft_ms, 2),
        "verify_ms_per_sweep": round(verify_ms, 2),
        "verify_overhead_pct": round(verify_overhead_pct, 1),
        "warmup_ms_per_prompt": 0.0,
        "empirical_breakeven_acc": round(empirical_breakeven_acc, 3),
        "projected_native_speedup_x": round(projected_native_speedup, 3),
        "projected_native_status": classify_speedup(projected_native_speedup),
        "exact_verifier_parity": round(verifier_parity_matches / max(1, verifier_parity_total), 4),
        "seq_match_vs_1tok_gemv": (
            round(exact_matches_vs_1tok / max(1, tot_tokens_checked), 4) if temperature <= 0.0 else None
        ),
        "diagnosis": diagnose_row(
            wall_speedup_x=wall_speedup,
            projected_native_speedup_x=projected_native_speedup,
            target_shortlist_coverage=shortlist_cov,
            mean_acc=mean_acc,
            empirical_breakeven_acc=empirical_breakeven_acc,
            gen_len=gen_len,
            warmup_share=0.0,
            temperature=temperature,
        ),
    }


def run_dflash2_benchmark_suite(
    target_model: Any,
    drafter: MonarchMLPDFlash2 | L2MonarchDFlash2,
    *,
    categories_with_prompts: list[tuple[BenchmarkCategory, list[list[int]]]],
    short_ids_list: list[int] | None = None,
    temperatures: tuple[float, ...] = (0.0, 0.7),
    top_p: float = 0.9,
    default_gen_len: int = 64,
    warmup_prompts: int = 2,
    meta: dict[str, Any] | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Run paired Stock-vs-DFlash2 benchmark across all categories and temperatures."""
    dev = torch.device(device) if device is not None else next(target_model.parameters()).device
    n_layers = len(target_model.model.layers)
    tids = [min(t, n_layers - 1) for t in drafter.target_layer_ids]
    drafter.target_layer_ids = tids

    short_ids_t: torch.Tensor | None = None
    vocab_to_short: torch.Tensor | None = None
    short_id_set: set[int] | None = None
    if short_ids_list is not None:
        short_ids_t = torch.tensor(short_ids_list, device=dev, dtype=torch.long)
        short_id_set = set(short_ids_list)
        v_full = int(target_model.lm_head.out_features)
        vocab_to_short = torch.full((v_full,), -1, device=dev, dtype=torch.long)
        vocab_to_short[short_ids_t] = torch.arange(len(short_ids_list), device=dev, dtype=torch.long)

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
                warmup_pool, target_model, gen_len=default_gen_len,
                temperature=0.0, top_p=1.0, early_buf=dummy_e, mid_buf=dummy_m, device=dev,
            )

        ref_prompts = warmup_pool[: min(2, len(warmup_pool))]
        ref_gen = min(24, default_gen_len)
        _, _, ref_start_sec = _run_stock_prompts(
            ref_prompts, target_model, gen_len=ref_gen,
            temperature=0.0, top_p=1.0, early_buf=dummy_e, mid_buf=dummy_m, device=dev,
        )
        ref_start_tps = (len(ref_prompts) * ref_gen) / max(1e-9, ref_start_sec)

        rows: list[dict[str, Any]] = []
        for cat, prompt_ids in categories_with_prompts:
            if not prompt_ids:
                continue
            g_len = cat.gen_len_override or default_gen_len
            for temp in temperatures:
                stock_outs, stock_secs, _ = _run_stock_prompts(
                    prompt_ids, target_model, gen_len=g_len,
                    temperature=temp, top_p=top_p, early_buf=dummy_e, mid_buf=dummy_m, device=dev,
                )
                r = _run_dflash2_prompts(
                    prompt_ids, stock_outs, stock_secs, target_model, drafter,
                    short_ids=short_ids_t, vocab_to_short=vocab_to_short, short_id_set=short_id_set,
                    block_size=drafter.block_size, gen_len=g_len, temperature=temp, top_p=top_p,
                    tap_bufs=tap_bufs, device=dev,
                )
                r["category"] = cat.name
                r["regime"] = cat.regime
                r["description"] = cat.description
                r["failure_hypothesis"] = cat.failure_hypothesis
                rows.append(r)

        _, _, ref_end_sec = _run_stock_prompts(
            ref_prompts, target_model, gen_len=ref_gen,
            temperature=0.0, top_p=1.0, early_buf=dummy_e, mid_buf=dummy_m, device=dev,
        )
        ref_end_tps = (len(ref_prompts) * ref_gen) / max(1e-9, ref_end_sec)
        clock_drift_pct = ((ref_end_tps - ref_start_tps) / max(1e-9, ref_start_tps)) * 100.0
    finally:
        for h in hooks:
            h.remove()

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        return {
            "count": len(sub),
            "mean_wall_speedup_x": round(statistics.mean(r["wall_speedup_x"] for r in sub), 3),
            "min_wall_speedup_x": round(min(r["wall_speedup_x"] for r in sub), 3),
            "max_wall_speedup_x": round(max(r["wall_speedup_x"] for r in sub), 3),
            "mean_hbm_cut_x": round(statistics.mean(r["hbm_sweep_cut_x"] for r in sub), 3),
            "mean_shortlist_coverage": round(statistics.mean(r["target_shortlist_coverage"] for r in sub), 4),
            "mean_zero_accept_rate": round(statistics.mean(r["zero_accept_sweep_rate"] for r in sub), 4),
            "regressions_wall": sum(1 for r in sub if r["wall_speedup_x"] < 0.98),
            "regressions_projected_native": sum(1 for r in sub if r["projected_native_speedup_x"] < 0.98),
        }

    return {
        "schema_version": "monarch_eagle_bench_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "meta": meta or {},
        "clock_stability": {
            "ref_start_stock_tok_s": round(ref_start_tps, 2),
            "ref_end_stock_tok_s": round(ref_end_tps, 2),
            "clock_drift_pct": round(clock_drift_pct, 2),
            "clock_drift_warning": abs(clock_drift_pct) > 5.0,
        },
        "summary": {
            "total_configs": len(rows),
            "wins": sum(1 for r in rows if r["wall_speedup_x"] >= 1.05),
            "regressions_wall": sum(1 for r in rows if r["wall_speedup_x"] < 0.98),
            "regressions_projected_native": sum(1 for r in rows if r["projected_native_speedup_x"] < 0.98),
            "expected_win_regime": _agg([r for r in rows if r["regime"] == "expected_win"]),
            "failure_mode_regime": _agg([r for r in rows if r["regime"] == "failure_mode"]),
            "overall": _agg(rows),
        },
        "rows": rows,
    }


def run_tiny_dflash2_smoke(option: str = "b", quant_mode: str = "bf16") -> dict[str, Any]:
    """Zero-download end-to-end smoke benchmark for Option B, Option A, or Dense DFlash 2 baseline."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    torch.manual_seed(77)

    vocab_size = 512
    d_slow = 128
    try:
        tiny: nn.Module = make_tiny_glimmer_text_model(
            num_layers=4, hidden_size=d_slow, intermediate_size=256, num_attention_heads=8,
            num_key_value_heads=2, head_dim=16, vocab_size=vocab_size, sliding_window=32, seed=77,
        )
    except ImportError:
        tiny = _TinyFallbackTargetLM(num_layers=4, hidden_size=d_slow, vocab_size=vocab_size, seed=77)
    tiny = tiny.to(device=dev, dtype=dtype).eval()

    p_in = [[(i * 7 + j) % 256 for j in range(24)] for i in range(2)]
    p_oos = [[256 + ((i * 11 + j) % 250) for j in range(24)] for i in range(2)]
    cats = [
        (BenchmarkCategory("synthetic_in_dist", "expected_win", "Tiny DFlash2 smoke", "Smoke test", ()), p_in),
        (BenchmarkCategory("synthetic_oos", "failure_mode", "Tiny DFlash2 OOS smoke", "Tests OOS coverage", ()), p_oos),
    ]

    if option == "dense":
        drafter: MonarchMLPDFlash2 | L2MonarchDFlash2 = DenseDFlash2(
            MonarchMLPDFlash2Config(
                hidden_size=d_slow, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                head_dim=32, vocab_size=vocab_size, block_size=8, mask_token_id=vocab_size - 1,
                target_layer_ids=(0, 2), conv_group_size=16, selector_rank=32, selector_top_k=8, max_rope=512,
            ),
            intermediate_size=256,
        ).to(device=dev, dtype=dtype).eval()
        sids = None
        arch = "dense_dflash2_baseline"
    elif option == "b":
        drafter = MonarchMLPDFlash2(
            MonarchMLPDFlash2Config(
                hidden_size=d_slow, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                head_dim=32, vocab_size=vocab_size, block_size=8, mask_token_id=vocab_size - 1,
                target_layer_ids=(0, 2), conv_group_size=16, selector_rank=32, selector_top_k=8, max_rope=512,
            )
        ).to(device=dev, dtype=dtype).eval()
        sids = None
        arch = "monarch_mlp_dflash2_option_b"
    else:
        v_short = 256
        drafter = L2MonarchDFlash2(
            L2MonarchDFlash2Config(
                d_slow=d_slow, d_f=d_slow, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                head_dim=32, tap_rank=32, v_short=v_short, block_size=8, mask_token_id=vocab_size - 1,
                target_layer_ids=(0, 2), conv_group_size=16, selector_rank=32, selector_top_k=8,
                ternary=True, max_rope=512,
            )
        ).to(device=dev, dtype=dtype).eval()
        with torch.no_grad():
            drafter.head_short_w.copy_(torch.randn_like(drafter.head_short_w) * 0.05)
        sids = list(range(v_short))
        arch = "l2_bitmonarch_dflash2_option_a"

    qinfo = apply_dflash2_quantization(drafter, quant_mode=quant_mode)
    return run_dflash2_benchmark_suite(
        tiny,
        drafter,
        categories_with_prompts=cats,
        short_ids_list=sids,
        temperatures=(0.0, 0.7),
        default_gen_len=24,
        warmup_prompts=1,
        meta={"arch": arch, **qinfo},
        device=dev,
    )
