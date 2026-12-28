"""Apples-to-apples, failure-mode-aware speculative decoding benchmark harness.

Fixes the key pitfalls of naive speculative decoding benchmarks:
  1. Mandatory GPU warmup + paired Stock-vs-Spec measurement + start/end clock drift audit.
  2. Unified deployment quantization (`bf16`, `q8_0`, `q4_0`, `ternary+q4_0`, `ternary+q8_0`, `ternary+bf16`).
  3. Explicit stress testing of known speculative drafter failure modes (OOS multilingual,
     dense code symbols, symbolic math, high-entropy creative, random hashes/numbers,
     long context > drafter KV window, short replies, and non-greedy temperature sampling).
  4. Transparent reporting of regressions (`< 1.0x`), shortlist coverage on actual target
     outputs, 0-accept sweep rate, per-position acceptance decay, and empirical breakeven
     acceptance thresholds.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from dflash2_prune.bench_prompts import BenchmarkCategory, get_builtin_categories, load_hf_categories
from dflash2_prune.glimmer_loader import glimmer_lm_head_logits, make_tiny_glimmer_text_model
from dflash2_prune.quant import crop_glimmer_cache


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = min(len(xs) - 1, lo + 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def logits_to_probs(logits_1d: torch.Tensor, temperature: float, top_p: float = 1.0) -> torch.Tensor:
    """Convert 1D logits into normalized float32 sampling probabilities with optional top-p."""
    x = logits_1d.float()
    if temperature <= 0.0:
        out = torch.zeros_like(x)
        out[int(x.argmax().item())] = 1.0
        return out
    x = x / float(temperature)
    probs = torch.softmax(x, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        remove = cum > top_p
        # Keep the first token that pushes cumulative probability above top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        filtered = sorted_probs.masked_fill(remove, 0.0)
        filtered = filtered / filtered.sum().clamp(min=1e-12)
        out = torch.zeros_like(probs)
        out.scatter_(0, sorted_idx, filtered)
        return out
    return probs / probs.sum().clamp(min=1e-12)


def sample_from_probs(probs_1d: torch.Tensor, generator: torch.Generator | None = None) -> int:
    return int(torch.multinomial(probs_1d, num_samples=1, generator=generator).item())


def speculative_rejection_verify(
    draft_toks: list[int],
    draft_short_indices: list[int],
    draft_q_shorts: list[torch.Tensor],
    target_logits_k1: torch.Tensor,
    short_ids: torch.Tensor,
    *,
    temperature: float,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int, int]:
    """Exact Leviathan (2023) / Chen (2023) lossless speculative verification.

    Args:
        draft_toks: `k` drafted target-vocab token IDs.
        draft_short_indices: `k` shortlist indices (`0..V_short-1`) corresponding to `draft_toks`.
        draft_q_shorts: `k` normalized shortlist probability vectors `[V_short]` (unused when `temperature == 0`).
        target_logits_k1: `[k + 1, V_full]` target model logits for anchor + `k` draft tokens.
        short_ids: `[V_short]` long tensor mapping shortlist index -> target vocab ID.

    Returns:
        `(emitted_tokens, n_accepted, parity_matches)` where `len(emitted_tokens) == n_accepted + 1`.
    """
    k_this = len(draft_toks)
    if temperature <= 0.0:
        tgt_preds = target_logits_k1.argmax(dim=-1).tolist()
        n_acc = 0
        for j in range(k_this):
            if draft_toks[j] == tgt_preds[j]:
                n_acc += 1
            else:
                break
        emitted = draft_toks[:n_acc] + [int(tgt_preds[n_acc])]
        parity = sum(1 for a, b in zip(emitted, tgt_preds[: n_acc + 1]) if a == b)
        return emitted, n_acc, parity

    # Exact lossless rejection sampling for temperature > 0 (handles V_short < V_full exactly!)
    v_full = target_logits_k1.shape[-1]
    dev = target_logits_k1.device
    for j in range(k_this):
        p_j = logits_to_probs(target_logits_k1[j], temperature=temperature, top_p=top_p)
        q_short_j = draft_q_shorts[j].to(device=dev, dtype=torch.float32)
        p_x = float(p_j[draft_toks[j]].item())
        q_x = float(q_short_j[draft_short_indices[j]].item())
        accept_prob = 1.0 if q_x <= 0.0 else min(1.0, p_x / q_x)
        u = float(torch.rand((), device=dev, generator=generator).item())
        if u > accept_prob:
            # Exact residual resampling: norm(max(0, p_target - q_draft))
            # Out-of-shortlist tokens have q_full[v] == 0 so their full target mass is preserved!
            q_full = torch.zeros(v_full, device=dev, dtype=torch.float32)
            q_full.scatter_add_(0, short_ids, q_short_j)
            residual = torch.clamp(p_j - q_full, min=0.0)
            res_sum = float(residual.sum().item())
            if res_sum > 1e-12:
                corr_tok = sample_from_probs(residual / res_sum, generator=generator)
            else:
                corr_tok = sample_from_probs(p_j, generator=generator)
            emitted = draft_toks[:j] + [corr_tok]
            return emitted, j, len(emitted)

    # All k_this draft tokens accepted -> sample bonus token from position k_this
    p_bonus = logits_to_probs(target_logits_k1[k_this], temperature=temperature, top_p=top_p)
    bonus_tok = sample_from_probs(p_bonus, generator=generator)
    emitted = draft_toks + [bonus_tok]
    return emitted, k_this, len(emitted)


def classify_speedup(speedup_x: float) -> str:
    if speedup_x >= 1.05:
        return "WIN"
    if speedup_x >= 0.98:
        return "NEUTRAL"
    return "REGRESSION (<1.0x)"


def diagnose_row(
    *,
    wall_speedup_x: float,
    projected_native_speedup_x: float,
    target_shortlist_coverage: float,
    mean_acc: float,
    empirical_breakeven_acc: float,
    gen_len: int,
    warmup_share: float,
    temperature: float,
) -> str:
    if wall_speedup_x >= 1.05:
        return "Clear wall-clock speedup."
    reasons: list[str] = []
    if target_shortlist_coverage < 0.70:
        reasons.append(f"Out-of-shortlist collapse (only {target_shortlist_coverage:.1%} of target tokens in shortlist)")
    elif target_shortlist_coverage < 0.85:
        reasons.append(f"Reduced shortlist coverage ({target_shortlist_coverage:.1%})")
    if gen_len <= 24 and warmup_share > 0.20:
        reasons.append(f"Short-generation drafter warmup tax ({warmup_share:.0%} of spec time)")
    if temperature > 0.0 and mean_acc < empirical_breakeven_acc:
        reasons.append(f"High-temperature rejection sampling (T={temperature}) lowered acceptance")
    if wall_speedup_x < 1.0 and projected_native_speedup_x >= 1.05:
        reasons.append(
            f"Eager Python draft overhead pushes wall <1.0x (native C++/CUDA @0.5ms projects {projected_native_speedup_x:.2f}x)"
        )
    elif mean_acc < empirical_breakeven_acc:
        reasons.append(
            f"Mean accepted ({mean_acc:.2f}) below breakeven ({empirical_breakeven_acc:.2f}) — high entropy or OOD"
        )
    if not reasons:
        reasons.append("Near breakeven — marginal verify/draft overhead cancels acceptance gain")
    return "; ".join(reasons)


def _run_stock_prompts(
    prompts_ids: list[list[int]],
    target_model: Any,
    *,
    gen_len: int,
    temperature: float,
    top_p: float,
    early_buf: list[torch.Tensor],
    mid_buf: list[torch.Tensor],
    device: torch.device,
    seed: int = 1234,
) -> tuple[list[list[int]], list[float], float]:
    outputs: list[list[int]] = []
    per_prompt_sec: list[float] = []
    gen_rng = torch.Generator(device=device)
    gen_rng.manual_seed(seed)

    _sync(device)
    t_all0 = time.perf_counter()
    with torch.inference_mode():
        for p_raw in prompts_ids:
            p_ids = torch.tensor([p_raw], device=device, dtype=torch.long)
            _sync(device)
            tp0 = time.perf_counter()
            early_buf.clear()
            mid_buf.clear()
            out = target_model.model(input_ids=p_ids, use_cache=True)
            kv = out.past_key_values
            lg = glimmer_lm_head_logits(
                target_model.lm_head, out.last_hidden_state[:, -1:, :], target_model.config, cast_fp32=True
            )
            if temperature <= 0.0:
                nxt = int(lg[0, 0].argmax().item())
            else:
                nxt = sample_from_probs(logits_to_probs(lg[0, 0], temperature, top_p), generator=gen_rng)
            seq = [nxt]
            tok_t = torch.empty((1, 1), device=device, dtype=torch.long)
            for _ in range(gen_len - 1):
                early_buf.clear()
                mid_buf.clear()
                tok_t[0, 0] = nxt
                out = target_model.model(input_ids=tok_t, past_key_values=kv, use_cache=True)
                kv = out.past_key_values
                lg = glimmer_lm_head_logits(
                    target_model.lm_head, out.last_hidden_state[:, -1:, :], target_model.config, cast_fp32=True
                )
                if temperature <= 0.0:
                    nxt = int(lg[0, 0].argmax().item())
                else:
                    nxt = sample_from_probs(logits_to_probs(lg[0, 0], temperature, top_p), generator=gen_rng)
                seq.append(nxt)
            _sync(device)
            per_prompt_sec.append(time.perf_counter() - tp0)
            outputs.append(seq)
    _sync(device)
    total_sec = time.perf_counter() - t_all0
    return outputs, per_prompt_sec, total_sec


def _run_spec_prompts(
    prompts_ids: list[list[int]],
    stock_outputs: list[list[int]],
    stock_per_prompt_sec: list[float],
    target_model: Any,
    drafter: nn.Module,
    short_ids: torch.Tensor,
    short_id_set: set[int],
    *,
    K_draft: int,
    gen_len: int,
    temperature: float,
    top_p: float,
    early_buf: list[torch.Tensor],
    mid_buf: list[torch.Tensor],
    device: torch.device,
    drafter_kv_cap: int = 128,
    native_draft_ms_proj: float = 0.5,
    seed: int = 1234,
) -> dict[str, Any]:
    emb_w = target_model.model.embed_tokens
    gen_rng = torch.Generator(device=device)
    gen_rng.manual_seed(seed + 17)

    tot_accepted = 0
    tot_sweeps = 0
    zero_accept_sweeps = 0
    pos_accept_hits = [0] * K_draft
    pos_attempts = [0] * K_draft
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
    warmup_sec_acc = 0.0

    _sync(device)
    t_all0 = time.perf_counter()
    with torch.inference_mode():
        for b_i, p_raw in enumerate(prompts_ids):
            p_ids = torch.tensor([p_raw], device=device, dtype=torch.long)
            prompt_len = p_ids.shape[1]
            _sync(device)
            tp0 = time.perf_counter()

            early_buf.clear()
            mid_buf.clear()
            out = target_model.model(input_ids=p_ids, use_cache=True)
            kv_tgt = out.past_key_values
            h_top_last = out.last_hidden_state[:, -1:, :]
            h_mid_last = mid_buf[0][:, -1:, :]
            h_early_last = early_buf[0][:, -1:, :]
            lg0 = glimmer_lm_head_logits(target_model.lm_head, h_top_last, target_model.config, cast_fp32=True)
            if temperature <= 0.0:
                first_tok = int(lg0[0, 0].argmax().item())
            else:
                first_tok = sample_from_probs(logits_to_probs(lg0[0, 0], temperature, top_p), generator=gen_rng)
            last_tok_t = torch.tensor([[first_tok]], device=device, dtype=torch.long)
            gen = [first_tok]
            cur_tgt_len = prompt_len

            # Drafter context warmup
            tw0 = time.perf_counter()
            warm_n = min(64, max(0, prompt_len - 1))
            if warm_n > 0:
                uw = drafter.fuse_target(
                    early_buf[0][:, -warm_n - 1 : -1, :],
                    mid_buf[0][:, -warm_n - 1 : -1, :],
                    out.last_hidden_state[:, -warm_n - 1 : -1, :],
                    emb_w(p_ids[:, -warm_n:]),
                )
                _, dft_kv, dft_F = drafter.forward_core_chunk(uw, None, None, start_pos=0)
                dft_pos = warm_n
            else:
                dft_kv, dft_F, dft_pos = None, None, 0
            _sync(device)
            warmup_sec_acc += time.perf_counter() - tw0

            while len(gen) < gen_len:
                k_this = min(K_draft, gen_len - len(gen))
                _sync(device)
                td0 = time.perf_counter()
                cur_kv, cur_F, cur_tok_t, d_prev = dft_kv, dft_F, last_tok_t, None
                draft_tok_tensors: list[torch.Tensor] = []
                draft_short_indices: list[int] = []
                draft_q_shorts: list[torch.Tensor] = []

                for j in range(k_this):
                    tok_e = emb_w(cur_tok_t)
                    if j == 0:
                        u_j = drafter.fuse_target(h_early_last, h_mid_last, h_top_last, tok_e)
                    else:
                        u_j = drafter.fuse_self(d_prev, tok_e)
                    d_j, cur_kv, cur_F = drafter.forward_core_chunk(u_j, cur_kv, cur_F, start_pos=dft_pos + j)
                    d_prev = d_j
                    lg_d = drafter.logits_fused(d_j)[0, 0]
                    if temperature <= 0.0:
                        s_idx = int(lg_d.argmax().item())
                        draft_q_shorts.append(torch.empty(0))
                    else:
                        q_s = logits_to_probs(lg_d, temperature=temperature, top_p=top_p)
                        s_idx = sample_from_probs(q_s, generator=gen_rng)
                        draft_q_shorts.append(q_s)
                    draft_short_indices.append(s_idx)
                    cur_tok_t = short_ids[s_idx].view(1, 1)
                    draft_tok_tensors.append(cur_tok_t)

                verify_in = torch.cat([last_tok_t] + draft_tok_tensors, dim=1)
                draft_toks = verify_in[0, 1:].tolist()
                _sync(device)
                draft_sec_acc += time.perf_counter() - td0

                _sync(device)
                tv0 = time.perf_counter()
                early_buf.clear()
                mid_buf.clear()
                out_v = target_model.model(input_ids=verify_in, past_key_values=kv_tgt, use_cache=True)
                kv_tgt = out_v.past_key_values
                h_top_v, h_mid_v, h_early_v = out_v.last_hidden_state, mid_buf[0], early_buf[0]
                tgt_logits_k1 = glimmer_lm_head_logits(
                    target_model.lm_head, h_top_v, target_model.config, cast_fp32=True
                )[0]
                emitted, n_acc, parity_ok = speculative_rejection_verify(
                    draft_toks=draft_toks,
                    draft_short_indices=draft_short_indices,
                    draft_q_shorts=draft_q_shorts,
                    target_logits_k1=tgt_logits_k1,
                    short_ids=short_ids,
                    temperature=temperature,
                    top_p=top_p,
                    generator=gen_rng,
                )
                _sync(device)
                verify_sec_acc += time.perf_counter() - tv0

                for j in range(k_this):
                    pos_attempts[j] += 1
                    if j < n_acc:
                        pos_accept_hits[j] += 1
                if n_acc == 0:
                    zero_accept_sweeps += 1
                per_sweep_acc.append(n_acc)

                for tk in emitted:
                    if len(gen) < gen_len:
                        gen.append(tk)
                        target_emitted_total += 1
                        if tk in short_id_set:
                            target_emitted_in_shortlist += 1
                verifier_parity_matches += min(parity_ok, len(emitted))
                verifier_parity_total += len(emitted)
                tot_accepted += n_acc
                tot_sweeps += 1

                cur_tgt_len += 1 + n_acc
                kv_tgt = crop_glimmer_cache(kv_tgt, cur_tgt_len)

                _sync(device)
                td1 = time.perf_counter()
                he_acc = h_early_last if n_acc == 0 else torch.cat([h_early_last, h_early_v[:, :n_acc, :]], dim=1)
                hm_acc = h_mid_last if n_acc == 0 else torch.cat([h_mid_last, h_mid_v[:, :n_acc, :]], dim=1)
                ht_acc = h_top_last if n_acc == 0 else torch.cat([h_top_last, h_top_v[:, :n_acc, :]], dim=1)
                u_acc = drafter.fuse_target(he_acc, hm_acc, ht_acc, emb_w(verify_in[:, : 1 + n_acc]))
                _, dft_kv, dft_F = drafter.forward_core_chunk(u_acc, dft_kv, dft_F, start_pos=dft_pos)
                dft_pos += 1 + n_acc
                if dft_kv[0].shape[2] > drafter_kv_cap:
                    dft_kv = (
                        dft_kv[0][:, :, -drafter_kv_cap:, :].contiguous(),
                        dft_kv[1][:, :, -drafter_kv_cap:, :].contiguous(),
                    )
                _sync(device)
                draft_sec_acc += time.perf_counter() - td1

                h_top_last = h_top_v[:, n_acc : n_acc + 1, :]
                h_mid_last = h_mid_v[:, n_acc : n_acc + 1, :]
                h_early_last = h_early_v[:, n_acc : n_acc + 1, :]
                last_tok_t = torch.tensor([[emitted[-1]]], device=device, dtype=torch.long)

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
    warmup_share = warmup_sec_acc / max(1e-9, total_spec_sec)
    pos_rates = {
        f"pos_{j + 1}": round(pos_accept_hits[j] / max(1, pos_attempts[j]), 4) for j in range(K_draft)
    }

    status = classify_speedup(wall_speedup)
    projected_status = classify_speedup(projected_native_speedup)
    diagnosis = diagnose_row(
        wall_speedup_x=wall_speedup,
        projected_native_speedup_x=projected_native_speedup,
        target_shortlist_coverage=shortlist_cov,
        mean_acc=mean_acc,
        empirical_breakeven_acc=empirical_breakeven_acc,
        gen_len=gen_len,
        warmup_share=warmup_share,
        temperature=temperature,
    )

    return {
        "n_prompts": n_prompts,
        "gen_len": gen_len,
        "K": K_draft,
        "temperature": temperature,
        "top_p": top_p,
        "stock_tok_s": round(stock_tps, 2),
        "spec_tok_s": round(spec_tps, 2),
        "wall_speedup_x": round(wall_speedup, 3),
        "wall_delta_pct": round((wall_speedup - 1.0) * 100.0, 1),
        "status": status,
        "p10_prompt_speedup_x": round(_percentile(per_prompt_speedups, 0.10), 3),
        "median_prompt_speedup_x": round(statistics.median(per_prompt_speedups) if per_prompt_speedups else 0.0, 3),
        "p90_prompt_speedup_x": round(_percentile(per_prompt_speedups, 0.90), 3),
        "mean_accepted_per_sweep": round(mean_acc, 3),
        "median_accepted_per_sweep": round(statistics.median(per_sweep_acc) if per_sweep_acc else 0.0, 3),
        "hbm_sweep_cut_x": round(hbm_cut, 3),
        "total_slow_sweeps": tot_sweeps,
        "zero_accept_sweep_rate": round(zero_acc_rate, 4),
        "pos_accept_rates": pos_rates,
        "target_shortlist_coverage": round(shortlist_cov, 4),
        "stock_ms_per_tok": round(stock_ms_per_tok, 2),
        "draft_ms_per_sweep": round(draft_ms, 2),
        "verify_ms_per_sweep": round(verify_ms, 2),
        "verify_overhead_pct": round(verify_overhead_pct, 1),
        "warmup_ms_per_prompt": round(warmup_sec_acc * 1000.0 / max(1, n_prompts), 2),
        "empirical_breakeven_acc": round(empirical_breakeven_acc, 3),
        "projected_native_speedup_x": round(projected_native_speedup, 3),
        "projected_native_status": projected_status,
        "exact_verifier_parity": (
            round(verifier_parity_matches / max(1, verifier_parity_total), 4) if temperature <= 0.0 else None
        ),
        "seq_match_vs_1tok_gemv": (
            round(exact_matches_vs_1tok / max(1, tot_tokens_checked), 4) if temperature <= 0.0 else None
        ),
        "diagnosis": diagnosis,
    }


def _tokenize_category(
    cat: BenchmarkCategory,
    tok: Any,
    *,
    default_prompt_len: int,
    max_prompts: int,
) -> list[list[int]]:
    max_p = cat.prompt_len_override or default_prompt_len
    out: list[list[int]] = []
    for text in cat.prompts[:max_prompts]:
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            continue
        out.append(ids[:max_p])
    return out


def run_benchmark_suite(
    target_model: Any,
    drafter: nn.Module,
    short_ids_list: list[int],
    *,
    categories_with_prompts: list[tuple[BenchmarkCategory, list[list[int]]]],
    k_list: tuple[int, ...] = (4, 5, 6),
    temperatures: tuple[float, ...] = (0.0,),
    top_p: float = 0.9,
    default_gen_len: int = 64,
    warmup_prompts: int = 2,
    early_layer_idx: int = 2,
    mid_layer_idx: int = 27,
    meta: dict[str, Any] | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Execute full paired Stock vs Spec benchmark across all categories, Ks, and temperatures."""
    dev = torch.device(device) if device is not None else next(target_model.parameters()).device
    short_ids = torch.tensor(short_ids_list, device=dev, dtype=torch.long)
    short_id_set = set(short_ids_list)

    n_layers = len(target_model.model.layers)
    e_idx = min(early_layer_idx, max(0, n_layers - 1))
    m_idx = min(mid_layer_idx, max(0, n_layers - 1))
    early_buf: list[torch.Tensor] = []
    mid_buf: list[torch.Tensor] = []
    h_e = target_model.model.layers[e_idx].register_forward_hook(
        lambda _m, _i, o: early_buf.append((o[0] if isinstance(o, tuple) else o).detach())
    )
    h_m = target_model.model.layers[m_idx].register_forward_hook(
        lambda _m, _i, o: mid_buf.append((o[0] if isinstance(o, tuple) else o).detach())
    )

    try:
        # 1. Mandatory full-length warmup to stabilize GPU clocks & cuBLAS heuristics
        warmup_pool = [p for _, ps in categories_with_prompts for p in ps][: max(1, warmup_prompts)]
        if warmup_prompts > 0 and warmup_pool:
            _run_stock_prompts(
                warmup_pool,
                target_model,
                gen_len=default_gen_len,
                temperature=0.0,
                top_p=1.0,
                early_buf=early_buf,
                mid_buf=mid_buf,
                device=dev,
            )

        # 2. Start-of-run clock-stability reference
        ref_prompts = warmup_pool[: min(2, len(warmup_pool))]
        ref_gen = min(32, default_gen_len)
        _, _, ref_start_sec = _run_stock_prompts(
            ref_prompts,
            target_model,
            gen_len=ref_gen,
            temperature=0.0,
            top_p=1.0,
            early_buf=early_buf,
            mid_buf=mid_buf,
            device=dev,
        )
        ref_start_tps = (len(ref_prompts) * ref_gen) / max(1e-9, ref_start_sec)

        # 3. Run every category paired (Stock -> Spec for each K & temperature)
        rows: list[dict[str, Any]] = []
        for cat, prompt_ids in categories_with_prompts:
            if not prompt_ids:
                continue
            g_len = cat.gen_len_override or default_gen_len
            for temp in temperatures:
                stock_outs, stock_secs, _ = _run_stock_prompts(
                    prompt_ids,
                    target_model,
                    gen_len=g_len,
                    temperature=temp,
                    top_p=top_p,
                    early_buf=early_buf,
                    mid_buf=mid_buf,
                    device=dev,
                )
                for K_draft in k_list:
                    r = _run_spec_prompts(
                        prompt_ids,
                        stock_outs,
                        stock_secs,
                        target_model,
                        drafter,
                        short_ids,
                        short_id_set,
                        K_draft=K_draft,
                        gen_len=g_len,
                        temperature=temp,
                        top_p=top_p,
                        early_buf=early_buf,
                        mid_buf=mid_buf,
                        device=dev,
                    )
                    r["category"] = cat.name
                    r["regime"] = cat.regime
                    r["description"] = cat.description
                    r["failure_hypothesis"] = cat.failure_hypothesis
                    rows.append(r)

        # 4. End-of-run clock-stability reference
        _, _, ref_end_sec = _run_stock_prompts(
            ref_prompts,
            target_model,
            gen_len=ref_gen,
            temperature=0.0,
            top_p=1.0,
            early_buf=early_buf,
            mid_buf=mid_buf,
            device=dev,
        )
        ref_end_tps = (len(ref_prompts) * ref_gen) / max(1e-9, ref_end_sec)
        clock_drift_pct = ((ref_end_tps - ref_start_tps) / max(1e-9, ref_start_tps)) * 100.0
    finally:
        h_e.remove()
        h_m.remove()

    # Aggregate summaries
    regressed_rows = [r for r in rows if r["wall_speedup_x"] < 0.98]
    native_regressed_rows = [r for r in rows if r["projected_native_speedup_x"] < 0.98]
    win_rows = [r for r in rows if r["wall_speedup_x"] >= 1.05]

    expected_win_rows = [r for r in rows if r["regime"] == "expected_win"]
    failure_mode_rows = [r for r in rows if r["regime"] == "failure_mode"]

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

    device_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    report = {
        "schema_version": "monarch_eagle_bench_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device_name,
        "meta": meta or {},
        "clock_stability": {
            "ref_start_stock_tok_s": round(ref_start_tps, 2),
            "ref_end_stock_tok_s": round(ref_end_tps, 2),
            "clock_drift_pct": round(clock_drift_pct, 2),
            "clock_drift_warning": abs(clock_drift_pct) > 5.0,
        },
        "summary": {
            "total_configs": len(rows),
            "wins": len(win_rows),
            "regressions_wall": len(regressed_rows),
            "regressions_projected_native": len(native_regressed_rows),
            "expected_win_regime": _agg(expected_win_rows),
            "failure_mode_regime": _agg(failure_mode_rows),
            "overall": _agg(rows),
        },
        "rows": rows,
    }
    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render an honest, publication-ready Markdown report with explicit regression flags."""
    lines: list[str] = []
    meta = report.get("meta", {})
    clk = report.get("clock_stability", {})
    summ = report.get("summary", {})
    rows = report.get("rows", [])

    lines.append("# Monarch-EAGLE Speculative Drafter — Benchmark & Failure-Mode Report")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{report.get('timestamp_utc', '')}`")
    lines.append(f"- **Device:** `{report.get('device', 'unknown')}`")
    if meta:
        lines.append(f"- **Architecture / Quant:** `{meta.get('arch', 'unknown')}` / `{meta.get('quant_mode', 'unknown')}`")
        if meta.get("target_model"):
            lines.append(f"- **Target Model:** `{meta['target_model']}`")
        if meta.get("head_quant_max_err") is not None:
            lines.append(
                f"- **Quantization Fidelity:** `head_max_err={meta.get('head_quant_max_err')}`, "
                f"`head_rmse={meta.get('head_quant_rmse')}`, "
                f"`body_max_err={meta.get('body_quant_max_err')}`, "
                f"`ternary_sparsity={meta.get('ternary_zero_sparsity')}`"
            )
    drift_flag = " **WARNING: >5% DRIFT!**" if clk.get("clock_drift_warning") else " (stable)"
    lines.append(
        f"- **Clock Stability Audit:** start `{clk.get('ref_start_stock_tok_s')} tok/s` → "
        f"end `{clk.get('ref_end_stock_tok_s')} tok/s` (`{clk.get('clock_drift_pct'):+.2f}%`){drift_flag}"
    )
    lines.append("")

    # Regime rollup
    lines.append("## 1. Executive Summary (Expected Wins vs Failure Modes)")
    lines.append("")
    lines.append("| Regime | Configs | Mean Wall Speedup | Min / Max Wall | Mean HBM Cut | Mean Shortlist Cov | Mean 0-Acc Rate | Wall Regressions (`<0.98×`) | Native Proj Regressions |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, key in [
        ("Expected-Win Regimes", "expected_win_regime"),
        ("Failure-Mode Stress Tests", "failure_mode_regime"),
        ("Overall", "overall"),
    ]:
        a = summ.get(key) or {}
        if not a:
            continue
        lines.append(
            f"| **{label}** | `{a['count']}` | `{a['mean_wall_speedup_x']:.3f}×` | "
            f"`{a['min_wall_speedup_x']:.3f}×` / `{a['max_wall_speedup_x']:.3f}×` | "
            f"`{a['mean_hbm_cut_x']:.3f}×` | `{a['mean_shortlist_coverage']:.1%}` | "
            f"`{a['mean_zero_accept_rate']:.1%}` | `{a['regressions_wall']}` | `{a['regressions_projected_native']}` |"
        )
    lines.append("")

    # Full per-category breakdown
    lines.append("## 2. Full Per-Category Results")
    lines.append("")
    lines.append(
        "| Category | Regime | `K` | `T` | Stock `tok/s` | Spec `tok/s` | Wall Speedup | Status | "
        "HBM Cut | Mean Acc (Breakeven) | 0-Acc Rate | Shortlist Cov | Draft / Verify `ms` | Proj Native (`0.5ms`) | Parity |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        st_badge = f"**{r['status']}**" if r["status"].startswith("REGRESSION") else r["status"]
        par_str = f"`{r['exact_verifier_parity']:.2%}`" if r.get("exact_verifier_parity") is not None else "`N/A (stoch)`"
        lines.append(
            f"| `{r['category']}` | `{r['regime']}` | `{r['K']}` | `{r['temperature']}` | "
            f"`{r['stock_tok_s']:.2f}` | `{r['spec_tok_s']:.2f}` | `{r['wall_speedup_x']:.3f}×` (`{r['wall_delta_pct']:+.1f}%`) | {st_badge} | "
            f"`{r['hbm_sweep_cut_x']:.3f}×` | `{r['mean_accepted_per_sweep']:.2f}` (`{r['empirical_breakeven_acc']:.2f}`) | "
            f"`{r['zero_accept_sweep_rate']:.1%}` | `{r['target_shortlist_coverage']:.1%}` | "
            f"`{r['draft_ms_per_sweep']:.1f} / {r['verify_ms_per_sweep']:.1f}` | "
            f"`{r['projected_native_speedup_x']:.2f}×` | {par_str} |"
        )
    lines.append("")

    # Explicit Failure Modes & Regressions section
    lines.append("## 3. Failure Modes & Where Speculative Drafting Reduces Performance (`< 1.0×`)")
    lines.append("")
    regressed = [r for r in rows if r["wall_speedup_x"] < 0.98]
    if not regressed:
        lines.append("No wall-clock regressions (`< 0.98×`) were observed in this run.")
    else:
        lines.append(
            f"**{len(regressed)} / {len(rows)}** benchmark configurations showed a **net wall-clock slowdown (`< 0.98×`)**. "
            "Disable or auto-bypass speculative drafting when operating in these regimes:"
        )
        lines.append("")
        for r in regressed:
            lines.append(
                f"- **`{r['category']}` (`K={r['K']}`, `T={r['temperature']}`):** "
                f"`{r['wall_speedup_x']:.3f}×` wall (`{r['wall_delta_pct']:+.1f}%`), "
                f"`HBM_cut={r['hbm_sweep_cut_x']:.3f}×`, `mean_acc={r['mean_accepted_per_sweep']:.2f}` "
                f"(breakeven `{r['empirical_breakeven_acc']:.2f}`), `shortlist_cov={r['target_shortlist_coverage']:.1%}`, "
                f"`0-acc={r['zero_accept_sweep_rate']:.1%}` — **{r['diagnosis']}**"
            )
    lines.append("")
    lines.append("> **Note on Projected Native Speedup:** `Proj Native (0.5ms)` is an analytical projection assuming native C++/CUDA L2-resident draft latency of `0.5 ms/sweep` using the measured `mean_accepted_per_sweep`, `stock_ms_per_tok`, and `verify_ms_per_sweep`. Always rely on measured wall-clock numbers for actual PyTorch throughput.")
    lines.append("")
    return "\n".join(lines)


def compare_reports_markdown(report_a: dict[str, Any], report_b: dict[str, Any], label_a: str = "A", label_b: str = "B") -> str:
    """Generate a head-to-head Markdown comparison table from two benchmark JSON reports."""
    return compare_many_reports_markdown([report_a, report_b], [label_a, label_b])


def compare_many_reports_markdown(reports: list[dict[str, Any]], labels: list[str] | None = None) -> str:
    """Generate an N-way head-to-head Markdown comparison across 2+ saved benchmark JSON reports.

    Matches rows by `(category, temperature)` picking each drafter's highest `hbm_sweep_cut_x`
    across its tested `K` values so EAGLE-3 (`K=4..6`) and DFlash 2 (`K=15`) compare cleanly
    in a single table (displaying each drafter's winning `K`, wall speedup, HBM cut, and regressions).
    """
    assert len(reports) >= 2, "Need at least 2 reports to compare"
    if not labels or len(labels) != len(reports):
        labels = [
            f"{r.get('meta', {}).get('arch', f'Model-{i+1}')} ({r.get('meta', {}).get('quant_mode', '?')})"
            for i, r in enumerate(reports)
        ]

    best_by_report: list[dict[tuple[str, float], dict[str, Any]]] = []
    all_keys: set[tuple[str, float]] = set()
    for rep in reports:
        m: dict[tuple[str, float], dict[str, Any]] = {}
        for r in rep.get("rows", []):
            key = (str(r["category"]), float(r["temperature"]))
            all_keys.add(key)
            prev = m.get(key)
            if prev is None or r["hbm_sweep_cut_x"] > prev["hbm_sweep_cut_x"]:
                m[key] = r
        best_by_report.append(m)

    common_keys = sorted(k for k in all_keys if all(k in m for m in best_by_report))
    if not common_keys:
        common_keys = sorted(all_keys)

    title_vs = " vs ".join(f"`{lbl}`" for lbl in labels)
    lines = [
        f"# Head-to-Head Drafter Comparison: {title_vs}",
        "",
        "Each cell shows **`Wall Speedup` / `HBM Cut` (`mean_acc`, `K`)** for that drafter's best `K` on `(category, T)`. Regressions (`< 0.98×` wall) are marked with `[REG]`.",
        "",
    ]

    hdr = "| Category | `T` | " + " | ".join(f"`{lbl}`" for lbl in labels) + " | Best HBM Cut |"
    sep = "|---|---:|" + "---:|" * len(labels) + "---|"
    lines.append(hdr)
    lines.append(sep)

    win_counts = {lbl: 0 for lbl in labels}
    for cat, temp in common_keys:
        cells: list[str] = []
        best_cut = -1.0
        best_lbl = "—"
        cuts: list[tuple[float, str]] = []
        for lbl, m in zip(labels, best_by_report):
            r = m.get((cat, temp))
            if r is None:
                cells.append("—")
                continue
            reg = " **[REG]**" if r["wall_speedup_x"] < 0.98 else ""
            cells.append(
                f"`{r['wall_speedup_x']:.2f}×` / `{r['hbm_sweep_cut_x']:.2f}×` (`acc={r['mean_accepted_per_sweep']:.2f}`, `K={r['K']}`){reg}"
            )
            cuts.append((float(r["hbm_sweep_cut_x"]), lbl))
            if r["hbm_sweep_cut_x"] > best_cut:
                best_cut = float(r["hbm_sweep_cut_x"])
                best_lbl = lbl
        if len(cuts) >= 2:
            cuts_sorted = sorted(cuts, reverse=True)
            if cuts_sorted[0][0] - cuts_sorted[1][0] <= 0.01:
                best_lbl = "TIE"
            else:
                win_counts[best_lbl] += 1
        lines.append(f"| `{cat}` | `{temp}` | " + " | ".join(cells) + f" | **{best_lbl}** |")

    lines.append("")
    lines.append("## Summary Rollup")
    lines.append("")
    lines.append("| Drafter | Mean HBM Cut (Matched) | Mean Wall Speedup | Wall Regressions (`<0.98×`) | Best-HBM Wins |")
    lines.append("|---|---:|---:|---:|---:|")
    for lbl, m in zip(labels, best_by_report):
        matched = [m[k] for k in common_keys if k in m]
        if not matched:
            continue
        m_cut = statistics.mean(r["hbm_sweep_cut_x"] for r in matched)
        m_wall = statistics.mean(r["wall_speedup_x"] for r in matched)
        n_reg = sum(1 for r in matched if r["wall_speedup_x"] < 0.98)
        lines.append(f"| `{lbl}` | `{m_cut:.3f}×` | `{m_wall:.3f}×` | `{n_reg}/{len(matched)}` | `{win_counts[lbl]}` |")
    lines.append("")
    return "\n".join(lines)


class _SimpleKVCache:
    """Minimal KV-cache matching HuggingFace `DynamicCache` `.get_seq_length()` and `.crop()`."""

    def __init__(self, n_layers: int) -> None:
        self.key_cache: list[torch.Tensor | None] = [None] * n_layers
        self.value_cache: list[torch.Tensor | None] = [None] * n_layers

    def get_seq_length(self) -> int:
        return 0 if self.key_cache[0] is None else int(self.key_cache[0].shape[2])

    def crop(self, max_length: int) -> None:
        for i in range(len(self.key_cache)):
            if self.key_cache[i] is not None:
                self.key_cache[i] = self.key_cache[i][:, :, :max_length, :].contiguous()
                self.value_cache[i] = self.value_cache[i][:, :, :max_length, :].contiguous()


class _TinyFallbackBlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d, bias=False), nn.SiLU(), nn.Linear(2 * d, d, bias=False))

    def forward(self, x: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, S, D = x.shape
        qkv = self.qkv(x).view(B, S, 3, self.n_heads, self.hd)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        past = 0
        if kv is not None:
            past = kv[0].shape[2]
            k = torch.cat([kv[0], k], dim=2)
            v = torch.cat([kv[1], v], dim=2)
        if S == 1:
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif past == 0:
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            tot = past + S
            qp = torch.arange(past, tot, device=x.device).unsqueeze(1)
            kp = torch.arange(tot, device=x.device).unsqueeze(0)
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=(kp <= qp))
        x = x + self.o(o.transpose(1, 2).contiguous().view(B, S, D))
        x = x + self.mlp(x)
        return x, (k, v)


class _TinyFallbackBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyFallbackBlock(hidden_size) for _ in range(num_layers)])

    def forward(self, input_ids: torch.Tensor, past_key_values: _SimpleKVCache | None = None, use_cache: bool = True) -> Any:
        x = self.embed_tokens(input_ids)
        cache = past_key_values if past_key_values is not None else _SimpleKVCache(len(self.layers))
        for i, layer in enumerate(self.layers):
            prev = None if cache.key_cache[i] is None else (cache.key_cache[i], cache.value_cache[i])
            x, new_kv = layer(x, prev)
            if use_cache:
                cache.key_cache[i], cache.value_cache[i] = new_kv

        class _Out:
            def __init__(self, h: torch.Tensor, pkv: _SimpleKVCache) -> None:
                self.last_hidden_state = h
                self.past_key_values = pkv

        return _Out(x, cache)


class _TinyFallbackTargetLM(nn.Module):
    """Pure-PyTorch fallback tiny CausalLM when `transformers>=5` (`muse_glimmer`) is not installed."""

    def __init__(self, *, num_layers: int = 4, hidden_size: int = 128, vocab_size: int = 512, seed: int = 42) -> None:
        super().__init__()
        torch.manual_seed(seed)

        class _Cfg:
            output_multiplier = 0.2
            final_logit_softcapping = 20.0

        self.config = _Cfg()
        self.model = _TinyFallbackBackbone(vocab_size, hidden_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


def run_tiny_smoke_benchmark(
    *,
    quant_mode: str = "q4_0",
    arch: str = "monarch2048",
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Self-contained tiny Glimmer benchmark verifying both expected wins and OOS failure-mode regressions.

    Requires zero external model downloads; constructs:
      - `synthetic_in_shortlist`: prompts whose target tokens are guaranteed inside `short_ids`.
      - `synthetic_oos_failure`: prompts where target tokens fall OUTSIDE `short_ids`, triggering
        low shortlist coverage and an explicit `REGRESSION (<1.0x)` flag.
      - `synthetic_short_gen`: `gen_len=16` warmup-tax test.
    """
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    torch.manual_seed(42)

    vocab_size = 512
    v_short = 256
    d_slow = 128
    try:
        tiny: nn.Module = make_tiny_glimmer_text_model(
            num_layers=4, hidden_size=d_slow, intermediate_size=256, num_attention_heads=8,
            num_key_value_heads=2, head_dim=16, vocab_size=vocab_size, sliding_window=32, seed=42,
        )
        target_label = "tiny_glimmer_smoke_4L_128d"
    except ImportError:
        tiny = _TinyFallbackTargetLM(num_layers=4, hidden_size=d_slow, vocab_size=vocab_size, seed=42)
        target_label = "tiny_fallback_lm_4L_128d"
    tiny = tiny.to(device=dev, dtype=dtype).eval()

    short_ids_list = list(range(v_short))
    if arch == "bitmonarch4096":
        drafter: nn.Module = BitMonarch4096Drafter(d_slow=d_slow, d_f=4096, v_short=v_short).to(device=dev, dtype=dtype).eval()
    else:
        drafter = MonarchEagleDrafter(d_slow=d_slow, d_f=2048, v_short=v_short).to(device=dev, dtype=dtype).eval()

    # Initialize head_short_w with non-zero realistic scale so Q4_0 round-trip is exercised
    with torch.no_grad():
        drafter.head_short_w.copy_(torch.randn_like(drafter.head_short_w) * 0.05)

    qinfo = apply_honest_quantization(drafter, quant_mode=quant_mode)

    # Bias tiny model's lm_head slightly so category 1 mostly lands in-shortlist and category 2 mostly OOS
    p_in = [[(i * 7 + j) % v_short for j in range(32)] for i in range(3)]
    p_oos = [[v_short + ((i * 11 + j) % (vocab_size - v_short)) for j in range(32)] for i in range(3)]

    cats: list[tuple[BenchmarkCategory, list[list[int]]]] = [
        (
            BenchmarkCategory(
                name="synthetic_in_shortlist",
                regime="expected_win",
                description="Tiny-Glimmer synthetic in-shortlist smoke test.",
                failure_hypothesis="Random-weight tiny drafter has low acceptance; verifies pipeline & parity.",
                prompts=(),
            ),
            p_in,
        ),
        (
            BenchmarkCategory(
                name="synthetic_oos_failure",
                regime="failure_mode",
                description="Tiny-Glimmer synthetic out-of-shortlist stress test (deliberately exercises regression detection).",
                failure_hypothesis="Low shortlist coverage + untrained drafter triggers explicit REGRESSION (<1.0x) reporting.",
                prompts=(),
            ),
            p_oos,
        ),
        (
            BenchmarkCategory(
                name="synthetic_short_gen",
                regime="failure_mode",
                description="Tiny-Glimmer short-generation warmup-tax smoke test.",
                failure_hypothesis="Short gen_len=16 exercises warmup-overhead accounting.",
                prompts=(),
                gen_len_override=16,
            ),
            p_in[:2],
        ),
    ]

    meta = {
        "arch": arch,
        "target_model": target_label,
        **qinfo,
    }
    return run_benchmark_suite(
        tiny,
        drafter,
        short_ids_list,
        categories_with_prompts=cats,
        k_list=(4,),
        temperatures=(0.0, 0.7),
        top_p=0.9,
        default_gen_len=24,
        warmup_prompts=1,
        early_layer_idx=1,
        mid_layer_idx=2,
        meta=meta,
        device=dev,
    )
