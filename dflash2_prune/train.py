#!/usr/bin/env python3
"""Multi-anchor parallel block-diffusion trainer for Option B (`MonarchMLPDFlash2`) & Option A (`L2MonarchDFlash2`).

Upgrades over single-block prototype:
  - Packs `n_blocks` (default 16) non-overlapping masked blocks per 512-token sequence with exact
    zero-leakage block-diagonal attention masks + `conv_block_size` isolation (~16x-32x higher
    supervised token throughput per target model forward pass!).
  - Supports `--verify-baseline` preflight gate to verify official `Muse-Glimmer-1.5-30B-assistant`
    achieves high acceptance before spending GPU minutes on training.
  - Option B initializes 66/66 non-MLP weights from `meta-models/Muse-Glimmer-1.5-30B-assistant`
    (exact v1.5 match!), runs multi-block Stage-1 Monarch-6656 MLP distillation, then Stage-2
    end-to-end block-diffusion KL + selector fine-tuning.
  - Option A trains 4L `Q4_0` (`66.79 MiB < 72 MiB` L2) or 5L hybrid ternary (`47.05 MiB`) with
    `eigh` SVD init + multi-anchor block-diffusion KL + selector loss.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dflash2_prune.model import (
    DFlashKVCache,
    DenseDFlash2,
    L2MonarchDFlash2,
    L2MonarchDFlash2Config,
    MonarchMLPDFlash2,
    MonarchMLPDFlash2Config,
    dflash2_rejection_verify,
    load_dflash2_baseline,
)
from dflash2_prune.glimmer_loader import (
    glimmer_apply_logit_postproc,
    glimmer_lm_head_logits,
    load_glimmer_text_only_from_pretrained,
)
from dflash2_prune.quant import crop_glimmer_cache
from dflash2_prune.data import stream_minipile_shuffled, stream_mixed_50_50, stream_ultrachat_shuffled, stream_wide_5domain


def _stream_hf_text_source(
    tok: Any,
    dataset_name: str,
    split: str,
    formatter: Any,
    *,
    config_name: str | None = None,
    seq_len: int = 512,
    shuffle_buf: int = 256,
    seed: int = 2026,
) -> Any:
    import random
    from datasets import load_dataset

    rng = random.Random(seed)
    while True:
        ds = (
            load_dataset(dataset_name, config_name, split=split, streaming=True)
            if config_name
            else load_dataset(dataset_name, split=split, streaming=True)
        )
        pool: list[list[int]] = []
        buf_ids: list[int] = []
        for ex in ds:
            txt = formatter(ex)
            if not txt or len(txt) < 80:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) >= seq_len:
                pool.append(ids[:seq_len])
            else:
                buf_ids.extend(ids)
                if tok.eos_token_id is not None:
                    buf_ids.append(int(tok.eos_token_id))
                if len(buf_ids) >= seq_len:
                    pool.append(buf_ids[:seq_len])
                    buf_ids = buf_ids[seq_len:]
            if len(pool) >= shuffle_buf:
                yield pool.pop(rng.randrange(len(pool)))
        rng.shuffle(pool)
        yield from pool


def stream_dflash2_diverse(tok: Any, seq_len: int = 512) -> Any:
    """Balanced 5-domain wide-text stream: Prose + Chat + Code + Math + Multilingual."""
    sources: list[tuple[str, Any, list[int]]] = []

    mp = stream_minipile_shuffled(tok, "train", seq_len=seq_len)
    sources.append(("minipile", mp, [next(mp)]))

    try:
        uc = stream_ultrachat_shuffled(tok, "train_sft", seq_len=seq_len)
        sources.append(("ultrachat", uc, [next(uc)]))
    except Exception as exc:
        print(f"  [Data] UltraChat unavailable ({exc})")

    def _fmt_alpaca(ex: dict[str, Any]) -> str:
        ins = (ex.get("instruction") or ex.get("prompt") or "").strip()
        inp = (ex.get("input") or "").strip()
        out = (ex.get("output") or ex.get("completion") or "").strip()
        if not ins or not out:
            return ""
        return f"User: {ins}\n{inp}\n\nAssistant:\n{out}" if inp else f"User: {ins}\n\nAssistant:\n{out}"

    for ds_name in ("TokenBender/code_instructions_122k_alpaca_style", "iamtarun/python_code_instructions_18k_alpaca"):
        try:
            code_it = _stream_hf_text_source(tok, ds_name, "train", _fmt_alpaca, seq_len=seq_len, seed=4091)
            sources.append((f"code:{ds_name}", code_it, [next(code_it)]))
            break
        except Exception as exc:
            print(f"  [Data] Code dataset {ds_name} unavailable ({exc})")

    def _fmt_math(ex: dict[str, Any]) -> str:
        q = (ex.get("query") or ex.get("question") or ex.get("problem") or "").strip()
        a = (ex.get("response") or ex.get("answer") or ex.get("solution") or "").strip()
        if not q or not a:
            return ""
        return f"User: {q}\n\nAssistant: {a}"

    for ds_name, cfg_name, sp in (("meta-math/MetaMathQA", None, "train"), ("openai/gsm8k", "main", "train")):
        try:
            math_it = _stream_hf_text_source(tok, ds_name, sp, _fmt_math, config_name=cfg_name, seq_len=seq_len, seed=6143)
            sources.append((f"math:{ds_name}", math_it, [next(math_it)]))
            break
        except Exception as exc:
            print(f"  [Data] Math dataset {ds_name} unavailable ({exc})")

    def _fmt_multi(ex: dict[str, Any]) -> str:
        if "inputs" in ex and "targets" in ex:
            return f"User: {(ex.get('inputs') or '').strip()}\n\nAssistant: {(ex.get('targets') or '').strip()}"
        return (ex.get("text") or "").strip()

    for ds_name, sp in (("OpenAssistant/oasst2", "train"), ("CohereForAI/aya_dataset", "train")):
        try:
            ml_it = _stream_hf_text_source(tok, ds_name, sp, _fmt_multi, seq_len=seq_len, seed=7919)
            sources.append((f"multilingual:{ds_name}", ml_it, [next(ml_it)]))
            break
        except Exception as exc:
            print(f"  [Data] Multilingual dataset {ds_name} unavailable ({exc})")

    print(f"  [Data] Diverse multi-domain stream active ({len(sources)} sources): {[s[0] for s in sources]}")
    # Round-robin with slight preference for chat/prose if all 4 are active: [uc, mp, code, multi, uc]
    idx = 0
    while True:
        name, it, peek = sources[idx % len(sources)]
        idx += 1
        if peek:
            yield peek.pop()
        else:
            yield next(it)


def build_multi_anchor_batch(
    ids_full: torch.Tensor,
    *,
    block_size: int,
    mask_token_id: int,
    n_blocks: int,
    first_anchor: int = 16,
) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `n_blocks` non-overlapping masked blocks from `ids_full [B, T]`.

    Returns:
      - `anchors`: list of `M` anchor start positions (`a_0 < a_1 < ... < a_{M-1}`, `a_m + block_size <= T`).
      - `packed_in_ids`: `[B, M * block_size]` where slot 0 of each block is `ids_full[:, a_m]` and slots `1..blk-1` are `MASK`.
      - `q_positions`: `[M * block_size]` true RoPE positions `a_m + j`.
      - `anchor_ids`: `[B, M]` anchor tokens.
      - `target_draft_ids`: `[B, M, block_size - 1]` ground-truth tokens at `a_m + 1 .. a_m + block_size - 1`.
    """
    B, T = ids_full.shape
    dev = ids_full.device
    max_start = T - block_size
    assert max_start >= first_anchor, f"Sequence len {T} too short for first_anchor={first_anchor}, block_size={block_size}"
    stride = max(block_size, (max_start - first_anchor) // max(1, n_blocks - 1)) if n_blocks > 1 else block_size
    anchors = [first_anchor + m * stride for m in range(n_blocks) if first_anchor + m * stride <= max_start]
    M = len(anchors)
    assert M >= 1

    packed = torch.full((B, M, block_size), int(mask_token_id), device=dev, dtype=torch.long)
    anc_t = torch.empty((B, M), device=dev, dtype=torch.long)
    tgt_t = torch.empty((B, M, block_size - 1), device=dev, dtype=torch.long)
    q_pos_list: list[torch.Tensor] = []
    for m, a in enumerate(anchors):
        packed[:, m, 0] = ids_full[:, a]
        anc_t[:, m] = ids_full[:, a]
        tgt_t[:, m, :] = ids_full[:, a + 1 : a + block_size]
        q_pos_list.append(torch.arange(a, a + block_size, device=dev, dtype=torch.long))

    return anchors, packed.view(B, M * block_size), torch.cat(q_pos_list, dim=0), anc_t, tgt_t


def build_multi_anchor_attention_mask(
    ctx_len: int,
    anchors: list[int],
    block_size: int,
    device: torch.device,
    sliding_window: int | None = 2048,
) -> torch.Tensor:
    """Exact zero-leakage `[1, 1, M*blk, ctx_len + M*blk]` bool mask matching single-block inference.

    Query in block `m` (at true pos `a_m + j`) attends ONLY to:
      1. Context keys `k < a_m` (within `sliding_window` if set), AND
      2. Bidirectional noise keys belonging to the SAME block `m`.
    """
    M = len(anchors)
    q_len = M * block_size
    k_ctx_pos = torch.arange(ctx_len, device=device)[None, :]  # [1, ctx_len]
    q_block_id = torch.arange(M, device=device).repeat_interleave(block_size)  # [q_len]
    q_anchor = torch.tensor(anchors, device=device, dtype=torch.long).repeat_interleave(block_size)[:, None]  # [q_len, 1]
    q_true_pos = torch.cat([torch.arange(a, a + block_size, device=device) for a in anchors], dim=0)[:, None]  # [q_len, 1]

    vis_ctx = k_ctx_pos < q_anchor  # strictly prior target context only!
    if sliding_window is not None:
        vis_ctx = vis_ctx & ((q_true_pos - k_ctx_pos) < sliding_window)

    vis_noise = q_block_id[:, None] == q_block_id[None, :]  # bidirectional within own block ONLY
    mask = torch.cat([vis_ctx, vis_noise], dim=1)
    return mask[None, None]


def block_diffusion_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    pos_decay: float = 0.90,
) -> torch.Tensor:
    """Position-weighted KL divergence over `[..., L, V]` (`L = block_size - 1`)."""
    L = student_logits.shape[-2]
    weights = torch.tensor([pos_decay ** j for j in range(L)], device=student_logits.device, dtype=torch.float32)
    weights = weights / weights.sum()
    lp_t = F.log_softmax(teacher_logits.float(), dim=-1)
    p_t = lp_t.exp()
    lp_s = F.log_softmax(student_logits.float(), dim=-1)
    kl_per_pos = (p_t * (lp_t - lp_s)).sum(dim=-1).clamp(min=0.0)  # [..., L]
    kl_mean_pos = kl_per_pos.reshape(-1, L).mean(dim=0)
    return (kl_mean_pos * weights).sum()


def _relative_mse_and_cos_loss(student: torch.Tensor, teacher: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale-invariant relative MSE + cosine distance (prevents high-norm layers from dominating)."""
    sf = student.float()
    tf = teacher.float()
    denom = tf.pow(2).mean().clamp(min=1e-4)
    rel_mse = (sf - tf).pow(2).mean() / denom
    cos_dist = (1.0 - F.cosine_similarity(sf, tf, dim=-1)).mean()
    return rel_mse, cos_dist


def compute_option_b_multi_step_loss(
    model: MonarchMLPDFlash2,
    *,
    ctx_taps_cat: torch.Tensor,
    packed_block_emb: torch.Tensor,
    q_positions: torch.Tensor,
    attn_mask: torch.Tensor,
    anchor_ids: torch.Tensor,
    target_draft_ids: torch.Tensor,
    teacher_draft_logits: torch.Tensor,
    output_head: nn.Module,
    dflash2_teacher_logits: torch.Tensor | None = None,
    dflash2_teacher_hiddens: list[torch.Tensor] | None = None,
    dflash2_teacher_final_hidden: torch.Tensor | None = None,
    dflash2_kl_weight: float = 0.80,
    hidden_align_weight: float = 2.0,
    final_hidden_weight: float = 2.0,
    selector_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-anchor dual-teacher distillation forward + loss for Option B (`MonarchMLPDFlash2`)."""
    B, M = anchor_ids.shape
    blk = model.block_size
    need_h = dflash2_teacher_hiddens is not None and len(dflash2_teacher_hiddens) > 0
    if need_h:
        h_all, s_layer_hiddens = model(
            noise_embedding=packed_block_emb,
            target_hidden=ctx_taps_cat,
            attention_mask=attn_mask,
            q_positions=q_positions,
            conv_block_size=blk,
            return_layer_hiddens=True,
        )
    else:
        h_all = model(
            noise_embedding=packed_block_emb,
            target_hidden=ctx_taps_cat,
            attention_mask=attn_mask,
            q_positions=q_positions,
            conv_block_size=blk,
        )
        s_layer_hiddens = []

    h_draft = h_all.view(B, M, blk, -1)[:, :, 1:, :].reshape(B * M, blk - 1, -1)
    s_logits = model.compute_logits(h_draft, output_head)
    t_logits = teacher_draft_logits.reshape(B * M, blk - 1, -1)
    kl_tgt = block_diffusion_kl_loss(s_logits, t_logits)

    if dflash2_teacher_logits is not None:
        df_logits = dflash2_teacher_logits.reshape(B * M, blk - 1, -1)
        kl_df = block_diffusion_kl_loss(s_logits, df_logits)
        kl_total = dflash2_kl_weight * kl_df + (1.0 - dflash2_kl_weight) * kl_tgt
    else:
        kl_df = torch.tensor(0.0, device=s_logits.device)
        kl_total = kl_tgt

    hid_loss = torch.tensor(0.0, device=s_logits.device)
    if need_h and dflash2_teacher_hiddens is not None:
        layer_losses = []
        for hs, ht in zip(s_layer_hiddens, dflash2_teacher_hiddens):
            rm, cd = _relative_mse_and_cos_loss(hs, ht)
            layer_losses.append(cd + 0.25 * rm)
        if layer_losses:
            hid_loss = torch.stack(layer_losses).mean()

    final_hid_loss = torch.tensor(0.0, device=s_logits.device)
    final_cos_val = 0.0
    if dflash2_teacher_final_hidden is not None:
        ht_f = dflash2_teacher_final_hidden.reshape(B * M, blk - 1, -1)
        rm_f, cd_f = _relative_mse_and_cos_loss(h_draft, ht_f)
        final_hid_loss = cd_f + 0.25 * rm_f
        final_cos_val = float(1.0 - cd_f.item())

    sel = (
        model.candidate_selector.transition_loss(
            h_draft, s_logits.detach(), anchor_ids.reshape(B * M), target_draft_ids.reshape(B * M, blk - 1)
        )
        if selector_weight > 0.0
        else torch.tensor(0.0, device=s_logits.device)
    )
    total = kl_total + hidden_align_weight * hid_loss + final_hidden_weight * final_hid_loss + selector_weight * sel
    top1_all = (s_logits.argmax(dim=-1) == t_logits.argmax(dim=-1)).float()
    metrics: dict[str, float] = {
        "kl_tgt": round(float(kl_tgt.item()), 4),
        "kl_df": round(float(kl_df.item()), 4),
        "hid": round(float(hid_loss.item()), 4),
        "fcos": round(final_cos_val, 4),
        "sel": round(float(sel.item()), 4),
        "top1_pos1": round(float(top1_all[:, 0].mean().item()), 4),
        "top1_mean": round(float(top1_all.mean().item()), 4),
    }
    if dflash2_teacher_logits is not None:
        top1_df = (s_logits.argmax(dim=-1) == df_logits.argmax(dim=-1)).float()
        metrics["match_df_pos1"] = round(float(top1_df[:, 0].mean().item()), 4)
        metrics["match_df_mean"] = round(float(top1_df.mean().item()), 4)
    return total, metrics


def compute_option_a_multi_step_loss(
    model: L2MonarchDFlash2,
    *,
    ctx_taps: list[torch.Tensor],
    packed_block_emb_slow: torch.Tensor,
    q_positions: torch.Tensor,
    attn_mask: torch.Tensor,
    anchor_short_ids: torch.Tensor,
    target_draft_short_ids: torch.Tensor,
    teacher_short_logits: torch.Tensor,
    lm_head_short_w: torch.Tensor,
    dflash2_teacher_short_logits: torch.Tensor | None = None,
    dflash2_teacher_final_hidden: torch.Tensor | None = None,
    dflash2_kl_weight: float = 0.60,
    hidden_align_weight: float = 0.35,
    selector_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-anchor dual-teacher distillation forward + loss for Option A (`L2MonarchDFlash2`)."""
    B, M = anchor_short_ids.shape
    blk = model.block_size
    h_all = model(
        noise_embedding_slow=packed_block_emb_slow,
        tap_tensors=ctx_taps,
        attention_mask=attn_mask,
        q_positions=q_positions,
        conv_block_size=blk,
    )
    h_draft = h_all.view(B, M, blk, -1)[:, :, 1:, :].reshape(B * M, blk - 1, -1)
    h_slow = model.out_proj(h_draft)
    raw_lg = F.linear(h_slow, lm_head_short_w.to(dtype=h_slow.dtype)).float() * float(model.cfg.output_multiplier)
    sc = float(model.cfg.final_logit_softcapping)
    s_logits = torch.tanh(raw_lg / sc) * sc if sc > 0.0 else raw_lg
    t_logits = teacher_short_logits.reshape(B * M, blk - 1, -1)
    kl_tgt = block_diffusion_kl_loss(s_logits, t_logits)

    if dflash2_teacher_short_logits is not None:
        df_logits = dflash2_teacher_short_logits.reshape(B * M, blk - 1, -1)
        kl_df = block_diffusion_kl_loss(s_logits, df_logits)
        kl_total = dflash2_kl_weight * kl_df + (1.0 - dflash2_kl_weight) * kl_tgt
    else:
        kl_df = torch.tensor(0.0, device=s_logits.device)
        kl_total = kl_tgt

    hid_loss = torch.tensor(0.0, device=s_logits.device)
    if dflash2_teacher_final_hidden is not None:
        ht = dflash2_teacher_final_hidden.reshape(B * M, blk - 1, -1)
        rm, cd = _relative_mse_and_cos_loss(h_slow, ht)
        hid_loss = cd + 0.15 * rm

    sel = model.candidate_selector.transition_loss(
        h_draft, s_logits.detach(), anchor_short_ids.reshape(B * M), target_draft_short_ids.reshape(B * M, blk - 1), ignore_index=-1
    )
    total = kl_total + hidden_align_weight * hid_loss + selector_weight * sel
    top1_all = (s_logits.argmax(dim=-1) == t_logits.argmax(dim=-1)).float()
    metrics: dict[str, float] = {
        "kl_tgt": round(float(kl_tgt.item()), 4),
        "kl_df": round(float(kl_df.item()), 4),
        "hid": round(float(hid_loss.item()), 4),
        "sel": round(float(sel.item()), 4),
        "top1_pos1": round(float(top1_all[:, 0].mean().item()), 4),
        "top1_mean": round(float(top1_all.mean().item()), 4),
    }
    if dflash2_teacher_short_logits is not None:
        top1_df = (s_logits.argmax(dim=-1) == df_logits.argmax(dim=-1)).float()
        metrics["match_df_pos1"] = round(float(top1_df[:, 0].mean().item()), 4)
        metrics["match_df_mean"] = round(float(top1_df.mean().item()), 4)
    return total, metrics


@torch.inference_mode()
def verify_baseline_acceptance(
    *,
    model_dir: str,
    dflash2_dir: str,
    min_expected_acc: float = 1.5,
) -> dict[str, Any]:
    """Fast 15-second preflight gate: verify official v1.5 DFlash2 assistant gets strong acceptance."""
    from transformers import AutoTokenizer

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    glimmer, _ = load_glimmer_text_only_from_pretrained(model_dir, dtype=torch.bfloat16, device=device)
    df_base, meta, _ = load_dflash2_baseline(dflash2_dir, device=device, dtype=torch.bfloat16, quant_mode="bf16")

    prompts = [
        "User: Explain how speculative decoding speeds up large language model inference without changing output quality.\n\nAssistant: Speculative decoding",
        "def binary_search(arr: list[int], target: int) -> int:\n    left, right = 0, len(arr) - 1\n",
    ]
    tids = df_base.target_layer_ids
    tap_bufs: dict[int, list[torch.Tensor]] = {tid: [] for tid in tids}
    hooks = [
        glimmer.model.layers[tid].register_forward_hook(
            lambda _m, _i, o, t=tid: tap_bufs[t].append((o[0] if isinstance(o, tuple) else o).detach())
        )
        for tid in tids
    ]
    emb_w = glimmer.model.embed_tokens
    results: dict[str, Any] = {}
    try:
        for mult_label, mult_val, sc_val in [
            ("glimmer_mult_0.196_sc20", 0.19611613513818404, 20.0),
            ("raw_mult_1.0_nosc", 1.0, 0.0),
        ]:
            df_base.cfg.output_multiplier = mult_val
            df_base.cfg.final_logit_softcapping = sc_val
            tot_acc = 0
            tot_swp = 0
            for text in prompts:
                ids = tok.encode(text, add_special_tokens=False)
                p_ids = torch.tensor([ids], device=device, dtype=torch.long)
                for b in tap_bufs.values():
                    b.clear()
                out = glimmer.model(input_ids=p_ids, use_cache=True)
                kv_tgt = out.past_key_values
                lg0 = glimmer_lm_head_logits(glimmer.lm_head, out.last_hidden_state[:, -1:, :], glimmer.config, cast_fp32=True)
                gen = [int(lg0[0, 0].argmax().item())]
                cur_len = p_ids.shape[1]
                cur_taps = [tap_bufs[tid][0] for tid in tids]
                dft_kv = DFlashKVCache(len(df_base.layers))
                while len(gen) < 40:
                    vsz = min(df_base.block_size, 40 - len(gen) + 1)
                    anc = gen[-1]
                    blk_in = torch.full((1, vsz), int(df_base.mask_token_id), device=device, dtype=torch.long)
                    blk_in[0, 0] = anc
                    h_all = df_base(
                        noise_embedding=emb_w(blk_in),
                        target_hidden=torch.cat(cur_taps, dim=-1),
                        start_pos=cur_len,
                        past_key_values=dft_kv,
                    )
                    dft_kv.crop(cur_len)
                    draft_toks, _, _ = df_base.propose(
                        h_all[:, 1:, :], torch.tensor([anc], device=device), glimmer.lm_head, temperature=0.0
                    )
                    vin = torch.cat([torch.tensor([[anc]], device=device), draft_toks], dim=1)
                    for b in tap_bufs.values():
                        b.clear()
                    ov = glimmer.model(input_ids=vin, past_key_values=kv_tgt, use_cache=True)
                    kv_tgt = ov.past_key_values
                    tlg = glimmer_lm_head_logits(glimmer.lm_head, ov.last_hidden_state, glimmer.config, cast_fp32=True)
                    n_acc, bonus = dflash2_rejection_verify(draft_toks, tlg, None, None, temperature=0.0)
                    gen.extend(draft_toks[0, :n_acc].tolist() + [bonus])
                    tot_acc += n_acc
                    tot_swp += 1
                    prod = 1 + n_acc
                    cur_len += prod
                    kv_tgt = crop_glimmer_cache(kv_tgt, cur_len)
                    cur_taps = [tap_bufs[tid][0][:, :prod, :] for tid in tids]
            results[mult_label] = round(tot_acc / max(1, tot_swp), 3)
    finally:
        for h in hooks:
            h.remove()

    best_acc = max(results.values())
    out = {"baseline_meta": meta, "mean_acc_by_postproc": results, "best_mean_acc": best_acc, "passed": best_acc >= min_expected_acc}
    print(f"[verify-baseline] {json.dumps(out, indent=2)}")
    if not out["passed"]:
        raise SystemExit(f"Baseline acceptance check FAILED ({best_acc:.3f} < {min_expected_acc}); aborting before wasting GPU!")
    return out


def _load_teacher_dense_mlp(safetensors_path: str | Path, layer_idx: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from safetensors import safe_open

    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        wg = f.get_tensor(f"layers.{layer_idx}.mlp.gate_proj.weight").to(device=device, dtype=dtype)
        wu = f.get_tensor(f"layers.{layer_idx}.mlp.up_proj.weight").to(device=device, dtype=dtype)
        wd = f.get_tensor(f"layers.{layer_idx}.mlp.down_proj.weight").to(device=device, dtype=dtype)
    return wg, wu, wd


def _teacher_swiglu(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
    return F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)


def _build_ood_val_batches(tok: Any, seq_len: int = 512, n_per_domain: int = 4) -> dict[str, list[list[int]]]:
    """Build fixed, never-trained-on held-out OOD validation slices for live overfitting monitoring."""
    val_sets: dict[str, list[list[int]]] = {}
    try:
        mp_val = stream_minipile_shuffled(tok, "validation", seq_len=seq_len, shuffle_buf=32, max_chunks_per_doc=1)
        val_sets["val_minipile"] = [next(mp_val)[:seq_len] for _ in range(n_per_domain)]
    except Exception:
        pass
    try:
        uc_val = stream_ultrachat_shuffled(tok, "test_sft", seq_len=seq_len, shuffle_buf=32, max_chunks_per_doc=1)
        val_sets["val_ultrachat"] = [next(uc_val)[:seq_len] for _ in range(n_per_domain)]
    except Exception:
        pass
    try:
        def _fmt_gsm(ex: dict[str, Any]) -> str:
            return f"User: {(ex.get('question') or '').strip()}\n\nAssistant: {(ex.get('answer') or '').strip()}"

        gsm_val = _stream_hf_text_source(tok, "openai/gsm8k", "test", _fmt_gsm, config_name="main", seq_len=seq_len, shuffle_buf=32, seed=9001)
        val_sets["val_gsm8k_math"] = [next(gsm_val)[:seq_len] for _ in range(n_per_domain)]
    except Exception:
        pass
    try:
        def _fmt_oasst(ex: dict[str, Any]) -> str:
            if (ex.get("lang") or "en") == "en":
                return ""
            return (ex.get("text") or "").strip()

        ml_val = _stream_hf_text_source(tok, "OpenAssistant/oasst2", "validation", _fmt_oasst, seq_len=seq_len, shuffle_buf=32, seed=9002)
        val_sets["val_multilingual"] = [next(ml_val)[:seq_len] for _ in range(n_per_domain)]
    except Exception:
        pass
    print(f"[Option B OOD Val] Built {len(val_sets)} held-out OOD validation domains: { {k: len(v) for k, v in val_sets.items()} }")
    return val_sets


@torch.no_grad()
def _eval_option_b_ood(
    drafter: MonarchMLPDFlash2,
    teacher_df: DenseDFlash2,
    glimmer: Any,
    tap_bufs: dict[int, list[torch.Tensor]],
    val_sets: dict[str, list[list[int]]],
    *,
    n_blocks: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate student vs frozen DenseDFlash2 teacher on fixed held-out OOD validation domains."""
    was_training = drafter.training
    drafter.eval()
    cfg = drafter.cfg
    B_blk = cfg.block_size
    emb_w = glimmer.model.embed_tokens
    per_dom: dict[str, dict[str, float]] = {}
    kl_all: list[float] = []
    pos1_all: list[float] = []
    mean_all: list[float] = []
    fcos_all: list[float] = []

    try:
        for dom, seqs in val_sets.items():
            if not seqs:
                continue
            ids = torch.tensor(seqs, device=device, dtype=torch.long)
            B, S = ids.shape
            anchors, packed_in, q_pos, _, _ = build_multi_anchor_batch(
                ids, block_size=B_blk, mask_token_id=cfg.mask_token_id, n_blocks=n_blocks, first_anchor=16
            )
            attn_mask = build_multi_anchor_attention_mask(S, anchors, B_blk, device, sliding_window=cfg.sliding_window)
            for b in tap_bufs.values():
                b.clear()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                glimmer.model(input_ids=ids, use_cache=False)
                taps_cat = torch.cat([tap_bufs[tid][0] for tid in cfg.target_layer_ids], dim=-1)
                blk_emb = emb_w(packed_in)
                h_t = teacher_df(blk_emb, taps_cat, attention_mask=attn_mask, q_positions=q_pos, conv_block_size=B_blk)
                h_s = drafter(blk_emb, taps_cat, attention_mask=attn_mask, q_positions=q_pos, conv_block_size=B_blk)
                h_t_d = h_t.view(B, len(anchors), B_blk, -1)[:, :, 1:, :].reshape(B * len(anchors), B_blk - 1, -1)
                h_s_d = h_s.view(B, len(anchors), B_blk, -1)[:, :, 1:, :].reshape(B * len(anchors), B_blk - 1, -1)
                lg_t = teacher_df.compute_logits(h_t_d, glimmer.lm_head)
                lg_s = drafter.compute_logits(h_s_d, glimmer.lm_head)
                kl_df = float(block_diffusion_kl_loss(lg_s, lg_t).item())
                fcos = float(F.cosine_similarity(h_s_d.float(), h_t_d.float(), dim=-1).mean().item())
                m_df = (lg_s.argmax(dim=-1) == lg_t.argmax(dim=-1)).float()
                p1 = float(m_df[:, 0].mean().item())
                pm = float(m_df.mean().item())
            per_dom[dom] = {"kl_df": round(kl_df, 4), "fcos": round(fcos, 4), "match_p1": round(p1, 4), "match_all": round(pm, 4)}
            kl_all.append(kl_df)
            pos1_all.append(p1)
            mean_all.append(pm)
            fcos_all.append(fcos)
    finally:
        if was_training:
            drafter.train()

    return {
        "val_kl_df": round(sum(kl_all) / max(1, len(kl_all)), 4),
        "val_fcos": round(sum(fcos_all) / max(1, len(fcos_all)), 4),
        "val_match_df_pos1": round(sum(pos1_all) / max(1, len(pos1_all)), 4),
        "val_match_df_mean": round(sum(mean_all) / max(1, len(mean_all)), 4),
        "per_domain": per_dom,
    }


def train_option_b(
    *,
    model_dir: str,
    dflash2_safetensors: str,
    out_dir: Path,
    stage1_steps: int = 400,
    stage2_steps: int = 3000,
    b_micro: int = 4,
    grad_accum: int = 4,
    n_blocks: int = 16,
    seq_len: int = 512,
    monarch_branches: int = 2,
    monarch_low_rank: int = 768,
    calib_batches: int = 8,
    unfreeze_non_mlp: bool = True,
    freeze_selector: bool = True,
    anchor_l2_weight: float = 0.01,
    val_every: int = 250,
    diverse_data: bool = True,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
) -> dict[str, Any]:
    """Train Option B (`MonarchMLPDFlash2`) with dual-teacher distillation, L2 non-MLP anchor & live OOD monitoring."""
    from transformers import AutoTokenizer

    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    glimmer, _ = load_glimmer_text_only_from_pretrained(model_dir, dtype=torch.bfloat16, device=device)
    glimmer.eval()
    for p in glimmer.parameters():
        p.requires_grad_(False)

    # Load frozen DenseDFlash2 teacher (`4.32x` HBM cut!) for Stage 1 & Stage 2 hidden+logit distillation
    teacher_df, teacher_meta, _ = load_dflash2_baseline(
        dflash2_safetensors, device=device, dtype=torch.bfloat16, quant_mode="bf16"
    )
    teacher_df.cfg.output_multiplier = float(output_multiplier)
    teacher_df.cfg.final_logit_softcapping = float(final_logit_softcapping)
    teacher_df.eval()
    for p in teacher_df.parameters():
        p.requires_grad_(False)
    print(f"[Option B] Loaded DenseDFlash2 teacher: {json.dumps(teacher_meta)}")

    cfg = MonarchMLPDFlash2Config(
        monarch_branches=monarch_branches,
        monarch_low_rank=monarch_low_rank,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
    )
    drafter = MonarchMLPDFlash2(cfg).to(device=device, dtype=torch.bfloat16)
    load_info = drafter.load_pretrained_dflash2_non_mlp(dflash2_safetensors)
    print(f"[Option B] Loaded pretrained non-MLP v1.5 DFlash2 weights: {json.dumps(load_info)}")
    print(f"[Option B] Footprint: {json.dumps(drafter.footprint_mib())}")

    tap_bufs: dict[int, list[torch.Tensor]] = {tid: [] for tid in cfg.target_layer_ids}
    hooks = [
        glimmer.model.layers[tid].register_forward_hook(
            lambda _m, _i, o, t=tid: tap_bufs[t].append((o[0] if isinstance(o, tuple) else o).detach())
        )
        for tid in cfg.target_layer_ids
    ]

    stream = stream_dflash2_diverse(tok, seq_len=seq_len) if diverse_data else stream_mixed_50_50(tok, seq_len=seq_len)
    val_sets = _build_ood_val_batches(tok, seq_len=seq_len, n_per_domain=4) if val_every > 0 else {}
    emb_w = glimmer.model.embed_tokens
    B_blk = cfg.block_size
    t0 = time.perf_counter()

    try:
        # --- Stage 1: Multi-batch wide-domain top-neuron warm-start + relative MSE & cosine distillation ---
        if stage1_steps > 0:
            print(
                f"[Option B Stage 1] Multi-anchor Monarch-6656 (b={monarch_branches}, r={monarch_low_rank}) "
                f"MLP distill ({stage1_steps} steps/layer, calib_batches={calib_batches}, n_blocks={n_blocks})..."
            )
            for p in drafter.parameters():
                p.requires_grad_(False)
            for lyr_idx, lyr in enumerate(drafter.layers):
                t_mlp = teacher_df.layers[lyr_idx].mlp
                wg, wu, wd = t_mlp.gate_proj.weight, t_mlp.up_proj.weight, t_mlp.down_proj.weight

                # Wide multi-batch calibration for top-r SwiGLU neuron selection across all domains
                if monarch_low_rank > 0:
                    calib_xs: list[torch.Tensor] = []
                    for ci in range(max(1, calib_batches)):
                        c_ids = torch.tensor([next(stream)[:seq_len] for _ in range(b_micro)], device=device, dtype=torch.long)
                        c_anc, c_pin, c_qpos, _, _ = build_multi_anchor_batch(
                            c_ids, block_size=B_blk, mask_token_id=cfg.mask_token_id, n_blocks=n_blocks, first_anchor=16 + (ci % 16)
                        )
                        c_mask = build_multi_anchor_attention_mask(seq_len, c_anc, B_blk, device, sliding_window=cfg.sliding_window)
                        for b in tap_bufs.values():
                            b.clear()
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            glimmer.model(input_ids=c_ids, use_cache=False)
                            c_taps = torch.cat([tap_bufs[tid][0] for tid in cfg.target_layer_ids], dim=-1)
                            c_th = drafter.hidden_norm(drafter.fc(c_taps))
                            c_h = emb_w(c_pin)
                            c_cq = drafter.rope_cos[c_qpos]
                            c_sq = drafter.rope_sin[c_qpos]
                            c_ck = torch.cat([drafter.rope_cos[:seq_len], c_cq], dim=0)
                            c_sk = torch.cat([drafter.rope_sin[:seq_len], c_sq], dim=0)
                            for prev_l in teacher_df.layers[:lyr_idx]:
                                c_h = prev_l(c_h, c_th, c_cq, c_sq, c_ck, c_sk, attention_mask=c_mask, conv_block_size=B_blk)
                            c_ha, c_adyn = lyr.attention_conv.prepare(lyr.input_layernorm(c_h), conv_block_size=B_blk)
                            c_h = c_h + lyr.attention_conv.finish(
                                lyr.self_attn(c_ha, c_th, c_cq, c_sq, c_ck, c_sk, attention_mask=c_mask), c_adyn, conv_block_size=B_blk
                            )
                            c_xmlp, _ = lyr.mlp_conv.prepare(lyr.post_attention_layernorm(c_h), conv_block_size=B_blk)
                            flat_x = c_xmlp.reshape(-1, c_xmlp.shape[-1])
                            stride = max(1, flat_x.shape[0] // 512)
                            calib_xs.append(flat_x[::stride][:512].detach())
                    efrac = lyr.mlp.init_low_rank_from_swiglu(wg, wu, wd, x_calib=torch.cat(calib_xs, dim=0))
                    print(
                        f"  [Stage1 L{lyr_idx}] Warm-started top-{monarch_low_rank} SwiGLU neurons "
                        f"across {len(calib_xs)} diverse batches (energy_frac={efrac:.3f})"
                    )
                    del calib_xs

                for p in lyr.mlp.parameters():
                    p.requires_grad_(True)
                opt1 = torch.optim.AdamW(lyr.mlp.parameters(), lr=2e-3, weight_decay=0.0)
                sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=stage1_steps, eta_min=2e-4)
                for st in range(1, stage1_steps + 1):
                    ids = torch.tensor([next(stream)[:seq_len] for _ in range(b_micro)], device=device, dtype=torch.long)
                    first_anc = 16 + ((st * 7) % 16)
                    anchors, packed_in, q_pos, _, _ = build_multi_anchor_batch(
                        ids, block_size=B_blk, mask_token_id=cfg.mask_token_id, n_blocks=n_blocks, first_anchor=first_anc
                    )
                    attn_mask = build_multi_anchor_attention_mask(seq_len, anchors, B_blk, device, sliding_window=cfg.sliding_window)
                    for b in tap_bufs.values():
                        b.clear()
                    use_student_prefix = st > (stage1_steps // 2)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        glimmer.model(input_ids=ids, use_cache=False)
                        taps_cat = torch.cat([tap_bufs[tid][0] for tid in cfg.target_layer_ids], dim=-1)
                        th = drafter.hidden_norm(drafter.fc(taps_cat))
                        h = emb_w(packed_in)
                        cos_q = drafter.rope_cos[q_pos]
                        sin_q = drafter.rope_sin[q_pos]
                        cos_k = torch.cat([drafter.rope_cos[:seq_len], cos_q], dim=0)
                        sin_k = torch.cat([drafter.rope_sin[:seq_len], sin_q], dim=0)
                        prefix_layers = drafter.layers[:lyr_idx] if use_student_prefix else teacher_df.layers[:lyr_idx]
                        for prev_l in prefix_layers:
                            h = prev_l(h, th, cos_q, sin_q, cos_k, sin_k, attention_mask=attn_mask, conv_block_size=B_blk)
                        h_a, a_dyn = lyr.attention_conv.prepare(lyr.input_layernorm(h), conv_block_size=B_blk)
                        h = h + lyr.attention_conv.finish(
                            lyr.self_attn(h_a, th, cos_q, sin_q, cos_k, sin_k, attention_mask=attn_mask), a_dyn, conv_block_size=B_blk
                        )
                        x_mlp, _ = lyr.mlp_conv.prepare(lyr.post_attention_layernorm(h), conv_block_size=B_blk)
                        y_teacher = _teacher_swiglu(x_mlp, wg, wu, wd)

                    opt1.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        y_student = lyr.mlp(x_mlp)
                        rel_mse, cos_l = _relative_mse_and_cos_loss(y_student, y_teacher)
                        loss = rel_mse + 0.25 * cos_l
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lyr.mlp.parameters(), 1.0)
                    opt1.step()
                    sched1.step()
                    if st == 1 or st % 100 == 0 or st == stage1_steps:
                        print(f"  [Stage1 L{lyr_idx}] st={st:4d}/{stage1_steps} rel_mse={rel_mse.item():.4f} cos={1.0 - cos_l.item():.4f}")
                for p in lyr.mlp.parameters():
                    p.requires_grad_(False)
                torch.cuda.empty_cache()

        # --- Stage 2: Dual-teacher multi-layer + final-hidden + logit distillation with L2 non-MLP anchor ---
        params_s2: list[dict[str, Any]] = []
        mlp_params = [p for n, p in drafter.named_parameters() if ".mlp." in n]
        for p in mlp_params:
            p.requires_grad_(True)
        params_s2.append({"params": mlp_params, "lr": 4e-4})

        other_named: list[tuple[str, nn.Parameter]] = []
        non_mlp_anchor: dict[str, torch.Tensor] = {}
        unfreeze_step = stage2_steps // 3 if unfreeze_non_mlp else stage2_steps + 1
        if unfreeze_non_mlp:
            other_named = [
                (n, p)
                for n, p in drafter.named_parameters()
                if ".mlp." not in n and (not freeze_selector or not n.startswith("candidate_selector."))
            ]
            # Keep non-MLP frozen for first 33% of Stage 2, then gently unfreeze with L2 anchor to pretrained weights
            for n, p in other_named:
                p.requires_grad_(False)
                non_mlp_anchor[n] = p.detach().clone()
            if other_named:
                params_s2.append({"params": [p for _, p in other_named], "lr": 1e-5})

        opt2 = torch.optim.AdamW(params_s2, weight_decay=0.01, betas=(0.9, 0.95))
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, stage2_steps), eta_min=1e-5)
        last_metrics: dict[str, float] = {}
        val_history: list[dict[str, Any]] = []
        best_val_kl = float("inf")
        best_save_path = out_dir / f"glimmer30b_monarch_mlp_dflash2_b{monarch_branches}_r{monarch_low_rank}_best.pt"
        eff_draft_toks_per_step = b_micro * grad_accum * n_blocks * (B_blk - 1)
        print(
            f"[Option B Stage 2] Dual-teacher distill (v4): {stage2_steps} opt-steps x {eff_draft_toks_per_step} masked draft toks/step "
            f"= {stage2_steps * eff_draft_toks_per_step / 1e6:.2f}M masked tokens "
            f"(freeze_selector={freeze_selector}, unfreeze_non_mlp_at={unfreeze_step}, anchor_l2={anchor_l2_weight})..."
        )

        # Initial OOD validation baseline before Stage 2 updates
        if val_sets:
            v0 = _eval_option_b_ood(drafter, teacher_df, glimmer, tap_bufs, val_sets, n_blocks=n_blocks, device=device)
            v0["step"] = 0
            val_history.append(v0)
            best_val_kl = v0["val_kl_df"]
            print(f"[Option B OOD Val] st=   0/{stage2_steps} {json.dumps(v0)}")

        for st in range(1, stage2_steps + 1):
            if unfreeze_non_mlp and st == unfreeze_step and other_named:
                for _, p in other_named:
                    p.requires_grad_(True)
                print(f"[Option B Stage 2] Unfroze {len(other_named)} non-MLP tensors at st={st} (lr=1e-5, anchor_l2={anchor_l2_weight})")

            opt2.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                ids = torch.tensor([next(stream)[:seq_len] for _ in range(b_micro)], device=device, dtype=torch.long)
                first_anc = 16 + ((st * 11) % 16)
                anchors, packed_in, q_pos, anc_ids, tgt_draft_ids = build_multi_anchor_batch(
                    ids, block_size=B_blk, mask_token_id=cfg.mask_token_id, n_blocks=n_blocks, first_anchor=first_anc
                )
                attn_mask = build_multi_anchor_attention_mask(seq_len, anchors, B_blk, device, sliding_window=cfg.sliding_window)
                for b in tap_bufs.values():
                    b.clear()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_t = glimmer.model(input_ids=ids, use_cache=False)
                    taps_cat = torch.cat([tap_bufs[tid][0] for tid in cfg.target_layer_ids], dim=-1)
                    h_list = [out_t.last_hidden_state[:, a : a + B_blk - 1, :] for a in anchors]
                    h_draft_tgt = torch.stack(h_list, dim=1)  # [B, M, blk-1, D]
                    teacher_lg = glimmer_apply_logit_postproc(glimmer.lm_head(h_draft_tgt).float(), glimmer.config)
                    blk_emb = emb_w(packed_in)
                    h_df_all, h_df_layers = teacher_df(
                        noise_embedding=blk_emb,
                        target_hidden=taps_cat,
                        attention_mask=attn_mask,
                        q_positions=q_pos,
                        conv_block_size=B_blk,
                        return_layer_hiddens=True,
                    )
                    h_df_draft = h_df_all.view(b_micro, len(anchors), B_blk, -1)[:, :, 1:, :]
                    df_teacher_lg = teacher_df.compute_logits(h_df_draft, glimmer.lm_head)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, last_metrics = compute_option_b_multi_step_loss(
                        drafter,
                        ctx_taps_cat=taps_cat,
                        packed_block_emb=blk_emb,
                        q_positions=q_pos,
                        attn_mask=attn_mask,
                        anchor_ids=anc_ids,
                        target_draft_ids=tgt_draft_ids,
                        teacher_draft_logits=teacher_lg,
                        output_head=glimmer.lm_head,
                        dflash2_teacher_logits=df_teacher_lg,
                        dflash2_teacher_hiddens=h_df_layers,
                        dflash2_teacher_final_hidden=h_df_draft,
                        selector_weight=0.0 if freeze_selector else 0.15,
                    )
                    if unfreeze_non_mlp and st >= unfreeze_step and anchor_l2_weight > 0.0 and non_mlp_anchor:
                        anc_pen = torch.stack(
                            [(p.float() - non_mlp_anchor[n].float()).pow(2).mean() for n, p in other_named]
                        ).mean()
                        loss = loss + anchor_l2_weight * anc_pen
                (loss / grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt2.step()
            sched2.step()
            if st == 1 or st % 100 == 0 or st == stage2_steps:
                el = (time.perf_counter() - t0) / 60.0
                print(f"[Option B Stage 2] st={st:4d}/{stage2_steps} ({el:.1f}m) {json.dumps(last_metrics)}")
            if val_sets and val_every > 0 and (st % val_every == 0 or st == stage2_steps):
                vr = _eval_option_b_ood(drafter, teacher_df, glimmer, tap_bufs, val_sets, n_blocks=n_blocks, device=device)
                vr["step"] = st
                val_history.append(vr)
                is_best = vr["val_kl_df"] < best_val_kl
                print(f"[Option B OOD Val] st={st:4d}/{stage2_steps} {'*BEST*' if is_best else ''} {json.dumps(vr)}")
                if is_best:
                    best_val_kl = vr["val_kl_df"]
                    torch.save(
                        {
                            "arch": "monarch_mlp_dflash2",
                            "config": cfg.__dict__,
                            "footprint_mib": drafter.footprint_mib(),
                            "best_ood_val": vr,
                            "state_dict": {k: v.detach().to(torch.bfloat16).cpu() for k, v in drafter.state_dict().items()},
                        },
                        best_save_path,
                    )

        save_path = out_dir / f"glimmer30b_monarch_mlp_dflash2_b{monarch_branches}_r{monarch_low_rank}.pt"
        torch.save(
            {
                "arch": "monarch_mlp_dflash2",
                "config": cfg.__dict__,
                "footprint_mib": drafter.footprint_mib(),
                "val_history": val_history,
                "state_dict": {k: v.detach().to(torch.bfloat16).cpu() for k, v in drafter.state_dict().items()},
            },
            save_path,
        )
        return {
            "checkpoint": str(save_path),
            "best_checkpoint": str(best_save_path) if best_save_path.exists() else str(save_path),
            "best_val_kl_df": round(best_val_kl, 4) if best_val_kl < float("inf") else None,
            "footprint_mib": drafter.footprint_mib(),
            "last_metrics": last_metrics,
            "val_history": val_history,
        }
    finally:
        for h in hooks:
            h.remove()


def train_option_a(
    *,
    model_dir: str,
    out_dir: Path,
    dflash2_safetensors: str = "",
    steps: int = 3000,
    b_micro: int = 4,
    grad_accum: int = 4,
    n_blocks: int = 16,
    seq_len: int = 512,
    num_layers: int = 5,
    ternary: bool = True,
    monarch_branches: int = 2,
    monarch_low_rank: int = 0,
    head_quant: str = "q8_0",
    v_short: int = 16384,
    diverse_data: bool = True,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
) -> dict[str, Any]:
    """Train Option A (`L2MonarchDFlash2`, < 72 MiB RTX 4090 L2) with DenseDFlash2 teacher distillation."""
    from transformers import AutoTokenizer

    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    short_json = out_dir / "short_ids.json"
    if short_json.exists():
        sj = json.loads(short_json.read_text(encoding="utf-8"))
        short_ids_list = sj["short_ids"]
        v_short = len(short_ids_list)
    else:
        short_ids_list, cov = build_shortlist(tok, v_short=v_short)
        short_json.write_text(json.dumps({"v_short": v_short, "coverage": round(cov, 4), "short_ids": short_ids_list}), encoding="utf-8")
    short_ids = torch.tensor(short_ids_list, device=device, dtype=torch.long)

    glimmer, _ = load_glimmer_text_only_from_pretrained(model_dir, dtype=torch.bfloat16, device=device)
    glimmer.eval()
    for p in glimmer.parameters():
        p.requires_grad_(False)

    teacher_df: DenseDFlash2 | None = None
    if dflash2_safetensors:
        teacher_df, teacher_meta, _ = load_dflash2_baseline(
            dflash2_safetensors, device=device, dtype=torch.bfloat16, quant_mode="bf16"
        )
        teacher_df.cfg.output_multiplier = float(output_multiplier)
        teacher_df.cfg.final_logit_softcapping = float(final_logit_softcapping)
        teacher_df.eval()
        for p in teacher_df.parameters():
            p.requires_grad_(False)
        print(f"[Option A] Loaded DenseDFlash2 teacher for distillation: {json.dumps(teacher_meta)}")

    lm_head_short_w = glimmer.lm_head.weight.index_select(0, short_ids).detach()
    vocab_to_short = torch.full((int(glimmer.config.vocab_size),), -1, device=device, dtype=torch.long)
    vocab_to_short[short_ids] = torch.arange(v_short, device=device, dtype=torch.long)

    cfg = L2MonarchDFlash2Config(
        d_slow=int(glimmer.config.hidden_size),
        num_hidden_layers=num_layers,
        v_short=v_short,
        monarch_branches=monarch_branches,
        monarch_low_rank=monarch_low_rank,
        ternary=ternary,
        head_quant=head_quant,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
    )
    drafter = L2MonarchDFlash2(cfg).to(device=device)
    drafter.init_from_lm_head_svd(lm_head_short_w)
    if teacher_df is not None:
        drafter.init_taps_from_dflash2_fc(teacher_df.fc.weight)
        print("[Option A] SVD-warm-started 5-tap context fusion from DenseDFlash2.fc.weight!")
    print(f"[Option A] Footprint: {json.dumps(drafter.footprint_mib())}")
    assert drafter.footprint_mib()["fits_4090_72mib_l2"], f"Option A exceeded 72 MiB RTX 4090 L2 budget: {drafter.footprint_mib()}"

    tap_bufs: dict[int, list[torch.Tensor]] = {tid: [] for tid in cfg.target_layer_ids}
    hooks = [
        glimmer.model.layers[tid].register_forward_hook(
            lambda _m, _i, o, t=tid: tap_bufs[t].append((o[0] if isinstance(o, tuple) else o).detach())
        )
        for tid in cfg.target_layer_ids
    ]

    # Slightly higher weight decay on out_proj keeps fused head well-conditioned for quantization
    base_lr = 6e-4 if ternary else 4e-4
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in drafter.named_parameters() if not n.startswith("out_proj.")], "lr": base_lr, "weight_decay": 0.01},
            {"params": [p for n, p in drafter.named_parameters() if n.startswith("out_proj.")], "lr": base_lr, "weight_decay": 0.03},
        ],
        betas=(0.9, 0.95),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: max(0.05, s / 100.0) if s < 100 else 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (s - 100) / max(1, steps - 100))),
    )
    stream = stream_dflash2_diverse(tok, seq_len=seq_len) if diverse_data else stream_mixed_50_50(tok, seq_len=seq_len)
    emb_w = glimmer.model.embed_tokens
    B_blk = cfg.block_size
    eff_draft_toks = b_micro * grad_accum * n_blocks * (B_blk - 1)
    print(f"[Option A] {steps} opt-steps x {eff_draft_toks} masked draft toks/step = {steps * eff_draft_toks / 1e6:.2f}M masked tokens...")
    last_metrics: dict[str, float] = {}
    t0 = time.perf_counter()

    try:
        for st in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                ids = torch.tensor([next(stream)[:seq_len] for _ in range(b_micro)], device=device, dtype=torch.long)
                first_anc = 16 + ((st * 13) % 16)
                anchors, packed_in, q_pos, anc_ids, tgt_draft_ids = build_multi_anchor_batch(
                    ids, block_size=B_blk, mask_token_id=cfg.mask_token_id, n_blocks=n_blocks, first_anchor=first_anc
                )
                attn_mask = build_multi_anchor_attention_mask(seq_len, anchors, B_blk, device, sliding_window=cfg.sliding_window)
                for b in tap_bufs.values():
                    b.clear()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_t = glimmer.model(input_ids=ids, use_cache=False)
                    ctx_taps = [tap_bufs[tid][0] for tid in cfg.target_layer_ids]
                    h_list = [out_t.last_hidden_state[:, a : a + B_blk - 1, :] for a in anchors]
                    h_draft_tgt = torch.stack(h_list, dim=1)
                    teacher_short_lg = glimmer_apply_logit_postproc(
                        F.linear(h_draft_tgt, lm_head_short_w).float(), glimmer.config
                    )
                    blk_emb = emb_w(packed_in)
                    df_short_lg: torch.Tensor | None = None
                    df_final_h: torch.Tensor | None = None
                    if teacher_df is not None:
                        taps_cat = torch.cat(ctx_taps, dim=-1)
                        h_df_all = teacher_df(
                            noise_embedding=blk_emb,
                            target_hidden=taps_cat,
                            attention_mask=attn_mask,
                            q_positions=q_pos,
                            conv_block_size=B_blk,
                        )
                        df_final_h = h_df_all.view(b_micro, len(anchors), B_blk, -1)[:, :, 1:, :]
                        raw_df_lg = F.linear(df_final_h, lm_head_short_w.to(dtype=df_final_h.dtype)).float() * float(output_multiplier)
                        df_short_lg = (
                            torch.tanh(raw_df_lg / final_logit_softcapping) * final_logit_softcapping
                            if final_logit_softcapping > 0.0
                            else raw_df_lg
                        )

                anchor_short = vocab_to_short[anc_ids].clamp(min=0)
                tgt_short = vocab_to_short[tgt_draft_ids]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, last_metrics = compute_option_a_multi_step_loss(
                        drafter,
                        ctx_taps=ctx_taps,
                        packed_block_emb_slow=blk_emb,
                        q_positions=q_pos,
                        attn_mask=attn_mask,
                        anchor_short_ids=anchor_short,
                        target_draft_short_ids=tgt_short,
                        teacher_short_logits=teacher_short_lg,
                        lm_head_short_w=lm_head_short_w,
                        dflash2_teacher_short_logits=df_short_lg,
                        dflash2_teacher_final_hidden=df_final_h,
                    )
                (loss / grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            sched.step()
            if st == 1 or st % 250 == 0 or st == steps:
                el = (time.perf_counter() - t0) / 60.0
                print(f"[Option A] st={st:4d}/{steps} ({el:.1f}m) {json.dumps(last_metrics)}")

        fuse_err = drafter.fuse_export_head(lm_head_short_w)
        tag = "bitmonarch_dflash2" if ternary else "l2_monarch_dflash2"
        save_path = out_dir / f"glimmer30b_{tag}_{num_layers}L_b{monarch_branches}_{head_quant}.pt"
        sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in drafter.state_dict().items() if not k.startswith("out_proj.")}
        torch.save(
            {
                "arch": tag,
                "config": cfg.__dict__,
                "short_ids": short_ids_list,
                "head_fusion_max_err": round(fuse_err, 6),
                "footprint_mib": drafter.footprint_mib(),
                "state_dict": sd,
            },
            save_path,
        )
        return {"checkpoint": str(save_path), "footprint_mib": drafter.footprint_mib(), "head_fusion_max_err": round(fuse_err, 6), "last_metrics": last_metrics}
    finally:
        for h in hooks:
            h.remove()


def run_dflash2_selftest() -> dict[str, Any]:
    """Verify Option B & Option A footprints, 66/66 keys, AND exact multi-anchor vs single-block parity!"""
    with torch.device("meta"):
        opt_b_full = MonarchMLPDFlash2(MonarchMLPDFlash2Config())
    fp_b = opt_b_full.footprint_mib()
    b_keys = set(opt_b_full.state_dict().keys())
    expected_non_mlp = {
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook.weight",
        "candidate_selector.successor_codebook.weight",
    }
    for i in range(5):
        expected_non_mlp.update({
            f"layers.{i}.input_layernorm.weight",
            f"layers.{i}.post_attention_layernorm.weight",
            f"layers.{i}.self_attn.q_proj.weight",
            f"layers.{i}.self_attn.k_proj.weight",
            f"layers.{i}.self_attn.v_proj.weight",
            f"layers.{i}.self_attn.o_proj.weight",
            f"layers.{i}.self_attn.q_norm.weight",
            f"layers.{i}.self_attn.k_norm.weight",
            f"layers.{i}.attention_conv.base_kernel",
            f"layers.{i}.attention_conv.kernel_projection.weight",
            f"layers.{i}.mlp_conv.base_kernel",
            f"layers.{i}.mlp_conv.kernel_projection.weight",
        })
    missing_non_mlp = sorted(expected_non_mlp - b_keys)
    assert not missing_non_mlp, f"Option B missing pretrained DFlash2 keys: {missing_non_mlp}"
    assert abs(fp_b["mlp_f16_mib"] - 21.33) < 0.2, f"Unexpected Option B MLP size: {fp_b}"
    del opt_b_full

    with torch.device("meta"):
        opt_b_v3 = MonarchMLPDFlash2(MonarchMLPDFlash2Config(monarch_branches=2, monarch_low_rank=512))
    fp_b_v3 = opt_b_v3.footprint_mib()
    assert fp_b_v3["total_q4_0_est_mib"] < 500.0, f"Option B v3 exceeded 500 MiB Q4_0: {fp_b_v3}"
    del opt_b_v3

    with torch.device("meta"):
        opt_a_q4 = L2MonarchDFlash2(L2MonarchDFlash2Config(num_hidden_layers=4, monarch_branches=2, ternary=False, head_quant="q4_0"))
    fp_a_q4 = opt_a_q4.footprint_mib()
    assert fp_a_q4["fits_4090_72mib_l2"], f"Option A1 (4L Q4 b=2) exceeded 72 MiB L2: {fp_a_q4}"
    del opt_a_q4

    with torch.device("meta"):
        opt_a_ter = L2MonarchDFlash2(L2MonarchDFlash2Config(num_hidden_layers=5, monarch_branches=2, ternary=True, head_quant="q8_0"))
    fp_a_ter = opt_a_ter.footprint_mib()
    assert fp_a_ter["fits_4090_72mib_l2"], f"Option A2 (5L ternary b=2 + Q8_0 head) exceeded 72 MiB L2: {fp_a_ter}"
    del opt_a_ter

    # Exact parity check: multi-anchor packed forward MUST equal per-block independent forward (with b=2, r=32)!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    tiny_b = MonarchMLPDFlash2(
        MonarchMLPDFlash2Config(
            hidden_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, vocab_size=256, block_size=8, mask_token_id=255,
            target_layer_ids=(0, 1), conv_group_size=16, selector_rank=32, selector_top_k=8,
            monarch_branches=2, monarch_low_rank=32, max_rope=256,
        )
    ).to(dev).eval()
    # Test top-neuron low-rank warm-start (with realistic transformer weight scale)
    efrac = tiny_b.layers[0].mlp.init_low_rank_from_swiglu(
        torch.randn(128, 128, device=dev) * 0.05,
        torch.randn(128, 128, device=dev) * 0.05,
        torch.randn(128, 128, device=dev) * 0.05,
        x_calib=torch.randn(16, 128, device=dev),
    )
    assert 0.0 < efrac <= 1.0, f"Unexpected top-neuron energy fraction: {efrac}"

    ids = torch.randint(0, 250, (2, 48), device=dev)
    anchors, packed_in, q_pos, anc_ids, tgt_draft_ids = build_multi_anchor_batch(
        ids, block_size=8, mask_token_id=255, n_blocks=4, first_anchor=8
    )
    attn_mask = build_multi_anchor_attention_mask(48, anchors, 8, dev)
    taps = torch.randn(2, 48, 256, device=dev)
    emb_tbl = nn.Embedding(256, 128).to(dev)
    with torch.no_grad():
        h_packed = tiny_b(
            noise_embedding=emb_tbl(packed_in),
            target_hidden=taps,
            attention_mask=attn_mask,
            q_positions=q_pos,
            conv_block_size=8,
        ).view(2, len(anchors), 8, 128)
        max_parity_err = 0.0
        for m, a in enumerate(anchors):
            blk_m = packed_in.view(2, len(anchors), 8)[:, m, :]
            h_single = tiny_b(noise_embedding=emb_tbl(blk_m), target_hidden=taps[:, :a, :], start_pos=a)
            max_parity_err = max(max_parity_err, float((h_packed[:, m] - h_single).abs().max().item()))
    assert max_parity_err < 1e-4, f"Multi-anchor vs single-block parity error too large: {max_parity_err}"

    # Dual-teacher forward + backward multi-anchor step for Option B & Option A
    tiny_teacher = DenseDFlash2(
        MonarchMLPDFlash2Config(
            hidden_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, vocab_size=256, block_size=8, mask_token_id=255,
            target_layer_ids=(0, 1), conv_group_size=16, selector_rank=32, selector_top_k=8, max_rope=256,
        ),
        intermediate_size=256,
    ).to(dev).eval()
    head_b = nn.Linear(128, 256, bias=False).to(dev)
    with torch.no_grad():
        ht_all, ht_layers = tiny_teacher(
            noise_embedding=emb_tbl(packed_in),
            target_hidden=taps,
            attention_mask=attn_mask,
            q_positions=q_pos,
            conv_block_size=8,
            return_layer_hiddens=True,
        )
        ht_draft = ht_all.view(2, len(anchors), 8, 128)[:, :, 1:, :]
        ht_lg = tiny_teacher.compute_logits(ht_draft, head_b)

    tiny_b.train()
    loss_b, mb = compute_option_b_multi_step_loss(
        tiny_b,
        ctx_taps_cat=taps,
        packed_block_emb=emb_tbl(packed_in),
        q_positions=q_pos,
        attn_mask=attn_mask,
        anchor_ids=anc_ids,
        target_draft_ids=tgt_draft_ids,
        teacher_draft_logits=torch.randn(2, len(anchors), 7, 256, device=dev),
        output_head=head_b,
        dflash2_teacher_logits=ht_lg,
        dflash2_teacher_hiddens=ht_layers,
        dflash2_teacher_final_hidden=ht_draft,
    )
    loss_b.backward()
    assert torch.isfinite(loss_b)

    tiny_a = L2MonarchDFlash2(
        L2MonarchDFlash2Config(
            d_slow=128, d_f=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, tap_rank=32, v_short=128, block_size=8, mask_token_id=255,
            target_layer_ids=(0, 1), conv_group_size=16, selector_rank=32, selector_top_k=8,
            monarch_branches=2, ternary=True, head_quant="q8_0", max_rope=256,
        )
    ).to(dev)
    lm_s = torch.randn(128, 128, device=dev)
    tiny_a.init_from_lm_head_svd(lm_s)
    tiny_a.init_taps_from_dflash2_fc(tiny_teacher.fc.weight)
    fuse_err = tiny_a.fuse_export_head(lm_s)
    assert fuse_err < 1e-4
    loss_a, ma = compute_option_a_multi_step_loss(
        tiny_a,
        ctx_taps=[torch.randn(2, 48, 128, device=dev), torch.randn(2, 48, 128, device=dev)],
        packed_block_emb_slow=emb_tbl(packed_in),
        q_positions=q_pos,
        attn_mask=attn_mask,
        anchor_short_ids=anc_ids.clamp(0, 127),
        target_draft_short_ids=tgt_draft_ids.clamp(0, 127),
        teacher_short_logits=torch.randn(2, len(anchors), 7, 128, device=dev),
        lm_head_short_w=lm_s,
        dflash2_teacher_short_logits=F.linear(ht_draft, lm_s),
        dflash2_teacher_final_hidden=ht_draft,
    )
    loss_a.backward()
    assert torch.isfinite(loss_a)

    res = {
        "status": "PASS",
        "option_b_footprint_mib": fp_b,
        "option_b_v3_b2_r512_footprint_mib": fp_b_v3,
        "option_b_non_mlp_keys_verified": len(expected_non_mlp),
        "option_a_4L_q4_footprint_mib": fp_a_q4,
        "option_a_5L_ternary_footprint_mib": fp_a_ter,
        "multi_anchor_vs_single_block_parity_err": round(max_parity_err, 7),
        "option_a_head_fusion_err": round(fuse_err, 6),
        "tiny_option_b_step": mb,
        "tiny_option_a_step": ma,
    }
    print(f"[monarch-dflash2 selftest] PASS: {json.dumps(res, indent=2)}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-anchor DFlash 2 MLP-pruning trainer & baseline verifier")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--verify-baseline", action="store_true")
    ap.add_argument("--dflash2-dir", type=str, default="", help="Path to meta-models/Muse-Glimmer-1.5-30B-assistant dir")
    ap.add_argument("--min-expected-acc", type=float, default=1.5)
    ap.add_argument("--option", type=str, choices=["a", "b"], default="b")
    ap.add_argument("--model-dir", type=str, default="")
    ap.add_argument("--dflash2-safetensors", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="checkpoints")
    ap.add_argument("--stage1-steps", type=int, default=400)
    ap.add_argument("--stage2-steps", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--b-micro", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--n-blocks", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--monarch-branches", type=int, default=0, help="0 = pure drop-in pruned SwiGLU (default)")
    ap.add_argument("--mlp-width", "--monarch-low-rank", dest="monarch_low_rank", type=int, default=-1, help="Pruned SwiGLU intermediate_size (-1 defaults to 768)")
    ap.add_argument("--calib-batches", type=int, default=8)
    ap.add_argument("--anchor-l2", type=float, default=0.01)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--freeze-non-mlp", action="store_true")
    ap.add_argument("--unfreeze-selector", action="store_true")
    ap.add_argument("--no-diverse-data", action="store_true")
    ap.add_argument("--num-layers", type=int, default=5)
    ap.add_argument("--ternary", action="store_true")
    ap.add_argument("--head-quant", type=str, choices=["q4_0", "q8_0"], default="q8_0")
    ap.add_argument("--v-short", type=int, default=16384)
    ap.add_argument("--output-multiplier", type=float, default=1.0)
    ap.add_argument("--softcap", type=float, default=0.0)
    args = ap.parse_args()

    if args.selftest:
        run_dflash2_selftest()
        return
    if args.verify_baseline:
        if not args.model_dir or not args.dflash2_dir:
            raise SystemExit("--model-dir and --dflash2-dir are required for --verify-baseline.")
        verify_baseline_acceptance(
            model_dir=args.model_dir, dflash2_dir=args.dflash2_dir, min_expected_acc=args.min_expected_acc
        )
        return
    if not args.model_dir:
        raise SystemExit("--model-dir is required for training.")
    out_dir = Path(args.out_dir)
    if args.option == "b":
        if not args.dflash2_safetensors:
            raise SystemExit("--dflash2-safetensors is required for Option B.")
        lr_val = 768 if args.monarch_low_rank < 0 else args.monarch_low_rank
        res = train_option_b(
            model_dir=args.model_dir,
            dflash2_safetensors=args.dflash2_safetensors,
            out_dir=out_dir,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            b_micro=args.b_micro,
            grad_accum=args.grad_accum,
            n_blocks=args.n_blocks,
            seq_len=args.seq_len,
            monarch_branches=args.monarch_branches,
            monarch_low_rank=lr_val,
            calib_batches=args.calib_batches,
            unfreeze_non_mlp=not args.freeze_non_mlp,
            freeze_selector=not args.unfreeze_selector,
            anchor_l2_weight=args.anchor_l2,
            val_every=args.val_every,
            diverse_data=not args.no_diverse_data,
            output_multiplier=args.output_multiplier,
            final_logit_softcapping=args.softcap,
        )
    else:
        lr_val = 0 if args.monarch_low_rank < 0 else args.monarch_low_rank
        res = train_option_a(
            model_dir=args.model_dir,
            out_dir=out_dir,
            dflash2_safetensors=args.dflash2_safetensors,
            steps=args.steps,
            b_micro=args.b_micro,
            grad_accum=args.grad_accum,
            n_blocks=args.n_blocks,
            seq_len=args.seq_len,
            num_layers=args.num_layers,
            ternary=args.ternary,
            monarch_branches=args.monarch_branches,
            monarch_low_rank=lr_val,
            head_quant=args.head_quant,
            v_short=args.v_short,
            diverse_data=not args.no_diverse_data,
            output_multiplier=args.output_multiplier,
            final_logit_softcapping=args.softcap,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
