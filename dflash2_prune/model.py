"""Monarch / BitMonarch + DFlash 2 Block-Diffusion Speculative Drafters.

Implements both complementary designs from `docs/DESIGN_MONARCH_DFLASH2.md`:
  - **Option B (`MonarchMLPDFlash2`)**: Surgical MLP-only Monarch replacement on top of
    `incoai/Muse-Glimmer-30B-DFlash2` (exact 1-to-1 tensor naming on all non-MLP tensors,
    swapping 3.713 GiB of 5x dense `6656x19968` SwiGLU MLPs for 21.3 MiB of `Monarch-6656`
    FFNs — 178x smaller FFN, 3.5x smaller total model, 100% full 202,048 vocab).
  - **Option A (`L2MonarchDFlash2`)**: Full consumer-GPU L2-resident DFlash 2 (`d_f = 2048`,
    4L Q4_0 ~64 MiB or 5L hybrid BitLinear158 ternary ~49.5 MiB — strictly < 72 MiB RTX 4090 L2)
    with compressed 5-tap target fusion, GroupedDynamicCausalConv, Monarch FFNs, shortlist
    CandidateSelector, and algebraically folded `W_short_fused` head.

References:
  - DFlash: Chen et al., "DFlash: Block Diffusion for Flash Speculative Decoding" (ICML 2026)
  - DFlash 2: Inco AI, "DFlash 2: Keep Drafting Parallel" (2026)
  - Monarch: Dao et al. (ICML 2022); BitNet b1.58: Ma et al. (2024)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dflash2_prune.quant import BitLinear158, apply_rope, build_rope_cache, roundtrip_q4_0, roundtrip_q8_0


def _make_linear(in_f: int, out_f: int, ternary: bool = False) -> nn.Module:
    return BitLinear158(in_f, out_f) if ternary else nn.Linear(in_f, out_f, bias=False)


class RMSNorm(nn.Module):
    """Qwen3/Glimmer-compatible RMSNorm with learned `weight` parameter."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=orig_dtype)


class MonarchGeneralFFN(nn.Module):
    """General Block-Butterfly Monarch FFN for any `d_model = g1 * g2`, with optional low-rank SwiGLU residual.

    Vectorized batched `einsum` runs `num_branches >= 2` in a single GPU kernel pass (no Python branch loop).
    Optional `low_rank > 0` adds a compact global dense SwiGLU residual (`Monarch + Low-Rank SwiGLU`),
    capturing high-energy global outlier channels while Monarch supplies full-rank (`d_model`) structured mixing.

    Examples:
      - `d = 6656 = 64 x 104`, `b = 1, r = 0`:   `4.27 MiB` F16/layer (`21.3 MiB` x 5 — `178x` smaller than dense SwiGLU)
      - `d = 6656 = 64 x 104`, `b = 2, r = 512`: `8.53 MiB` F16 + `5.48 MiB` Q4_0/layer (`70.1 MiB` x 5 — `54x` smaller!)
      - `d = 2048 = 32 x 64`,  `b = 1, r = 0`:   `0.75 MiB` F16/layer (`88x` smaller!)
    """

    def __init__(
        self,
        d_model: int,
        g1: int,
        g2: int,
        num_branches: int = 1,
        low_rank: int = 0,
        ternary_low_rank: bool = False,
    ) -> None:
        super().__init__()
        assert g1 * g2 == d_model, f"Invalid Monarch factorization: {g1} * {g2} != {d_model}"
        assert num_branches >= 0 and (num_branches > 0 or low_rank > 0)
        assert low_rank >= 0
        self.d_model = d_model
        self.g1 = g1
        self.g2 = g2
        self.num_branches = num_branches
        self.low_rank = low_rank
        if num_branches > 0:
            scale_b = 1.0 / math.sqrt(num_branches)
            self.v1: nn.Parameter | None = nn.Parameter(torch.randn(num_branches, g1, g2, g2) * (0.5 / math.sqrt(g2)))
            self.v2: nn.Parameter | None = nn.Parameter(torch.randn(num_branches, g2, g1, g1) * (0.15 * scale_b / math.sqrt(g1)))
            self.g1_w: nn.Parameter | None = nn.Parameter(torch.randn(num_branches, g1, g2, g2) * (0.5 / math.sqrt(g2)))
            self.g2_w: nn.Parameter | None = nn.Parameter(torch.randn(num_branches, g2, g1, g1) * (0.15 * scale_b / math.sqrt(g1)))
        else:
            self.v1 = self.v2 = self.g1_w = self.g2_w = None
        if low_rank > 0:
            self.lr_gate: nn.Module | None = _make_linear(d_model, low_rank, ternary=ternary_low_rank)
            self.lr_up: nn.Module | None = _make_linear(d_model, low_rank, ternary=ternary_low_rank)
            self.lr_down: nn.Module | None = _make_linear(low_rank, d_model, ternary=ternary_low_rank)
            if not ternary_low_rank:
                nn.init.normal_(self.lr_down.weight, mean=0.0, std=0.02 / math.sqrt(low_rank))
        else:
            self.lr_gate = None
            self.lr_up = None
            self.lr_down = None

    @torch.no_grad()
    def init_low_rank_from_swiglu(
        self,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        x_calib: torch.Tensor | None = None,
    ) -> float:
        """Warm-start `lr_gate/lr_up/lr_down` with the top-`low_rank` highest-energy neurons of a dense SwiGLU."""
        if self.low_rank <= 0 or self.lr_gate is None or self.lr_up is None or self.lr_down is None:
            return 0.0
        r = min(self.low_rank, wg.shape[0])
        if x_calib is not None:
            xc = x_calib.reshape(-1, x_calib.shape[-1])
            if xc.shape[0] > 4096:
                xc = xc[:4096]
            act = F.silu(F.linear(xc.float(), wg.float())) * F.linear(xc.float(), wu.float())
            scores = act.pow(2).mean(dim=0).sqrt() * wd.float().norm(dim=0)
        else:
            scores = wd.float().norm(dim=0) * wg.float().norm(dim=1) * wu.float().norm(dim=1)
        top_idx = torch.topk(scores, k=r, largest=True).indices
        self.lr_gate.weight.zero_()
        self.lr_up.weight.zero_()
        self.lr_down.weight.zero_()
        self.lr_gate.weight[:r].copy_(wg[top_idx].to(dtype=self.lr_gate.weight.dtype))
        self.lr_up.weight[:r].copy_(wu[top_idx].to(dtype=self.lr_up.weight.dtype))
        self.lr_down.weight[:, :r].copy_(wd[:, top_idx].to(dtype=self.lr_down.weight.dtype))
        energy_frac = float(scores[top_idx].pow(2).sum().item() / scores.pow(2).sum().clamp(min=1e-12).item())
        return energy_frac

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor | None = None
        if self.num_branches > 0 and self.v1 is not None and self.v2 is not None and self.g1_w is not None and self.g2_w is not None:
            orig = x.shape
            xf = x.reshape(-1, self.g1, self.g2)
            dt = x.dtype
            hv = F.silu(torch.einsum("ngk,bgkj->bngj", xf, self.v1.to(dtype=dt)))
            val = torch.einsum("bnjg,bjgm->bnjm", hv.transpose(2, 3), self.v2.to(dtype=dt)).transpose(2, 3)
            hg = torch.einsum("ngk,bgkj->bngj", xf, self.g1_w.to(dtype=dt))
            gate = torch.sigmoid(
                torch.einsum("bnjg,bjgm->bnjm", hg.transpose(2, 3), self.g2_w.to(dtype=dt)).transpose(2, 3)
            )
            out = (val * gate).sum(dim=0).contiguous().reshape(orig)
        if self.lr_gate is not None and self.lr_up is not None and self.lr_down is not None:
            lr_out = self.lr_down(F.silu(self.lr_gate(x)) * self.lr_up(x))
            out = lr_out if out is None else (out + lr_out)
        assert out is not None
        return out


def default_monarch_factors(d_model: int) -> tuple[int, int]:
    """Pick clean `(g1, g2)` factors near `sqrt(d_model)`."""
    preset = {6656: (64, 104), 4096: (64, 64), 2048: (32, 64), 1024: (32, 32), 256: (16, 16), 128: (8, 16)}
    if d_model in preset:
        return preset[d_model]
    root = int(math.isqrt(d_model))
    for g1 in range(root, 0, -1):
        if d_model % g1 == 0:
            return g1, d_model // g1
    return 1, d_model


def _grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Exact DFlash 2 grouped dynamic causal convolution (`z-lab/dflash` semantics)."""
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.view(batch, length, groups, group_size)
    dyn = dynamic.view(batch, length, base.shape[0], groups, 1).to(dtype=hidden.dtype)
    output = torch.zeros_like(blocks)
    for offset in range(min(base.shape[0], length)):
        values = blocks if offset == 0 else F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
        kernel = base[offset].view(1, 1, groups, group_size).to(dtype=hidden.dtype)
        output = output + kernel * values
        output = torch.addcmul(output, dyn[:, :, offset], values)
    return output.view_as(hidden)


class GroupedDynamicCausalConv(nn.Module):
    """Exact DFlash 2 two-stage (`prepare` + `finish`) grouped dynamic causal convolution."""

    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16, ternary: bool = False) -> None:
        super().__init__()
        assert hidden_size % group_size == 0
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        # Identity-like init at offset=0 so untrained layers start near identity
        base = torch.zeros(2, kernel_size, hidden_size)
        base[:, 0, :] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = _make_linear(hidden_size, 2 * kernel_size * groups, ternary=ternary)
        if not ternary:
            nn.init.zeros_(self.kernel_projection.weight)

    def prepare(self, hidden: torch.Tensor, conv_block_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = hidden.shape
        groups = D // self.group_size
        dynamic = self.kernel_projection(hidden).view(B, L, 2, self.kernel_size, groups)
        if conv_block_size is not None and L > conv_block_size and L % conv_block_size == 0:
            nb = L // conv_block_size
            h_blk = hidden.view(B * nb, conv_block_size, D)
            d0_blk = dynamic[..., 0, :, :].contiguous().view(B * nb, conv_block_size, self.kernel_size, groups)
            pre = _grouped_dynamic_convolve(h_blk, d0_blk, self.base_kernel[0], self.group_size).view(B, L, D)
        else:
            pre = _grouped_dynamic_convolve(hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size)
        return pre, dynamic[..., 1, :, :]

    def finish(self, hidden: torch.Tensor, dynamic: torch.Tensor, conv_block_size: int | None = None) -> torch.Tensor:
        B, L, D = hidden.shape
        groups = D // self.group_size
        if conv_block_size is not None and L > conv_block_size and L % conv_block_size == 0:
            nb = L // conv_block_size
            h_blk = hidden.view(B * nb, conv_block_size, D)
            d1_blk = dynamic.contiguous().view(B * nb, conv_block_size, self.kernel_size, groups)
            return _grouped_dynamic_convolve(h_blk, d1_blk, self.base_kernel[1], self.group_size).view(B, L, D)
        return _grouped_dynamic_convolve(hidden, dynamic, self.base_kernel[1], self.group_size)


class DFlashKVCache:
    """Lightweight per-layer KV cache matching DFlash 2 context accumulation & cropping."""

    def __init__(self, num_layers: int) -> None:
        self.key_cache: list[torch.Tensor | None] = [None] * num_layers
        self.value_cache: list[torch.Tensor | None] = [None] * num_layers

    def get_seq_length(self) -> int:
        return 0 if self.key_cache[0] is None else int(self.key_cache[0].shape[2])

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = k
            self.value_cache[layer_idx] = v
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], k], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], v], dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]  # type: ignore[return-value]

    def crop(self, keep_len: int) -> None:
        for i in range(len(self.key_cache)):
            if self.key_cache[i] is not None:
                self.key_cache[i] = self.key_cache[i][:, :, :keep_len, :].contiguous()
                self.value_cache[i] = self.value_cache[i][:, :, :keep_len, :].contiguous()


def _dflash_attention_mask(
    q_len: int,
    k_len: int,
    *,
    is_causal: bool,
    sliding_window: int | None,
    device: torch.device,
) -> torch.Tensor | None:
    if not is_causal and sliding_window is None:
        return None
    q_pos = (k_len - q_len) + torch.arange(q_len, device=device)[:, None]
    k_pos = torch.arange(k_len, device=device)[None, :]
    visible = torch.ones((q_len, k_len), dtype=torch.bool, device=device)
    if is_causal:
        visible &= k_pos <= q_pos
    if sliding_window is not None:
        visible &= (q_pos - k_pos) < sliding_window
        if not is_causal:
            visible &= (k_pos - q_pos) < sliding_window
    return visible[None, None]


class DFlash2Attention(nn.Module):
    """DFlash 2 cross-context + bidirectional-block GQA attention (matches `Qwen3DFlashAttention` keys)."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
        rms_norm_eps: float = 1e-5,
        is_causal: bool = False,
        sliding_window: int | None = 2048,
        ternary: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.n_rep = num_attention_heads // num_key_value_heads
        self.is_causal = is_causal
        self.sliding_window = sliding_window

        self.q_proj = _make_linear(hidden_size, num_attention_heads * head_dim, ternary=ternary)
        self.k_proj = _make_linear(hidden_size, num_key_value_heads * head_dim, ternary=ternary)
        self.v_proj = _make_linear(hidden_size, num_key_value_heads * head_dim, ternary=ternary)
        self.o_proj = _make_linear(num_attention_heads * head_dim, hidden_size, ternary=ternary)
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        past_key_values: DFlashKVCache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = target_hidden.shape[1]

        q = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k_ctx = self.k_proj(target_hidden)
        k_noise = self.k_proj(hidden_states)
        v_ctx = self.v_proj(target_hidden)
        v_noise = self.v_proj(hidden_states)

        k = self.k_norm(torch.cat([k_ctx, k_noise], dim=1).view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = torch.cat([v_ctx, v_noise], dim=1).view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos_q, sin_q)
        k = apply_rope(k, cos_k, sin_k)

        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)

        k_rep = k.repeat_interleave(self.n_rep, dim=1)
        v_rep = v.repeat_interleave(self.n_rep, dim=1)

        if attention_mask is None:
            attention_mask = _dflash_attention_mask(
                q_len, k.shape[2], is_causal=self.is_causal, sliding_window=self.sliding_window, device=hidden_states.device
            )
        o = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attention_mask, is_causal=False)
        o = o.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(o)


class DFlash2DecoderLayer(nn.Module):
    """Exact DFlash 2 decoder layer with `attention_conv`, `mlp_conv`, and pluggable Monarch FFN."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
        *,
        monarch_branches: int = 1,
        monarch_low_rank: int = 0,
        conv_kernel_size: int = 2,
        conv_group_size: int = 16,
        rms_norm_eps: float = 1e-5,
        is_causal: bool = False,
        sliding_window: int | None = 2048,
        ternary: bool = False,
    ) -> None:
        super().__init__()
        g1, g2 = default_monarch_factors(hidden_size)
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = DFlash2Attention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            layer_idx=layer_idx,
            rms_norm_eps=rms_norm_eps,
            is_causal=is_causal,
            sliding_window=sliding_window,
            ternary=ternary,
        )
        self.attention_conv = GroupedDynamicCausalConv(
            hidden_size, kernel_size=conv_kernel_size, group_size=conv_group_size, ternary=ternary
        )
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = MonarchGeneralFFN(
            hidden_size,
            g1,
            g2,
            num_branches=monarch_branches,
            low_rank=monarch_low_rank,
            ternary_low_rank=ternary,
        )
        self.mlp_conv = GroupedDynamicCausalConv(
            hidden_size, kernel_size=conv_kernel_size, group_size=conv_group_size, ternary=ternary
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        past_key_values: DFlashKVCache | None = None,
        attention_mask: torch.Tensor | None = None,
        conv_block_size: int | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h, attn_dyn = self.attention_conv.prepare(h, conv_block_size=conv_block_size)
        h = self.self_attn(
            hidden_states=h,
            target_hidden=target_hidden,
            cos_q=cos_q,
            sin_q=sin_q,
            cos_k=cos_k,
            sin_k=sin_k,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
        )
        h = self.attention_conv.finish(h, attn_dyn, conv_block_size=conv_block_size)
        hidden_states = residual + h

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        h, mlp_dyn = self.mlp_conv.prepare(h, conv_block_size=conv_block_size)
        h = self.mlp(h)
        h = self.mlp_conv.finish(h, mlp_dyn, conv_block_size=conv_block_size)
        return residual + h


class CandidateSelector(nn.Module):
    """Exact DFlash 2 low-rank predecessor-conditioned candidate path selector.

    Works for both full-vocab (`vocab_size = 202,048`, Option B) and shortlist (`vocab_size = 16,384`, Option A).
    """

    def __init__(self, hidden_size: int, vocab_size: int, rank: int = 256, top_k: int = 16) -> None:
        super().__init__()
        self.rank = rank
        self.top_k = top_k
        self.vocab_size = vocab_size
        self.predecessor_codebook = nn.Embedding(vocab_size, rank)
        self.successor_codebook = nn.Embedding(vocab_size, rank)
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        # Scale-calibrated init: avoids N(0,1) bilinear score explosion (std=sqrt(rank)) that swamps unary logits!
        cb_std = 0.2 / math.sqrt(max(1, rank))
        nn.init.normal_(self.predecessor_codebook.weight, mean=0.0, std=cb_std)
        nn.init.normal_(self.successor_codebook.weight, mean=0.0, std=cb_std)
        nn.init.normal_(self.hidden_projection.weight, mean=0.0, std=0.02)

    def select(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Trace a coherent candidate path across all block positions `[0..B-2]`.

        Args:
            hidden: `[B, L, D]` final drafter hidden states for the `L = block_size - 1` draft slots.
            logits: `[B, L, V]` unary logits (full vocab for Option B, shortlist vocab for Option A).
            anchor_ids: `[B]` token IDs in the selector's index space (clamped/mapped for shortlist).
            temperature: `0.0` for greedy argmax, `> 0.0` for lossless rejection sampling.

        Returns:
            `(path_ids [B, L], candidates [B, L, top_k], q_probs [B, L, top_k] | None)`.
        """
        k = min(self.top_k, logits.shape[-1])
        unary, candidates = torch.topk(logits.float(), k, dim=-1, sorted=False)
        h_proj = self.hidden_projection(hidden).float()
        predecessor = anchor_ids.clamp(0, self.vocab_size - 1)
        path: list[torch.Tensor] = []
        q_rows: list[torch.Tensor] = []
        for pos in range(hidden.shape[1]):
            pred_emb = self.predecessor_codebook(predecessor).float() * h_proj[:, pos]
            succ_emb = self.successor_codebook(candidates[:, pos]).float()
            scores = unary[:, pos] + torch.einsum("br,bkr->bk", pred_emb, succ_emb)
            if temperature > 0.0:
                q = torch.softmax(scores / float(temperature), dim=-1)
                idx = torch.multinomial(q, num_samples=1, generator=generator)[:, 0]
                q_rows.append(q)
            else:
                idx = torch.argmax(scores, dim=-1)
            predecessor = candidates[:, pos].gather(-1, idx[:, None])[:, 0]
            path.append(predecessor)
        return (
            torch.stack(path, dim=1),
            candidates,
            torch.stack(q_rows, dim=1) if q_rows else None,
        )

    def transition_loss(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        target_ids: torch.Tensor,
        ignore_index: int = -1,
    ) -> torch.Tensor:
        """Teacher-forced cross-entropy loss over top-k candidates (ensuring ground-truth is included)."""
        B, L, V = logits.shape
        k = min(self.top_k, V)
        unary, candidates = torch.topk(logits.float(), k, dim=-1, sorted=False)
        h_proj = self.hidden_projection(hidden).float()
        prev_ids = torch.cat([anchor_ids[:, None], target_ids[:, :-1]], dim=1).clamp(0, self.vocab_size - 1)

        losses: list[torch.Tensor] = []
        for pos in range(L):
            tgt_p = target_ids[:, pos]
            valid = tgt_p != ignore_index
            if not bool(valid.any().item()):
                continue
            cand_p = candidates[:, pos].clone()
            un_p = unary[:, pos].clone()
            # Ensure valid target is inside candidate pool (replace last slot if absent)
            safe_tgt = tgt_p.clamp(0, V - 1)
            present = (cand_p == safe_tgt[:, None]).any(dim=-1)
            need_ins = valid & (~present)
            if bool(need_ins.any().item()):
                cand_p[need_ins, -1] = safe_tgt[need_ins]
                un_p[need_ins, -1] = logits[need_ins, pos, safe_tgt[need_ins]].float()

            pred_emb = self.predecessor_codebook(prev_ids[:, pos]).float() * h_proj[:, pos]
            succ_emb = self.successor_codebook(cand_p).float()
            scores = un_p + torch.einsum("br,bkr->bk", pred_emb, succ_emb)
            # Label index of ground truth within cand_p
            match = (cand_p == safe_tgt[:, None]).long()
            labels = match.argmax(dim=-1)
            losses.append(F.cross_entropy(scores[valid], labels[valid]))
        if not losses:
            return torch.tensor(0.0, device=hidden.device)
        return torch.stack(losses).mean()


def dflash2_rejection_verify(
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor | None,
    draft_indices: torch.Tensor | None = None,
    *,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[int, int]:
    """Exact lossless DFlash 2 block verification for both greedy (`T=0`) and sampling (`T>0`).

    Works identically for Option B (full-vocab `draft_indices` = top-k target token IDs)
    and Option A (shortlist `draft_indices` mapped via `short_ids` to target token IDs).
    Out-of-candidate tokens automatically have `q = 0` so residual resampling is 100% lossless!

    Args:
        draft_tokens: `[1, gamma]` proposed target-vocab token IDs.
        target_probs: `[1, gamma + 1, V_full]` normalized target probabilities (or raw logits if `temperature == 0`).
        draft_probs: `[1, gamma, top_k]` normalized selector probabilities over `draft_indices` (when `T > 0`).
        draft_indices: `[1, gamma, top_k]` target-vocab token IDs for each candidate slot (when `T > 0`).

    Returns:
        `(n_accepted, bonus_or_correction_token_id)`.
    """
    gamma = int(draft_tokens.shape[1])
    if temperature <= 0.0:
        posterior = torch.argmax(target_probs, dim=-1)
        n_acc = int((draft_tokens == posterior[:, :gamma]).to(torch.int32).cumprod(dim=1).sum(dim=1)[0].item())
        return n_acc, int(posterior[0, n_acc].item())

    assert draft_probs is not None
    p = target_probs[:, :gamma].gather(-1, draft_tokens[..., None])[..., 0]
    if draft_indices is None:
        q = draft_probs.gather(-1, draft_tokens[..., None])[..., 0]
    else:
        q = (draft_probs * (draft_indices == draft_tokens[..., None]).to(draft_probs.dtype)).sum(-1)
    u = torch.rand(q.shape, device=q.device, dtype=q.dtype, generator=generator)
    n_acc = int(((u * q) < p).to(torch.int32).cumprod(dim=-1).sum(dim=-1)[0].item())
    if n_acc == gamma:
        bonus = int(torch.multinomial(target_probs[0, -1], num_samples=1, generator=generator).item())
        return gamma, bonus

    residual = target_probs[0, n_acc].clone()
    if draft_indices is None:
        residual.sub_(draft_probs[0, n_acc])
    else:
        residual.scatter_add_(0, draft_indices[0, n_acc], -draft_probs[0, n_acc])
    residual.clamp_min_(0.0)
    tot = float(residual.sum().item())
    if tot > 1e-12:
        corr = int(torch.multinomial(residual / tot, num_samples=1, generator=generator).item())
    else:
        corr = int(torch.multinomial(target_probs[0, n_acc], num_samples=1, generator=generator).item())
    return n_acc, corr


# ---------------------------------------------------------------------------
# Option B: Surgical MLP-Only Monarch DFlash 2 (Full 202k Vocab)
# ---------------------------------------------------------------------------

@dataclass
class MonarchMLPDFlash2Config:
    hidden_size: int = 6656
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 202048
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: tuple[int, ...] = (1, 13, 25, 37, 49)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    sliding_window: int = 2048
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 0.0
    monarch_branches: int = 1
    monarch_low_rank: int = 0
    max_rope: int = 8192


class MonarchMLPDFlash2(nn.Module):
    """Option B: Exact `incoai/Muse-Glimmer-30B-DFlash2` backbone with `MonarchGeneralFFN` MLPs.

    Swaps 3.713 GiB of 5x dense `6656x19968` SwiGLU MLPs for 21.33 MiB of `Monarch-6656` FFNs
    (178x smaller FFN, 3.5x smaller total drafter, 100% weight-compatible on all non-MLP keys).
    """

    def __init__(self, cfg: MonarchMLPDFlash2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or MonarchMLPDFlash2Config()
        c = self.cfg
        self.target_layer_ids = list(c.target_layer_ids)
        self.block_size = c.block_size
        self.mask_token_id = c.mask_token_id

        self.fc = nn.Linear(len(c.target_layer_ids) * c.hidden_size, c.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                DFlash2DecoderLayer(
                    hidden_size=c.hidden_size,
                    num_attention_heads=c.num_attention_heads,
                    num_key_value_heads=c.num_key_value_heads,
                    head_dim=c.head_dim,
                    layer_idx=i,
                    monarch_branches=c.monarch_branches,
                    monarch_low_rank=c.monarch_low_rank,
                    conv_kernel_size=c.conv_kernel_size,
                    conv_group_size=c.conv_group_size,
                    rms_norm_eps=c.rms_norm_eps,
                    is_causal=False,
                    sliding_window=c.sliding_window,
                    ternary=False,
                )
                for i in range(c.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.candidate_selector = CandidateSelector(
            hidden_size=c.hidden_size,
            vocab_size=c.vocab_size,
            rank=c.selector_rank,
            top_k=c.selector_top_k,
        )
        cos, sin = build_rope_cache(c.max_rope, c.head_dim, torch.device("cpu"), theta=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def load_pretrained_dflash2_non_mlp(self, safetensors_path: str | Path) -> dict[str, Any]:
        """Load 100% of non-MLP weights from `incoai/Muse-Glimmer-30B-DFlash2/model.safetensors`."""
        from safetensors import safe_open

        own_sd = self.state_dict()
        loaded = 0
        skipped_mlp = 0
        unexpected: list[str] = []
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if ".mlp." in k:
                    skipped_mlp += 1
                    continue
                dst_k = k
                if k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
                    dst_k = f"{k}.weight"
                if dst_k in own_sd:
                    t = f.get_tensor(k)
                    assert own_sd[dst_k].shape == t.shape, f"Shape mismatch for {dst_k}: {own_sd[dst_k].shape} vs {t.shape}"
                    own_sd[dst_k].copy_(t.to(dtype=own_sd[dst_k].dtype))
                    loaded += 1
                else:
                    unexpected.append(k)
        non_mlp_expected = [k for k in own_sd if ".mlp." not in k]
        return {
            "loaded_non_mlp_tensors": loaded,
            "expected_non_mlp_tensors": len(non_mlp_expected),
            "skipped_dense_mlp_tensors": skipped_mlp,
            "unexpected_keys": unexpected,
        }

    def footprint_mib(self) -> dict[str, float]:
        monarch_p = sum(p.numel() for n, p in self.named_parameters() if ".mlp." in n and ".lr_" not in n)
        lr_p = sum(p.numel() for n, p in self.named_parameters() if ".mlp.lr_" in n)
        other_p = sum(p.numel() for n, p in self.named_parameters() if ".mlp." not in n)
        bf16_total = (monarch_p + lr_p + other_p) * 2 / (1024 ** 2)
        q4_total = (other_p * 0.5625 + lr_p * 0.5625 + monarch_p * 2.0) / (1024 ** 2)
        return {
            "mlp_f16_mib": round(monarch_p * 2 / (1024 ** 2), 2),
            "mlp_low_rank_q4_mib": round(lr_p * 0.5625 / (1024 ** 2), 2),
            "mlp_deployed_mib": round((monarch_p * 2.0 + lr_p * 0.5625) / (1024 ** 2), 2),
            "non_mlp_bf16_mib": round(other_p * 2 / (1024 ** 2), 2),
            "total_bf16_mib": round(bf16_total, 2),
            "total_q4_0_est_mib": round(q4_total, 2),
        }

    def forward(
        self,
        noise_embedding: torch.Tensor,
        target_hidden: torch.Tensor,
        start_pos: int = 0,
        past_key_values: DFlashKVCache | None = None,
        attention_mask: torch.Tensor | None = None,
        q_positions: torch.Tensor | None = None,
        conv_block_size: int | None = None,
        return_layer_hiddens: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        ctx_len = target_hidden.shape[1]
        q_len = noise_embedding.shape[1]
        if q_positions is not None:
            cos_q = self.rope_cos[q_positions]
            sin_q = self.rope_sin[q_positions]
            cos_k = torch.cat([self.rope_cos[:ctx_len], cos_q], dim=0)
            sin_k = torch.cat([self.rope_sin[:ctx_len], sin_q], dim=0)
        else:
            ctx_start = max(0, start_pos - ctx_len)
            cos_k = self.rope_cos[ctx_start : ctx_start + ctx_len + q_len]
            sin_k = self.rope_sin[ctx_start : ctx_start + ctx_len + q_len]
            cos_q = self.rope_cos[start_pos : start_pos + q_len]
            sin_q = self.rope_sin[start_pos : start_pos + q_len]

        th = self.hidden_norm(self.fc(target_hidden))
        h = noise_embedding
        layer_hiddens: list[torch.Tensor] = []
        for layer in self.layers:
            h = layer(
                hidden_states=h,
                target_hidden=th,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                conv_block_size=conv_block_size,
            )
            if return_layer_hiddens:
                layer_hiddens.append(h)
        h_norm = self.norm(h)
        if return_layer_hiddens:
            return h_norm, layer_hiddens
        return h_norm

    def compute_logits(self, hidden: torch.Tensor, output_head: nn.Module) -> torch.Tensor:
        logits = output_head(hidden).float() * float(self.cfg.output_multiplier)
        sc = float(self.cfg.final_logit_softcapping)
        if sc > 0.0:
            logits = torch.tanh(logits / sc) * sc
        return logits

    def propose(
        self,
        hidden_draft: torch.Tensor,
        anchor_ids: torch.Tensor,
        output_head: nn.Module,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        logits = self.compute_logits(hidden_draft, output_head)
        return self.candidate_selector.select(hidden_draft, logits, anchor_ids, temperature=temperature, generator=generator)


# ---------------------------------------------------------------------------
# Option A: Full L2-Resident Monarch / BitMonarch DFlash 2 (< 72 MiB 4090 L2!)
# ---------------------------------------------------------------------------

@dataclass
class L2MonarchDFlash2Config:
    d_slow: int = 6656
    d_f: int = 2048
    num_hidden_layers: int = 4
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    tap_rank: int = 192
    v_short: int = 16384
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: tuple[int, ...] = (1, 13, 25, 37, 49)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 128
    selector_top_k: int = 16
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    sliding_window: int = 1024
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 0.0
    monarch_branches: int = 1
    monarch_low_rank: int = 0
    ternary: bool = False  # True -> 5L hybrid BitMonarch-DFlash2 (~47–68 MiB < 72 MiB L2!)
    head_quant: str = "q4_0"  # "q4_0" (18 MiB) or "q8_0" (34 MiB, fits <72 MiB with 5L ternary!)
    max_rope: int = 8192


class L2MonarchDFlash2(nn.Module):
    """Option A: Full consumer-GPU L2-resident DFlash 2 drafter (`< 72 MiB` RTX 4090 L2).

    Combines:
      - Bottlenecked 5-tap target fusion (`~4.6 MiB` Q4_0 vs `422.5 MiB` dense `fc`)
      - 4-5 DFlash 2 layers with `GroupedDynamicCausalConv` + `MonarchGeneralFFN`
      - Optional `BitLinear158` 1.58-bit ternary attention/projections (`ternary=True`)
      - Shortlist `CandidateSelector` (`V_short = 16,384`, `rank = 128`, `top_k = 16`)
      - Algebraically folded `head_short_w` (`W_short_fused = lm_head_short @ out_proj`, `18.0 MiB` Q4_0)
    """

    def __init__(self, cfg: L2MonarchDFlash2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or L2MonarchDFlash2Config()
        c = self.cfg
        self.target_layer_ids = list(c.target_layer_ids)
        self.block_size = c.block_size
        self.mask_token_id = c.mask_token_id
        n_taps = len(c.target_layer_ids)

        # Bottlenecked multi-tap target context fusion (`n_taps x [tap_rank, d_slow]` -> `[d_f, n_taps * tap_rank]`)
        self.tap_downs = nn.ModuleList([_make_linear(c.d_slow, c.tap_rank, ternary=c.ternary) for _ in range(n_taps)])
        self.tap_up = _make_linear(n_taps * c.tap_rank, c.d_f, ternary=c.ternary)
        self.hidden_norm = RMSNorm(c.d_f, eps=c.rms_norm_eps)
        self.proj_emb = _make_linear(c.d_slow, c.d_f, ternary=c.ternary)

        self.layers = nn.ModuleList(
            [
                DFlash2DecoderLayer(
                    hidden_size=c.d_f,
                    num_attention_heads=c.num_attention_heads,
                    num_key_value_heads=c.num_key_value_heads,
                    head_dim=c.head_dim,
                    layer_idx=i,
                    monarch_branches=c.monarch_branches,
                    monarch_low_rank=c.monarch_low_rank,
                    conv_kernel_size=c.conv_kernel_size,
                    conv_group_size=c.conv_group_size,
                    rms_norm_eps=c.rms_norm_eps,
                    is_causal=False,
                    sliding_window=c.sliding_window,
                    ternary=c.ternary,
                )
                for i in range(c.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(c.d_f, eps=c.rms_norm_eps)
        self.candidate_selector = CandidateSelector(
            hidden_size=c.d_f,
            vocab_size=c.v_short,
            rank=c.selector_rank,
            top_k=c.selector_top_k,
        )

        # Training-only projection into frozen `lm_head_short_w`, algebraically folded into `head_short_w`
        self.out_proj = nn.Linear(c.d_f, c.d_slow, bias=False)
        self.register_buffer("head_short_w", torch.zeros(c.v_short, c.d_f, dtype=torch.bfloat16))

        cos, sin = build_rope_cache(c.max_rope, c.head_dim, torch.device("cpu"), theta=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @torch.no_grad()
    def init_taps_from_dflash2_fc(self, fc_weight: torch.Tensor) -> None:
        """Warm-start `tap_downs` from the top-`tap_rank` right singular vectors of `DenseDFlash2.fc.weight`."""
        n_taps = len(self.tap_downs)
        d_slow = self.cfg.d_slow
        assert fc_weight.shape[1] == n_taps * d_slow, f"Unexpected fc shape {fc_weight.shape} for {n_taps}x{d_slow}"
        chunks = fc_weight.float().split(d_slow, dim=1)
        for down, f_i in zip(self.tap_downs, chunks):
            # Top-tap_rank right singular directions of F_i via eigh(F_i^T F_i) or randomized SVD
            q = min(self.cfg.tap_rank + 16, min(f_i.shape))
            _, _, V = torch.svd_lowrank(f_i, q=q, niter=2)
            V_top = V[:, : self.cfg.tap_rank].T  # [tap_rank, d_slow]
            down.weight.copy_(V_top.to(dtype=down.weight.dtype))

    @torch.no_grad()
    def init_from_lm_head_svd(self, lm_head_short_w: torch.Tensor) -> None:
        W = lm_head_short_w.float()
        _, evecs = torch.linalg.eigh(torch.matmul(W.T, W))
        k_r = min(self.cfg.d_f, evecs.shape[1])
        V_top = evecs[:, -k_r:].flip(dims=[1])
        self.out_proj.weight.zero_()
        self.out_proj.weight[:, :k_r].copy_(V_top.to(dtype=self.out_proj.weight.dtype))

    @torch.no_grad()
    def fuse_export_head(self, lm_head_short_w: torch.Tensor) -> float:
        W_fused = torch.matmul(lm_head_short_w.float(), self.out_proj.weight.float())
        self.head_short_w.copy_(W_fused.to(dtype=self.head_short_w.dtype))
        probe = torch.randn(1, 4, self.cfg.d_f, device=lm_head_short_w.device, dtype=torch.float32) * 0.1
        y_unfused = F.linear(F.linear(probe, self.out_proj.weight.float()), lm_head_short_w.float())
        y_fused = F.linear(probe, W_fused)
        return float((y_unfused - y_fused).abs().max().item())

    def footprint_mib(self) -> dict[str, float]:
        ffn_p = sum(p.numel() for n, p in self.named_parameters() if ".mlp." in n and ".lr_" not in n)
        sel_p = sum(p.numel() for n, p in self.named_parameters() if n.startswith("candidate_selector."))
        body_p = sum(
            p.numel()
            for n, p in self.named_parameters()
            if not n.startswith(("out_proj.", "candidate_selector.")) and (".mlp." not in n or ".lr_" in n)
        )
        head_p = self.head_short_w.numel()
        head_bpe = 1.0625 if self.cfg.head_quant == "q8_0" else 0.5625
        sids_bytes = self.cfg.v_short * 4
        bf16_mib = ((body_p + ffn_p + sel_p + head_p) * 2 + sids_bytes) / (1024 ** 2)
        if self.cfg.ternary:
            body_bytes_2b = body_p * 0.25 + sum(m.out_features * 2 for m in self.modules() if isinstance(m, BitLinear158))
            body_bytes_158 = body_p * 0.20 + sum(m.out_features * 2 for m in self.modules() if isinstance(m, BitLinear158))
            dep_mib = (body_bytes_2b + ffn_p * 2.0 + sel_p * 0.5625 + head_p * head_bpe + sids_bytes) / (1024 ** 2)
            p158_mib = (body_bytes_158 + ffn_p * 2.0 + sel_p * 0.5625 + head_p * head_bpe + sids_bytes) / (1024 ** 2)
        else:
            dep_mib = (body_p * 0.5625 + ffn_p * 2.0 + sel_p * 0.5625 + head_p * head_bpe + sids_bytes) / (1024 ** 2)
            p158_mib = dep_mib
        return {
            "ffn_f16_mib": round(ffn_p * 2 / (1024 ** 2), 2),
            "head_quant": self.cfg.head_quant,
            "head_deployed_mib": round(head_p * head_bpe / (1024 ** 2), 2),
            "head_q4_0_mib": round(head_p * 0.5625 / (1024 ** 2), 2),
            "selector_q4_0_mib": round(sel_p * 0.5625 / (1024 ** 2), 2),
            "total_bf16_mib": round(bf16_mib, 2),
            "deployed_l2_mib": round(dep_mib, 2),
            "packed_158b_mib": round(p158_mib, 2),
            "fits_4090_72mib_l2": dep_mib < 72.0,
        }

    def fuse_taps(self, tap_tensors: list[torch.Tensor]) -> torch.Tensor:
        assert len(tap_tensors) == len(self.tap_downs)
        zs = [F.silu(down(t)) for down, t in zip(self.tap_downs, tap_tensors)]
        return self.hidden_norm(self.tap_up(torch.cat(zs, dim=-1)))

    def forward(
        self,
        noise_embedding_slow: torch.Tensor,
        tap_tensors: list[torch.Tensor],
        start_pos: int = 0,
        past_key_values: DFlashKVCache | None = None,
        attention_mask: torch.Tensor | None = None,
        q_positions: torch.Tensor | None = None,
        conv_block_size: int | None = None,
    ) -> torch.Tensor:
        ctx_len = tap_tensors[0].shape[1]
        q_len = noise_embedding_slow.shape[1]
        if q_positions is not None:
            cos_q = self.rope_cos[q_positions]
            sin_q = self.rope_sin[q_positions]
            cos_k = torch.cat([self.rope_cos[:ctx_len], cos_q], dim=0)
            sin_k = torch.cat([self.rope_sin[:ctx_len], sin_q], dim=0)
        else:
            ctx_start = max(0, start_pos - ctx_len)
            cos_k = self.rope_cos[ctx_start : ctx_start + ctx_len + q_len]
            sin_k = self.rope_sin[ctx_start : ctx_start + ctx_len + q_len]
            cos_q = self.rope_cos[start_pos : start_pos + q_len]
            sin_q = self.rope_sin[start_pos : start_pos + q_len]

        th = self.fuse_taps(tap_tensors)
        h = self.proj_emb(noise_embedding_slow)
        for layer in self.layers:
            h = layer(
                hidden_states=h,
                target_hidden=th,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                conv_block_size=conv_block_size,
            )
        return self.norm(h)

    def logits_fused(self, hidden: torch.Tensor) -> torch.Tensor:
        lg = F.linear(hidden, self.head_short_w.to(dtype=hidden.dtype)).float() * float(self.cfg.output_multiplier)
        sc = float(self.cfg.final_logit_softcapping)
        if sc > 0.0:
            lg = torch.tanh(lg / sc) * sc
        return lg

    def propose(
        self,
        hidden_draft: torch.Tensor,
        anchor_short_ids: torch.Tensor,
        short_ids: torch.Tensor,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Propose target-vocab draft tokens `[B, L]` + mapped candidate IDs `[B, L, top_k]` + `q_probs`."""
        lg = self.logits_fused(hidden_draft)
        path_short, cand_short, q_probs = self.candidate_selector.select(
            hidden_draft, lg, anchor_short_ids, temperature=temperature, generator=generator
        )
        return short_ids[path_short], short_ids[cand_short], q_probs


# ---------------------------------------------------------------------------
# Baseline: Exact Pure-PyTorch `DenseDFlash2` (`incoai/Muse-Glimmer-30B-DFlash2`)
# ---------------------------------------------------------------------------

class DenseSwiGLUFFN(nn.Module):
    """Standard Qwen3/DFlash2 dense SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DenseDFlash2(MonarchMLPDFlash2):
    """Exact 81/81 weight-compatible pure-PyTorch loader for `incoai/Muse-Glimmer-30B-DFlash2`."""

    def __init__(self, cfg: MonarchMLPDFlash2Config | None = None, intermediate_size: int = 19968) -> None:
        super().__init__(cfg)
        self.intermediate_size = intermediate_size
        for layer in self.layers:
            layer.mlp = DenseSwiGLUFFN(self.cfg.hidden_size, intermediate_size)

    def load_pretrained_safetensors(self, safetensors_path: str | Path) -> dict[str, Any]:
        """Load all 81/81 tensors from `incoai/Muse-Glimmer-30B-DFlash2/model.safetensors`."""
        from safetensors import safe_open

        own_sd = self.state_dict()
        loaded = 0
        unexpected: list[str] = []
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                dst_k = (
                    f"{k}.weight"
                    if k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
                    else k
                )
                if dst_k in own_sd:
                    t = f.get_tensor(k)
                    assert own_sd[dst_k].shape == t.shape, f"Shape mismatch for {dst_k}: {own_sd[dst_k].shape} vs {t.shape}"
                    own_sd[dst_k].copy_(t.to(dtype=own_sd[dst_k].dtype))
                    loaded += 1
                else:
                    unexpected.append(k)
        return {
            "loaded_tensors": loaded,
            "expected_tensors": len(own_sd),
            "unexpected_keys": unexpected,
        }


@torch.no_grad()
def roundtrip_q3_0(w: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Block-32 symmetric 3-bit quantization (`q in [-4, 3]`, ~3.5 bpp incl. fp16 scale)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, 32)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 3.5).clamp(min=1e-12)
    q = torch.round(wf / scale).clamp(-4, 3)
    deq = (q * scale).reshape(orig_shape)
    diff = (wf.reshape(orig_shape) - deq).abs()
    return deq.to(dtype=orig_dtype), float(diff.max().item()), float(diff.pow(2).mean().sqrt().item())


@torch.no_grad()
def roundtrip_q2_0(w: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Block-32 affine uniform 2-bit quantization (`q in {0,1,2,3}`, ~3.0 bpp incl. fp16 min+scale)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, 32)
    wmin = wf.amin(dim=-1, keepdim=True)
    wmax = wf.amax(dim=-1, keepdim=True)
    scale = ((wmax - wmin) / 3.0).clamp(min=1e-12)
    q = torch.round((wf - wmin) / scale).clamp(0, 3)
    deq = (wmin + q * scale).reshape(orig_shape)
    diff = (wf.reshape(orig_shape) - deq).abs()
    return deq.to(dtype=orig_dtype), float(diff.max().item()), float(diff.pow(2).mean().sqrt().item())


_QUANT_BPE: dict[str, float] = {
    "bf16": 2.0,
    "f16": 2.0,
    "q8_0": 1.0625,   # 32*1 + 2 = 34 B / 32
    "q4_0": 0.5625,   # 32*0.5 + 2 = 18 B / 32
    "q3_0": 0.4375,   # 32*0.375 + 2 = 14 B / 32
    "q2_0": 0.375,    # 32*0.25 + 4 = 12 B / 32 (affine min+scale)
}


def _get_quant_fn(q: str):
    if q in ("bf16", "f16"):
        return None
    if q == "q8_0":
        return roundtrip_q8_0
    if q == "q4_0":
        return roundtrip_q4_0
    if q == "q3_0":
        return roundtrip_q3_0
    if q == "q2_0":
        return roundtrip_q2_0
    raise ValueError(f"Unsupported quant format {q!r}")


@torch.no_grad()
def apply_dflash2_granular_quantization(
    model: nn.Module,
    *,
    linear_quant: str = "q4_0",
    selector_quant: str = "q4_0",
    monarch_quant: str = "bf16",
) -> dict[str, Any]:
    """Apply independent block-32 quantization to dense linears, selector embeddings, and Monarch butterfly weights.

    Explicitly tests how sensitive Monarch butterfly FFNs are to differently quantized attention/fc/convs/selector
    and to quantizing the Monarch tensors themselves.
    """
    q_lin = _get_quant_fn(linear_quant)
    q_sel = _get_quant_fn(selector_quant)
    q_mon = _get_quant_fn(monarch_quant)

    lin_err, lin_sq, lin_n = 0.0, 0.0, 0
    sel_err, sel_sq, sel_n = 0.0, 0.0, 0
    mon_err, mon_sq, mon_n = 0.0, 0.0, 0
    norm_n = 0

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name != "out_proj":
            n = mod.weight.numel()
            lin_n += n
            if q_lin is not None and n >= 4096 and mod.weight.shape[-1] % 32 == 0:
                w_deq, merr, rmse = q_lin(mod.weight)
                mod.weight.copy_(w_deq)
                lin_err = max(lin_err, merr)
                lin_sq += (rmse ** 2) * n
        elif isinstance(mod, nn.Embedding) and name.startswith("candidate_selector."):
            n = mod.weight.numel()
            sel_n += n
            if q_sel is not None and mod.weight.shape[-1] % 32 == 0:
                w_deq, merr, rmse = q_sel(mod.weight)
                mod.weight.copy_(w_deq)
                sel_err = max(sel_err, merr)
                sel_sq += (rmse ** 2) * n
        elif isinstance(mod, MonarchGeneralFFN):
            for pname in ("v1", "v2", "g1_w", "g2_w"):
                p = getattr(mod, pname)
                if p is None:
                    continue
                n = p.numel()
                mon_n += n
                if q_mon is not None and n % 32 == 0:
                    flat = p.data.reshape(-1, 32)
                    w_deq, merr, rmse = q_mon(flat)
                    p.data.copy_(w_deq.reshape_as(p.data))
                    mon_err = max(mon_err, merr)
                    mon_sq += (rmse ** 2) * n

    total_p = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("out_proj."))
    norm_n = max(0, total_p - lin_n - sel_n - mon_n)
    lin_mib = lin_n * _QUANT_BPE[linear_quant] / (1024 ** 2)
    sel_mib = sel_n * _QUANT_BPE[selector_quant] / (1024 ** 2)
    mon_mib = mon_n * _QUANT_BPE[monarch_quant] / (1024 ** 2)
    norm_mib = norm_n * 2.0 / (1024 ** 2)

    return {
        "linear_quant": linear_quant,
        "selector_quant": selector_quant,
        "monarch_quant": monarch_quant,
        "deployed_mib": round(lin_mib + sel_mib + mon_mib + norm_mib, 2),
        "breakdown_mib": {
            "linears": round(lin_mib, 2),
            "selector": round(sel_mib, 2),
            "monarch": round(mon_mib, 2),
            "norms_and_conv_base": round(norm_mib, 2),
        },
        "linear_max_err": round(lin_err, 5),
        "linear_rmse": round(math.sqrt(lin_sq / max(1, lin_n)), 6),
        "selector_max_err": round(sel_err, 5),
        "selector_rmse": round(math.sqrt(sel_sq / max(1, sel_n)), 6),
        "monarch_max_err": round(mon_err, 5),
        "monarch_rmse": round(math.sqrt(mon_sq / max(1, mon_n)), 6),
    }


@torch.no_grad()
def apply_dflash2_quantization(model: nn.Module, quant_mode: str) -> dict[str, Any]:
    """Apply apples-to-apples deployment quantization in-place to any DFlash 2 variant.

    - Keeps `MonarchGeneralFFN` weights in `F16`/`bf16` (only 3–21 MiB total!) and RMSNorm/conv base kernels in float.
    - Quantizes `nn.Linear` layers (and `head_short_w` for Option A) via exact GGML block-32 `Q4_0`/`Q8_0` round-trip.
    - Freezes `BitLinear158` layers to exact `{-1, 0, +1} * scale_row` for ternary Option A.
    """
    info: dict[str, Any] = {
        "quant_mode": quant_mode,
        "ternary_zero_sparsity": None,
        "body_quant_max_err": 0.0,
        "head_quant_max_err": 0.0,
        "head_quant_rmse": 0.0,
    }
    tern_mods = [m for m in model.modules() if isinstance(m, BitLinear158)]
    if tern_mods:
        tot_z = 0
        tot_n = 0
        for m in tern_mods:
            sp = m.freeze_ternary_inplace()
            n = m.weight.numel()
            tot_z += int(round(sp * n))
            tot_n += n
        info["ternary_zero_sparsity"] = round(tot_z / max(1, tot_n), 4)

    if quant_mode in ("bf16", "f16", "ternary+bf16"):
        return info

    head_only = quant_mode.startswith("ternary+")
    q_tag = quant_mode.split("+", 1)[1] if head_only else quant_mode
    if q_tag not in ("q4_0", "q8_0"):
        raise ValueError(f"Unsupported DFlash2 quant_mode={quant_mode!r}")
    qfn = roundtrip_q4_0 if q_tag == "q4_0" else roundtrip_q8_0

    if not head_only:
        max_body = 0.0
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and name != "out_proj" and mod.weight.numel() >= 4096 and mod.weight.shape[-1] % 32 == 0:
                w_deq, merr, _ = qfn(mod.weight)
                mod.weight.copy_(w_deq)
                max_body = max(max_body, merr)
        info["body_quant_max_err"] = round(max_body, 5)

    if hasattr(model, "head_short_w") and isinstance(getattr(model, "head_short_w"), torch.Tensor):
        hw = getattr(model, "head_short_w")
        if hw.numel() >= 4096 and hw.shape[-1] % 32 == 0:
            w_deq, merr, rmse = qfn(hw)
            hw.copy_(w_deq)
            info["head_quant_max_err"] = round(merr, 5)
            info["head_quant_rmse"] = round(rmse, 6)
    return info


def load_dflash2_checkpoint(
    ckpt_path: str | Path,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    quant_mode: str = "bf16",
) -> tuple[MonarchMLPDFlash2 | L2MonarchDFlash2, list[int] | None, dict[str, Any], dict[str, Any]]:
    """Load an Option B (`MonarchMLPDFlash2`) or Option A (`L2MonarchDFlash2`) `.pt` checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = str(ckpt.get("arch", ""))
    cfg_dict = dict(ckpt["config"])
    if "target_layer_ids" in cfg_dict:
        cfg_dict["target_layer_ids"] = tuple(cfg_dict["target_layer_ids"])

    if arch == "monarch_mlp_dflash2" or "d_slow" not in cfg_dict:
        cfg_b = MonarchMLPDFlash2Config(**cfg_dict)
        model: MonarchMLPDFlash2 | L2MonarchDFlash2 = MonarchMLPDFlash2(cfg_b)
        short_ids = None
    else:
        cfg_a = L2MonarchDFlash2Config(**cfg_dict)
        model = L2MonarchDFlash2(cfg_a)
        short_ids = [int(x) for x in ckpt["short_ids"]]

    model.load_state_dict(ckpt["state_dict"], strict=False)
    model = model.to(device=device, dtype=dtype).eval()
    qinfo = apply_dflash2_quantization(model, quant_mode=quant_mode)
    return model, short_ids, {"arch": arch, **cfg_dict}, qinfo


def load_dflash2_baseline(
    safetensors_or_dir: str | Path,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    quant_mode: str = "bf16",
) -> tuple[DenseDFlash2, dict[str, Any], dict[str, Any]]:
    """Load raw `incoai/Muse-Glimmer-30B-DFlash2` (directory or `model.safetensors` path)."""
    import json as _json

    p = Path(safetensors_or_dir)
    if p.is_dir():
        st_path = p / "model.safetensors"
        cfg_path = p / "config.json"
    else:
        st_path = p
        cfg_path = p.parent / "config.json"

    inter_sz = 19968
    cfg = MonarchMLPDFlash2Config()
    if cfg_path.exists():
        raw = _json.loads(cfg_path.read_text(encoding="utf-8"))
        dc = raw.get("dflash_config", {})
        inter_sz = int(raw.get("intermediate_size", inter_sz))
        cfg = MonarchMLPDFlash2Config(
            hidden_size=int(raw.get("hidden_size", cfg.hidden_size)),
            num_hidden_layers=int(raw.get("num_hidden_layers", cfg.num_hidden_layers)),
            num_attention_heads=int(raw.get("num_attention_heads", cfg.num_attention_heads)),
            num_key_value_heads=int(raw.get("num_key_value_heads", cfg.num_key_value_heads)),
            head_dim=int(raw.get("head_dim", cfg.head_dim)),
            vocab_size=int(raw.get("vocab_size", cfg.vocab_size)),
            block_size=int(dc.get("block_size", cfg.block_size)),
            mask_token_id=int(dc.get("mask_token_id", cfg.mask_token_id)),
            target_layer_ids=tuple(dc.get("target_layer_ids", cfg.target_layer_ids)),
            conv_kernel_size=int(dc.get("conv_kernel_size", cfg.conv_kernel_size)),
            conv_group_size=int(dc.get("conv_group_size", cfg.conv_group_size)),
            selector_rank=int(dc.get("selector_rank", cfg.selector_rank)),
            selector_top_k=int(dc.get("selector_top_k", cfg.selector_top_k)),
            rms_norm_eps=float(raw.get("rms_norm_eps", cfg.rms_norm_eps)),
            rope_theta=float(raw.get("rope_parameters", {}).get("rope_theta", cfg.rope_theta)),
            sliding_window=int(raw.get("sliding_window", cfg.sliding_window)),
            output_multiplier=float(dc.get("output_multiplier", 1.0)),
            final_logit_softcapping=float(dc.get("final_logit_softcapping", 0.0)),
        )

    model = DenseDFlash2(cfg, intermediate_size=inter_sz)
    load_info = model.load_pretrained_safetensors(st_path)
    model = model.to(device=device, dtype=dtype).eval()
    qinfo = apply_dflash2_quantization(model, quant_mode=quant_mode)
    meta = {"arch": "dense_dflash2_baseline", "safetensors": str(st_path), **load_info}
    return model, meta, qinfo
