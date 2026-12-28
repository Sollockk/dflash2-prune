"""RoPE, KV-cache cropping, and exact GGML block-32 quantization round-trip helpers (`Q8_0`, `Q4_0`, `Q3_0`, `Q2_0`)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_rope_cache(max_len: int, head_dim: int, device: torch.device, theta: float = 500000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    c = cos.to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin.to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def crop_glimmer_cache(cache: Any, keep_len: int) -> Any:
    """Crop HuggingFace `DynamicCache` / `DynamicSlidingWindowLayer` cleanly back to `keep_len`."""
    if cache is None:
        return None
    cur_len = cache.get_seq_length()
    if cur_len <= keep_len:
        return cache
    if hasattr(cache, "crop"):
        try:
            cache.crop(keep_len)
            if cache.get_seq_length() == keep_len:
                return cache
        except Exception:
            pass
        try:
            cache.crop(-(cur_len - keep_len))
            if cache.get_seq_length() == keep_len:
                return cache
        except Exception:
            pass
    if hasattr(cache, "layers"):
        for lyr in cache.layers:
            if getattr(lyr, "keys", None) is not None:
                lyr.keys = lyr.keys[:, :, :keep_len, :].contiguous()
                lyr.values = lyr.values[:, :, :keep_len, :].contiguous()
                if hasattr(lyr, "cumulative_length") and lyr.cumulative_length is not None:
                    lyr.cumulative_length = keep_len
    elif hasattr(cache, "key_cache"):
        for i in range(len(cache.key_cache)):
            if cache.key_cache[i] is not None:
                cache.key_cache[i] = cache.key_cache[i][:, :, :keep_len, :].contiguous()
                cache.value_cache[i] = cache.value_cache[i][:, :, :keep_len, :].contiguous()
    return cache


def roundtrip_q8_0(weight: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Exact GGML block-32 `Q8_0` quantize -> dequantize round-trip (`8.5` bpp)."""
    orig_shape = weight.shape
    orig_dtype = weight.dtype
    orig_dev = weight.device
    flat = np.ascontiguousarray(weight.detach().float().cpu().numpy(), dtype=np.float32).reshape(-1)
    assert flat.size % 32 == 0, f"Q8_0 requires numel % 32 == 0, got {flat.size}"
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / 127.0).astype(np.float16)
    sc_f32 = scales.astype(np.float32)
    inv = np.divide(1.0, sc_f32, out=np.zeros_like(sc_f32), where=sc_f32 > 0.0)[:, None]
    qs = np.clip(np.round(blocks * inv), -127, 127).astype(np.float32)
    deq = qs * sc_f32[:, None]
    diff = blocks - deq
    max_err = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    t_out = torch.from_numpy(deq.reshape(orig_shape)).to(device=orig_dev, dtype=orig_dtype)
    return t_out, max_err, rmse


def roundtrip_q4_0(weight: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Exact GGML block-32 `Q4_0` quantize -> dequantize round-trip (`4.5` bpp)."""
    orig_shape = weight.shape
    orig_dtype = weight.dtype
    orig_dev = weight.device
    flat = np.ascontiguousarray(weight.detach().float().cpu().numpy(), dtype=np.float32).reshape(-1)
    assert flat.size % 32 == 0, f"Q4_0 requires numel % 32 == 0, got {flat.size}"
    blocks = flat.reshape(-1, 32)
    idx = np.argmax(np.abs(blocks), axis=1)
    max_signed = blocks[np.arange(blocks.shape[0]), idx]
    d = (max_signed / -8.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 != 0.0)[:, None]
    q = np.clip(np.trunc(blocks * inv + 8.5), 0, 15).astype(np.float32)
    deq = (q - 8.0) * d_f32[:, None]
    diff = blocks - deq
    max_err = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    t_out = torch.from_numpy(deq.reshape(orig_shape)).to(device=orig_dev, dtype=orig_dtype)
    return t_out, max_err, rmse


@torch.no_grad()
def roundtrip_q3_0(w: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Block-32 symmetric 3-bit quantization (`q in [-4, 3]`, `3.5` bpp incl. fp16 scale)."""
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
    """Block-32 affine uniform 2-bit quantization (`q in {0, 1, 2, 3}`, `3.0` bpp incl. fp16 min+scale)."""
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


class BitLinear158(nn.Module):
    """Per-row absmean STE 1.58-bit ternary linear layer (optional ablation utility)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self._frozen_ternary: bool = False

    @staticmethod
    def quantize_ternary(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = w.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        trits = torch.clamp(torch.round(w / scale), -1.0, 1.0)
        return trits, scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._frozen_ternary:
            return F.linear(x, self.weight.to(dtype=x.dtype))
        trits, scale = self.quantize_ternary(self.weight)
        w_q = trits * scale
        return F.linear(x, (self.weight + (w_q - self.weight).detach()).to(dtype=x.dtype))

    @torch.no_grad()
    def freeze_ternary_inplace(self) -> float:
        trits, scale = self.quantize_ternary(self.weight.float())
        scale = scale.to(torch.float16).float()
        self.weight.copy_((trits * scale).to(dtype=self.weight.dtype))
        self._frozen_ternary = True
        return float((trits == 0).float().mean().item())
