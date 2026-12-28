"""Standalone text-only loader for `meta-models/Muse-Glimmer-1.5-30B`.

Skips the ~1.8B ViT-G/14 vision encoder, adapter, and projector at load time so only the
27.85B text model (~55.7 GB bf16) enters VRAM, allowing single-H100 (80 GB) drafter training.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def glimmer_apply_logit_postproc(logits: torch.Tensor, text_cfg: Any) -> torch.Tensor:
    """Exact Muse-Glimmer logit scaling (`output_multiplier`) + tanh softcapping."""
    mult = getattr(text_cfg, "output_multiplier", None)
    if mult is not None:
        logits = logits * float(mult)
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    if softcap is not None and float(softcap) > 0.0:
        sc = float(softcap)
        logits = torch.tanh(logits / sc) * sc
    return logits


def glimmer_lm_head_logits(
    lm_head: nn.Linear,
    hidden_states: torch.Tensor,
    text_cfg: Any,
    *,
    cast_fp32: bool = False,
) -> torch.Tensor:
    """Compute exact Glimmer logits (`lm_head -> output_multiplier -> tanh softcap`)."""
    logits = lm_head(hidden_states)
    if cast_fp32:
        logits = logits.float()
    return glimmer_apply_logit_postproc(logits, text_cfg)


class MuseGlimmerTextCausalLM(nn.Module):
    """Lightweight text-only CausalLM wrapper around `MuseGlimmerTextModel` + `lm_head`."""

    def __init__(self, text_config: Any) -> None:
        super().__init__()
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

        self.config = text_config
        self.model = MuseGlimmerTextModel(text_config)
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> Any:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            **kwargs,
        )
        logits = glimmer_lm_head_logits(self.lm_head, out.last_hidden_state, self.config, cast_fp32=False)
        return dataclasses.make_dataclass("GlimmerTextOut", [("logits", Any), ("last_hidden_state", Any)])(
            logits=logits,
            last_hidden_state=out.last_hidden_state,
        )


def load_glimmer_text_only_from_pretrained(
    model_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> tuple[MuseGlimmerTextCausalLM, dict[str, Any]]:
    """Stream ONLY language-model safetensors (`model.language_model.*` + `lm_head.*`) onto GPU."""
    from safetensors import safe_open
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig, MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel  # noqa: F401

    root = Path(model_path)
    cfg_raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if "text_config" in cfg_raw:
        text_cfg = MuseGlimmerConfig.from_pretrained(str(root)).text_config
    else:
        text_cfg = MuseGlimmerTextConfig.from_pretrained(str(root))

    with torch.device("meta"):
        model = MuseGlimmerTextCausalLM(text_cfg)

    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = root / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No safetensors index or weights found in {root}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    key_to_shard: dict[str, tuple[str, str]] = {}
    skipped_vision = 0
    for ckpt_k, shard_name in weight_map.items():
        if ckpt_k.startswith("model.language_model."):
            dst_k = "model." + ckpt_k[len("model.language_model.") :]
            key_to_shard[dst_k] = (shard_name, ckpt_k)
        elif ckpt_k.startswith(("lm_head.", "model.embed_tokens.", "model.layers.", "model.norm.")):
            key_to_shard[ckpt_k] = (shard_name, ckpt_k)
        else:
            skipped_vision += 1

    persistent_expected = {k for k, _ in model.named_parameters()}
    missing = sorted(persistent_expected - set(key_to_shard.keys()))
    if missing:
        raise KeyError(f"Missing text parameters in {root}: {missing[:10]} (total {len(missing)})")

    target_dev = torch.device(device)
    model.to(dtype=dtype)
    model.to_empty(device=target_dev)
    inv_freq, attn_scaling = model.model.rotary_emb.compute_default_rope_parameters(text_cfg)
    model.model.rotary_emb.inv_freq = inv_freq.to(device=target_dev)
    model.model.rotary_emb.original_inv_freq = inv_freq.clone().to(device=target_dev)
    model.model.rotary_emb.attention_scaling = attn_scaling

    expected_keys = set(model.state_dict().keys())
    shard_groups: dict[str, list[tuple[str, str]]] = {}
    for dst_k, (shard_name, ckpt_k) in key_to_shard.items():
        if dst_k in expected_keys:
            shard_groups.setdefault(shard_name, []).append((dst_k, ckpt_k))

    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())
    loaded_tensors = 0
    loaded_params = 0
    with torch.no_grad():
        for shard_name, pairs in sorted(shard_groups.items()):
            with safe_open(str(root / shard_name), framework="pt", device="cpu") as f:
                for dst_k, ckpt_k in pairs:
                    t = f.get_tensor(ckpt_k)
                    if dst_k in param_map:
                        param_map[dst_k].copy_(t)
                        loaded_params += int(t.numel())
                    elif dst_k in buf_map:
                        buf_map[dst_k].copy_(t)
                    del t
                    loaded_tensors += 1

    model.eval()
    return model, {
        "model_path": str(root),
        "loaded_tensors": loaded_tensors,
        "loaded_params_billions": round(loaded_params / 1e9, 4),
        "skipped_vision_tensors": skipped_vision,
    }


def make_tiny_glimmer_text_model(
    *,
    num_layers: int = 4,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 512,
    sliding_window: int = 32,
    seed: int = 7,
) -> MuseGlimmerTextCausalLM:
    """Create a tiny random `MuseGlimmerTextCausalLM` with exact `[local, local, local, global]` layers."""
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

    torch.manual_seed(seed)
    cfg = MuseGlimmerTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        max_position_embeddings=2048,
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        bos_token_id=max(0, int(vocab_size) - 3),
        eos_token_id=max(0, int(vocab_size) - 2),
        pad_token_id=max(0, int(vocab_size) - 1),
    )
    return MuseGlimmerTextCausalLM(cfg).eval()
