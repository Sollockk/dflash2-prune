#!/usr/bin/env python3
"""Export a standard DFlash 2 safetensors directory (`config.json` + `model.safetensors`)
into a GGUF v3 file compatible with `strata-glimmer --draft DRAFT.gguf` and `llama.cpp`.

Supports:
  - `--quant bf16`:         Lossless BF16 matrices + F32 norms/conv_base (~1.59 GiB for r=768)
  - `--quant q8_0`:         True packed Q8_0 matrices + F32 norms/conv_base (~867 MiB for r=768)
  - `--quant q4_0_q8_sel`:  True packed Q4_0 dense linears + Q8_0 CandidateSelector + F32 norms/conv_base (~509 MiB for r=768)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

try:
    import gguf
except ImportError:
    # Allow running directly alongside a local llama.cpp / gguf-py checkout.
    for candidate in (
        Path(__file__).resolve().parent.parent.parent / "ik_llama_frankenstein.cpp" / "gguf-py",
        Path(__file__).resolve().parent.parent / "gguf-py",
    ):
        if (candidate / "gguf").is_dir():
            sys.path.insert(0, str(candidate))
            break
    import gguf


GLOBAL_MAP: dict[str, str] = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
}

LAYER_MAP: dict[str, str] = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "attention_conv.base_kernel": "attn_conv_base",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp_conv.base_kernel": "ffn_conv_base",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
}

SELECTOR_CODEBOOKS = {
    "selector_predecessor.weight",
    "selector_successor.weight",
}


def map_hf_to_gguf_name(hf_name: str) -> str:
    if hf_name in GLOBAL_MAP:
        return GLOBAL_MAP[hf_name]
    if hf_name.startswith("layers."):
        parts = hf_name.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit() and parts[2] in LAYER_MAP:
            return f"blk.{int(parts[1])}.{LAYER_MAP[parts[2]]}"
    raise KeyError(f"Unmapped DFlash 2 safetensors key: {hf_name}")


def choose_qtype(gguf_name: str, ndim: int, quant_preset: str) -> gguf.GGMLQuantizationType:
    # Keep 1D norms and 3D conv base kernels in F32 (exact GGUF / strata-glimmer convention).
    if ndim != 2 or gguf_name.endswith("_norm.weight") or gguf_name.endswith("_conv_base"):
        return gguf.GGMLQuantizationType.F32

    if quant_preset == "bf16":
        return gguf.GGMLQuantizationType.BF16
    if quant_preset == "q8_0":
        return gguf.GGMLQuantizationType.Q8_0
    if quant_preset == "q4_0_q8_sel":
        if gguf_name in SELECTOR_CODEBOOKS or gguf_name == "selector_hidden.weight":
            return gguf.GGMLQuantizationType.Q8_0
        return gguf.GGMLQuantizationType.Q4_0
    raise ValueError(f"Unsupported --quant preset: {quant_preset}")


def export_dflash2_gguf(
    model_dir: str | Path,
    out_path: str | Path,
    *,
    quant: str = "q4_0_q8_sel",
    verify: bool = True,
) -> dict[str, Any]:
    model_dir = Path(model_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    df = cfg.get("dflash_config", {})
    rope_theta = float(cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 500000.0)))
    target_layer_ids = [int(x) for x in df.get("target_layer_ids", cfg.get("target_layer_ids", [1, 13, 25, 37, 49]))]
    # GGUF dflash.target_layers uses 1-indexed layer outputs (HF target_layer_ids + 1), matching Strata & llama.cpp.
    gguf_target_layers = [x + 1 for x in target_layer_ids]

    writer = gguf.GGUFWriter(str(out_path), arch="dflash")
    writer.add_name(model_dir.name)
    writer.add_type(gguf.GGUFType.MODEL)

    # Core architecture metadata read by strata-glimmer (`glimmer_model.hpp::load_draft`) and llama.cpp
    writer.add_uint32("dflash.block_count", int(cfg["num_hidden_layers"]))
    writer.add_uint32("dflash.embedding_length", int(cfg["hidden_size"]))
    writer.add_uint32("dflash.feed_forward_length", int(cfg["intermediate_size"]))
    writer.add_uint32("dflash.attention.head_count", int(cfg["num_attention_heads"]))
    writer.add_uint32("dflash.attention.head_count_kv", int(cfg["num_key_value_heads"]))
    writer.add_uint32("dflash.attention.key_length", int(cfg.get("head_dim", 128)))
    writer.add_uint32("dflash.attention.value_length", int(cfg.get("head_dim", 128)))
    writer.add_uint32("dflash.attention.sliding_window", int(cfg.get("sliding_window", 2048)))
    writer.add_uint32("dflash.block_size", int(df.get("block_size", cfg.get("block_size", 16))))
    writer.add_uint32("dflash.conv_kernel_size", int(df.get("conv_kernel_size", 2)))
    writer.add_uint32("dflash.conv_group_size", int(df.get("conv_group_size", 16)))
    writer.add_uint32("dflash.selector_rank", int(df.get("selector_rank", 256)))
    writer.add_uint32("dflash.selector_top_k", int(df.get("selector_top_k", 16)))
    writer.add_uint32("tokenizer.ggml.mask_token_id", int(df.get("mask_token_id", 201818)))
    writer.add_float32("dflash.attention.layer_norm_rms_epsilon", float(cfg.get("rms_norm_eps", 1e-5)))
    writer.add_float32("dflash.rope.freq_base", rope_theta)
    writer.add_float32("dflash.logit_scale", float(cfg.get("output_multiplier", 1.0)))
    writer.add_float32("dflash.final_logit_softcapping", float(cfg.get("final_logit_softcapping", 0.0)))
    writer.add_key_value(
        "dflash.target_layers",
        gguf_target_layers,
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.UINT32,
    )

    if quant == "bf16":
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    elif quant == "q8_0":
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    elif quant == "q4_0_q8_sel":
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_0)

    sf_path = model_dir / "model.safetensors"
    qtype_counts: dict[str, int] = {}
    tensor_count = 0

    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        hf_keys = sorted(f.keys())
        for hf_k in hf_keys:
            gguf_k = map_hf_to_gguf_name(hf_k)
            t = f.get_tensor(hf_k).to(torch.float32).contiguous()
            arr = t.numpy()
            qt = choose_qtype(gguf_k, arr.ndim, quant)
            qtype_counts[qt.name] = qtype_counts.get(qt.name, 0) + 1

            if qt == gguf.GGMLQuantizationType.F32:
                writer.add_tensor(gguf_k, arr, raw_dtype=qt)
            else:
                qdata = gguf.quants.quantize(arr, qt)
                writer.add_tensor(gguf_k, qdata, raw_dtype=qt)
            tensor_count += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mib = out_path.stat().st_size / (1024 * 1024)
    summary: dict[str, Any] = {
        "status": "OK",
        "out_path": str(out_path),
        "quant": quant,
        "tensors": tensor_count,
        "qtype_counts": qtype_counts,
        "size_mib": round(size_mib, 2),
        "intermediate_size": int(cfg["intermediate_size"]),
        "target_layers": gguf_target_layers,
    }

    if verify:
        reader = gguf.GGUFReader(str(out_path), mode="r")
        arch_field = reader.get_field("general.architecture")
        assert arch_field is not None and bytes(arch_field.parts[-1]).decode("utf-8") == "dflash"
        n_ff_field = reader.get_field("dflash.feed_forward_length")
        assert n_ff_field is not None and int(n_ff_field.parts[-1][0]) == int(cfg["intermediate_size"])
        assert len(reader.tensors) == tensor_count, f"Expected {tensor_count} tensors, found {len(reader.tensors)}"

        by_name = {t.name: t for t in reader.tensors}
        # Verify key shapes match strata-glimmer (`glimmer_model.hpp::load_draft`) reversed-dim expectations
        h = int(cfg["hidden_size"])
        ff = int(cfg["intermediate_size"])
        v = int(cfg["vocab_size"])
        sr = int(df.get("selector_rank", 256))
        assert tuple(int(d) for d in by_name["fc.weight"].shape) == (len(gguf_target_layers) * h, h)
        assert tuple(int(d) for d in by_name["selector_predecessor.weight"].shape) == (sr, v)
        assert tuple(int(d) for d in by_name["selector_successor.weight"].shape) == (sr, v)
        assert tuple(int(d) for d in by_name["blk.0.ffn_gate.weight"].shape) == (h, ff)
        assert tuple(int(d) for d in by_name["blk.0.ffn_down.weight"].shape) == (ff, h)
        assert int(np.prod(by_name["blk.0.attn_conv_base"].shape)) == 4 * h

        # Spot-check finite dequantization on a pruned MLP tensor and selector codebook
        for spot in ("blk.0.ffn_gate.weight", "selector_predecessor.weight", "blk.0.attn_conv_base"):
            ti = by_name[spot]
            dq = gguf.quants.dequantize(ti.data, ti.tensor_type)
            assert np.isfinite(dq).all(), f"Non-finite values after dequantizing {spot}"
        summary["verified"] = True

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert DFlash 2 safetensors dir to Strata/llama.cpp GGUF")
    ap.add_argument("--model-dir", type=str, required=True, help="Dir containing config.json + model.safetensors")
    ap.add_argument("--out", type=str, required=True, help="Output .gguf file path")
    ap.add_argument(
        "--quant",
        type=str,
        choices=["bf16", "q8_0", "q4_0_q8_sel"],
        default="q4_0_q8_sel",
        help="Quantization preset (default: q4_0_q8_sel = ~509 MiB native packed Q4_0 linears + Q8_0 selector)",
    )
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    res = export_dflash2_gguf(args.model_dir, args.out, quant=args.quant, verify=not args.no_verify)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
