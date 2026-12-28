#!/usr/bin/env python3
"""Export a pruned DFlash 2 `.pt` checkpoint to 100% standard drop-in `model.safetensors` + `config.json`.

Strips any optional Monarch ablation branch (`v1/v2/g1_w/g2_w`) and maps:
  - `layers.{i}.mlp.lr_gate.weight` -> `layers.{i}.mlp.gate_proj.weight`
  - `layers.{i}.mlp.lr_up.weight`   -> `layers.{i}.mlp.up_proj.weight`
  - `layers.{i}.mlp.lr_down.weight` -> `layers.{i}.mlp.down_proj.weight`
  - `candidate_selector.{predecessor,successor}_codebook.weight` -> `candidate_selector.{predecessor,successor}_codebook`

The resulting directory has the exact 81/81 tensor schema of `meta-models/Muse-Glimmer-1.5-30B-assistant`
with `"intermediate_size": <pruned_width>` (e.g. `768` instead of `19968`) — zero custom kernels required,
ready to upload to Hugging Face Hub or load in `z-lab/dflash`, `vLLM`, `SGLang`, or `llama.cpp`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from safetensors.torch import save_file

from dflash2_prune.model import load_dflash2_baseline


def export_standard_dflash2(
    ckpt_path: Path,
    out_dir: Path,
    *,
    base_config_path: Path | None = None,
    verify: bool = True,
) -> dict[str, object]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    sd = ckpt["state_dict"]

    pruned_width = int(cfg.get("monarch_low_rank", 0))
    assert pruned_width > 0, "Checkpoint must have a pruned SwiGLU branch (`monarch_low_rank > 0`) to export standard DFlash 2."

    out_sd: dict[str, torch.Tensor] = {}
    dropped_monarch = 0
    for k, v in sd.items():
        if any(k.endswith(s) for s in (".mlp.v1", ".mlp.v2", ".mlp.g1_w", ".mlp.g2_w")):
            dropped_monarch += 1
            continue
        dst_k = k
        if ".mlp.lr_gate." in dst_k:
            dst_k = dst_k.replace(".mlp.lr_gate.", ".mlp.gate_proj.")
        elif ".mlp.lr_up." in dst_k:
            dst_k = dst_k.replace(".mlp.lr_up.", ".mlp.up_proj.")
        elif ".mlp.lr_down." in dst_k:
            dst_k = dst_k.replace(".mlp.lr_down.", ".mlp.down_proj.")
        elif dst_k in ("candidate_selector.predecessor_codebook.weight", "candidate_selector.successor_codebook.weight"):
            dst_k = dst_k[: -len(".weight")]
        out_sd[dst_k] = v.detach().to(torch.bfloat16).contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "model.safetensors"
    save_file(out_sd, str(st_path))

    if base_config_path is not None and base_config_path.exists():
        hf_cfg = json.loads(base_config_path.read_text(encoding="utf-8"))
    else:
        hf_cfg = {
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3_dflash",
            "hidden_size": int(cfg.get("hidden_size", 6656)),
            "num_hidden_layers": int(cfg.get("num_hidden_layers", 5)),
            "num_attention_heads": int(cfg.get("num_attention_heads", 32)),
            "num_key_value_heads": int(cfg.get("num_key_value_heads", 8)),
            "head_dim": int(cfg.get("head_dim", 128)),
            "vocab_size": int(cfg.get("vocab_size", 202048)),
            "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
            "sliding_window": int(cfg.get("sliding_window", 2048)),
            "rope_parameters": {"rope_theta": float(cfg.get("rope_theta", 500000.0))},
            "torch_dtype": "bfloat16",
            "dflash_config": {
                "block_size": int(cfg.get("block_size", 16)),
                "mask_token_id": int(cfg.get("mask_token_id", 201818)),
                "target_layer_ids": list(cfg.get("target_layer_ids", [1, 13, 25, 37, 49])),
                "conv_kernel_size": int(cfg.get("conv_kernel_size", 2)),
                "conv_group_size": int(cfg.get("conv_group_size", 16)),
                "selector_rank": int(cfg.get("selector_rank", 256)),
                "selector_top_k": int(cfg.get("selector_top_k", 16)),
            },
        }
    hf_cfg["intermediate_size"] = pruned_width
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")

    verify_meta = None
    if verify:
        _, verify_meta, _ = load_dflash2_baseline(out_dir, device="cpu", dtype=torch.bfloat16, quant_mode="bf16")
        assert verify_meta["loaded_tensors"] == verify_meta["expected_tensors"] == len(out_sd), f"Verify mismatch: {verify_meta}"
        assert not verify_meta["unexpected_keys"], f"Unexpected keys: {verify_meta['unexpected_keys']}"

    size_mib = st_path.stat().st_size / (1024 ** 2)
    return {
        "status": "PASS",
        "out_dir": str(out_dir),
        "safetensors_mib": round(size_mib, 2),
        "exported_tensors": len(out_sd),
        "dropped_monarch_tensors": dropped_monarch,
        "intermediate_size": pruned_width,
        "verify_meta": verify_meta,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export pruned DFlash 2 checkpoint to standard drop-in safetensors + config.json")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--base-config", type=str, default="", help="Optional original teacher config.json to inherit metadata")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    res = export_standard_dflash2(
        Path(args.checkpoint),
        Path(args.out_dir),
        base_config_path=Path(args.base_config) if args.base_config else None,
        verify=not args.no_verify,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
