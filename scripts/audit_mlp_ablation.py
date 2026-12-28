#!/usr/bin/env python3
"""Pure-CPU ablation audit: measures exact output share of Monarch vs pruned SwiGLU in hybrid checkpoints."""
from __future__ import annotations

import argparse
import sys

REPO_ROOT = Path = __import__("pathlib").Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F

from dflash2_prune.model import MonarchMLPDFlash2, MonarchMLPDFlash2Config
from dflash2_prune.quant import roundtrip_q4_0


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Monarch vs pruned SwiGLU output share per layer (CPU)")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg_d = dict(ckpt["config"])
    cfg_d["target_layer_ids"] = tuple(cfg_d["target_layer_ids"])
    model = MonarchMLPDFlash2(MonarchMLPDFlash2Config(**cfg_d)).eval()
    model.load_state_dict(ckpt["state_dict"], strict=False)

    torch.manual_seed(args.seed)
    d = model.cfg.hidden_size
    x_unit = torch.randn(args.batch_size, d, dtype=torch.float32)
    x_unit = x_unit / x_unit.pow(2).mean(dim=-1, keepdim=True).sqrt()

    print(f"{'Layer':<6} | {'||mon||':>9} | {'||lr||':>9} | {'||tot||':>9} | {'mon_share':>9} | {'cos(m,lr)':>9} | {'cos(tot,lr)':>11} | {'Q4_mon_rel_err':>14}")
    print("-" * 98)
    with torch.no_grad():
        for i, lyr in enumerate(model.layers):
            x = x_unit * lyr.post_attention_layernorm.weight.float()
            mlp = lyr.mlp
            assert mlp.num_branches > 0 and mlp.lr_gate is not None, "Audit requires a hybrid Monarch + pruned-SwiGLU checkpoint."
            xf = x.reshape(-1, mlp.g1, mlp.g2)
            hv = F.silu(torch.einsum("ngk,bgkj->bngj", xf, mlp.v1.float()))
            val = torch.einsum("bnjg,bjgm->bnjm", hv.transpose(2, 3), mlp.v2.float()).transpose(2, 3)
            hg = torch.einsum("ngk,bgkj->bngj", xf, mlp.g1_w.float())
            gate = torch.sigmoid(torch.einsum("bnjg,bjgm->bnjm", hg.transpose(2, 3), mlp.g2_w.float()).transpose(2, 3))
            y_mon = (val * gate).sum(dim=0).contiguous().reshape_as(x)

            y_lr = F.linear(
                F.silu(F.linear(x, mlp.lr_gate.weight.float())) * F.linear(x, mlp.lr_up.weight.float()),
                mlp.lr_down.weight.float(),
            )
            y_tot = y_mon + y_lr

            v1_q, _, _ = roundtrip_q4_0(mlp.v1.float().reshape(-1, 32))
            v2_q, _, _ = roundtrip_q4_0(mlp.v2.float().reshape(-1, 32))
            g1_q, _, _ = roundtrip_q4_0(mlp.g1_w.float().reshape(-1, 32))
            g2_q, _, _ = roundtrip_q4_0(mlp.g2_w.float().reshape(-1, 32))
            hvq = F.silu(torch.einsum("ngk,bgkj->bngj", xf, v1_q.reshape_as(mlp.v1)))
            valq = torch.einsum("bnjg,bjgm->bnjm", hvq.transpose(2, 3), v2_q.reshape_as(mlp.v2)).transpose(2, 3)
            hgq = torch.einsum("ngk,bgkj->bngj", xf, g1_q.reshape_as(mlp.g1_w))
            gateq = torch.sigmoid(torch.einsum("bnjg,bjgm->bnjm", hgq.transpose(2, 3), g2_q.reshape_as(mlp.g2_w)).transpose(2, 3))
            y_mon_q = (valq * gateq).sum(dim=0).contiguous().reshape_as(x)

            nm = float(y_mon.norm(dim=-1).mean().item())
            nl = float(y_lr.norm(dim=-1).mean().item())
            nt = float(y_tot.norm(dim=-1).mean().item())
            mon_share = nm / max(1e-9, nm + nl)
            cos_ml = float(F.cosine_similarity(y_mon, y_lr, dim=-1).mean().item())
            cos_tl = float(F.cosine_similarity(y_tot, y_lr, dim=-1).mean().item())
            q4_rel = float((y_mon - y_mon_q).norm(dim=-1).mean().item() / max(1e-9, nt))
            print(f"L{i:<5} | {nm:9.3f} | {nl:9.3f} | {nt:9.3f} | {mon_share*100:8.1f}% | {cos_ml:9.4f} | {cos_tl:11.4f} | {q4_rel*100:13.2f}%")


if __name__ == "__main__":
    main()
