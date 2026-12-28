"""Unit tests for `dflash2-prune`: pruning, dual-teacher loss, quantization, safetensors export & lossless parity."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dflash2_prune.benchmark import run_tiny_dflash2_smoke
from dflash2_prune.benchmark_core import compare_many_reports_markdown, logits_to_probs, render_markdown_report
from dflash2_prune.model import (
    CandidateSelector,
    DenseDFlash2,
    MonarchMLPDFlash2,
    MonarchMLPDFlash2Config,
    apply_dflash2_granular_quantization,
    dflash2_rejection_verify,
)
from dflash2_prune.train import run_dflash2_selftest
from scripts.export_gguf import export_dflash2_gguf
from scripts.export_safetensors import export_standard_dflash2


def test_pure_pruned_swiglu_footprint_and_keys() -> None:
    """Verify pure drop-in pruned SwiGLU (`monarch_branches=0, monarch_low_rank=768`) footprint & schema."""
    with torch.device("meta"):
        m = MonarchMLPDFlash2(MonarchMLPDFlash2Config(monarch_branches=0, monarch_low_rank=768))
    fp = m.footprint_mib()
    assert fp["mlp_f16_mib"] == 0.0
    assert abs(fp["mlp_low_rank_q4_mib"] - 41.13) < 0.2, f"Unexpected pruned MLP size: {fp}"
    assert fp["total_q4_0_est_mib"] < 465.0, f"Unexpected pure pruned Q4 total: {fp}"


def test_dense_dflash2_81_key_schema() -> None:
    with torch.device("meta"):
        dense = DenseDFlash2(MonarchMLPDFlash2Config(), intermediate_size=19968)
    assert len(dense.state_dict()) == 81


def test_safetensors_dropin_export_roundtrip() -> None:
    """Verify exporting a hybrid `.pt` strips Monarch and passes 100% exact 81/81 standard DFlash 2 reload."""
    torch.manual_seed(7)
    cfg = MonarchMLPDFlash2Config(
        hidden_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, vocab_size=256, block_size=8, mask_token_id=255,
        target_layer_ids=(0, 1), conv_group_size=16, selector_rank=32, selector_top_k=8,
        monarch_branches=2, monarch_low_rank=64, max_rope=256,
    )
    m = MonarchMLPDFlash2(cfg).eval()
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "tiny_hybrid.pt"
        out_dir = Path(td) / "exported"
        torch.save({"arch": "monarch_mlp_dflash2", "config": cfg.__dict__, "state_dict": m.state_dict()}, ckpt_p)
        res = export_standard_dflash2(ckpt_p, out_dir, verify=True)
        assert res["status"] == "PASS"
        assert res["dropped_monarch_tensors"] == 8  # 2 layers x 4 Monarch tensors
        assert res["intermediate_size"] == 64
        assert (out_dir / "model.safetensors").exists() and (out_dir / "config.json").exists()
        gguf_out = Path(td) / "tiny_dflash2.gguf"
        gres = export_dflash2_gguf(out_dir, gguf_out, quant="q4_0_q8_sel", verify=True)
        assert gres["status"] == "OK" and gres["verified"] is True and gres["intermediate_size"] == 64


def test_granular_quantizers_q8_q4_q3_q2() -> None:
    torch.manual_seed(11)
    cfg = MonarchMLPDFlash2Config(
        hidden_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, vocab_size=256, block_size=8, mask_token_id=255,
        target_layer_ids=(0, 1), conv_group_size=16, selector_rank=32, selector_top_k=8,
        monarch_branches=0, monarch_low_rank=64, max_rope=256,
    )
    m = MonarchMLPDFlash2(cfg).eval()
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    prev_rmse = -1.0
    for q in ("q8_0", "q4_0", "q3_0", "q2_0"):
        m.load_state_dict(sd)
        qi = apply_dflash2_granular_quantization(m, linear_quant=q, selector_quant="q8_0", monarch_quant="bf16")
        assert qi["linear_rmse"] >= prev_rmse, f"Expected monotonic RMSE across {q}: {qi}"
        prev_rmse = qi["linear_rmse"]


def test_lossless_rejection_sampling() -> None:
    """Verify stochastic rejection sampling matches exact target distribution (top_p=1.0, top_p=0.85, and multi-token gamma=3)."""
    torch.manual_seed(2026)
    v_full = 12
    cand_ids = torch.tensor([[[0, 2, 5, 7]]], dtype=torch.long)
    tgt_lg0 = torch.tensor([1.0, 0.9, 0.6, 0.4, 0.2, 0.8, -0.2, 0.5, 0.3, 0.1, -0.4, -0.5])
    q_cand = torch.tensor([[[0.45, 0.25, 0.20, 0.10]]], dtype=torch.float32)

    for top_p in (1.0, 0.85):
        p0 = logits_to_probs(tgt_lg0, temperature=0.8, top_p=top_p)
        p1 = logits_to_probs(torch.zeros(v_full), temperature=0.8, top_p=top_p)
        tgt_probs = torch.stack([p0, p1], dim=0).unsqueeze(0)
        gen = torch.Generator()
        gen.manual_seed(555 if top_p == 1.0 else 777)
        counts = torch.zeros(v_full, dtype=torch.float64)
        n_trials = 30000
        for _ in range(n_trials):
            idx = int(torch.multinomial(q_cand[0, 0], 1, generator=gen).item())
            d_tok = cand_ids[:, :, idx]
            n_acc, bonus = dflash2_rejection_verify(d_tok, tgt_probs, q_cand, cand_ids, temperature=0.8, generator=gen)
            counts[int(d_tok[0, 0].item()) if n_acc == 1 else bonus] += 1.0
        tv = 0.5 * float(((counts / n_trials).float() - p0).abs().sum().item())
        assert tv < 0.015, f"Rejection sampling TV distance too high (top_p={top_p}): {tv:.4f}"

    # Multi-token (gamma=3) prefix distribution check: verify both pos 0 and conditional pos 1 match exact target
    gamma = 3
    v_small = 6
    c_ids = torch.tensor([[[0, 1, 2], [1, 2, 3], [2, 3, 4]]], dtype=torch.long)
    q_multi = torch.tensor([[[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.6, 0.2, 0.2]]], dtype=torch.float32)
    p_steps = torch.stack([
        logits_to_probs(torch.tensor([1.2, 0.4, 0.8, -0.1, 0.2, -0.5]), temperature=0.9, top_p=0.9),
        logits_to_probs(torch.tensor([0.1, 1.1, 0.5, 0.7, -0.2, 0.0]), temperature=0.9, top_p=0.9),
        logits_to_probs(torch.tensor([-0.3, 0.2, 1.0, 0.6, 0.9, 0.1]), temperature=0.9, top_p=0.9),
        logits_to_probs(torch.zeros(v_small), temperature=0.9, top_p=0.9),
    ], dim=0).unsqueeze(0)
    gen = torch.Generator()
    gen.manual_seed(999)
    cnt0 = torch.zeros(v_small, dtype=torch.float64)
    cnt1_given_acc0 = torch.zeros(v_small, dtype=torch.float64)
    n_acc0_hits = 0
    for _ in range(30000):
        idxs = [int(torch.multinomial(q_multi[0, j], 1, generator=gen).item()) for j in range(gamma)]
        d_toks = torch.tensor([[c_ids[0, j, idxs[j]].item() for j in range(gamma)]], dtype=torch.long)
        n_acc, bonus = dflash2_rejection_verify(d_toks, p_steps, q_multi, c_ids, temperature=0.9, generator=gen)
        emitted = d_toks[0, :n_acc].tolist() + [bonus]
        cnt0[emitted[0]] += 1.0
        if len(emitted) >= 2:
            cnt1_given_acc0[emitted[1]] += 1.0
            n_acc0_hits += 1
    tv0 = 0.5 * float(((cnt0 / 30000).float() - p_steps[0, 0]).abs().sum().item())
    tv1 = 0.5 * float(((cnt1_given_acc0 / max(1, n_acc0_hits)).float() - p_steps[0, 1]).abs().sum().item())
    assert tv0 < 0.015 and tv1 < 0.02, f"Multi-token rejection TV too high: tv0={tv0:.4f}, tv1={tv1:.4f}"


def test_selftest_and_tiny_smoke() -> None:
    res = run_dflash2_selftest()
    assert res["status"] == "PASS"
    rep_d = run_tiny_dflash2_smoke(option="dense", quant_mode="q4_0")
    rep_b = run_tiny_dflash2_smoke(option="b", quant_mode="q4_0")
    for rep in (rep_d, rep_b):
        for r in rep["rows"]:
            if r["temperature"] <= 0.0:
                assert r["exact_verifier_parity"] == 1.0
                assert r["seq_match_vs_1tok_gemv"] is not None
            else:
                assert r["exact_verifier_parity"] is None
                assert r["seq_match_vs_1tok_gemv"] is None
            assert r["target_shortlist_coverage"] == 1.0
    md = compare_many_reports_markdown([rep_d, rep_b], ["dense", "pruned"])
    assert "Summary Rollup" in md and "Clock Stability Audit" in render_markdown_report(rep_b)


if __name__ == "__main__":
    test_pure_pruned_swiglu_footprint_and_keys()
    print("[PASS] test_pure_pruned_swiglu_footprint_and_keys")
    test_dense_dflash2_81_key_schema()
    print("[PASS] test_dense_dflash2_81_key_schema")
    test_safetensors_dropin_export_roundtrip()
    print("[PASS] test_safetensors_dropin_export_roundtrip")
    test_granular_quantizers_q8_q4_q3_q2()
    print("[PASS] test_granular_quantizers_q8_q4_q3_q2")
    test_lossless_rejection_sampling()
    print("[PASS] test_lossless_rejection_sampling")
    test_selftest_and_tiny_smoke()
    print("[PASS] test_selftest_and_tiny_smoke")
    print("ALL DFLASH2-PRUNE TESTS PASSED!")
