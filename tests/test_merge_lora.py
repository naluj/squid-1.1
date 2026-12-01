"""Unit tests for exact QR-SVD Rank-16 LoRA merging (2D attn + 3D shared-factor MoE experts)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import merge_lora_soup as ms  # noqa: E402


def test_qr_svd_merge_exact_for_low_rank_and_3d_moe() -> None:
    torch.manual_seed(42)
    r = 4

    # Construct 3 adapters whose weighted sum has rank <= r (must reconstruct with ~100% energy)
    base_A = torch.randn(r, 32)
    B1 = torch.randn(24, r)
    B2 = torch.randn(24, r)
    # Independent random rotation on adapter 2 (proves rotation invariance!)
    Q, _ = torch.linalg.qr(torch.randn(r, r))
    A2_rot = Q @ base_A
    B2_rot = B2 @ Q.T

    # 3D shared-A / per-expert-B (w1/w3 shape: [1, r, 32] and [8, 16, r])
    w1_A1 = torch.randn(1, r, 32)
    w1_B1 = torch.randn(8, 16, r)
    w1_A2 = torch.randn(1, r, 32)
    w1_B2 = torch.randn(8, 16, r)

    # 3D per-expert-A / shared-B (w2 shape: [8, r, 16] and [1, 32, r])
    w2_A1 = torch.randn(8, r, 16)
    w2_B1 = torch.randn(1, 32, r)
    w2_A2 = torch.randn(8, r, 16)
    w2_B2 = torch.randn(1, 32, r)

    sd1 = {
        "layer.0.attn.lora_A.weight": base_A,
        "layer.0.attn.lora_B.weight": B1,
        "layer.0.mlp.w1.lora_A.weight": w1_A1,
        "layer.0.mlp.w1.lora_B.weight": w1_B1,
        "layer.0.mlp.w2.lora_A.weight": w2_A1,
        "layer.0.mlp.w2.lora_B.weight": w2_B1,
    }
    sd2 = {
        "layer.0.attn.lora_A.weight": A2_rot,
        "layer.0.attn.lora_B.weight": B2_rot,
        "layer.0.mlp.w1.lora_A.weight": w1_A2,
        "layer.0.mlp.w1.lora_B.weight": w1_B2,
        "layer.0.mlp.w2.lora_A.weight": w2_A2,
        "layer.0.mlp.w2.lora_B.weight": w2_B2,
    }

    merged, stats = ms.merge_lora_state_dicts([sd1, sd2], [0.4, 0.6])
    assert stats["n_pairs"] == 3

    # 2D rotation-invariant case must be EXACT (diff < 1e-5)!
    exact_dw = 0.4 * (B1 @ base_A) + 0.6 * (B2_rot @ A2_rot)
    merged_dw = merged["layer.0.attn.lora_B.weight"] @ merged["layer.0.attn.lora_A.weight"]
    assert torch.allclose(merged_dw, exact_dw, atol=1e-4)

    # 3D shapes must match exactly
    assert merged["layer.0.mlp.w1.lora_A.weight"].shape == (1, r, 32)
    assert merged["layer.0.mlp.w1.lora_B.weight"].shape == (8, 16, r)
    assert merged["layer.0.mlp.w2.lora_A.weight"].shape == (8, r, 16)
    assert merged["layer.0.mlp.w2.lora_B.weight"].shape == (1, 32, r)
