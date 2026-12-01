"""End-to-end mock PyTorch test of train_inkling_g4 scoring, calibration, and training loss."""
from __future__ import annotations

import torch
import torch.nn as nn

from decisions.loss import candidate_decision_loss, symmetry_js_loss
from decisions.metrics import TemperatureCalibrator, evaluate_predictions, evaluate_symmetry_pairs
from decisions.schema import OPTION_LETTERS, DecisionExample
from decisions.train_inkling_g4 import (
    encode_decision_prompt,
    resolve_option_token_ids,
    run_full_eval,
)


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if len(text) == 1 and text in OPTION_LETTERS:
            return [100 + OPTION_LETTERS.index(text)]
        # Simple deterministic byte tokenizer shifted away from option range
        return [min(ord(c) % 90, 89) for c in text[:64]] or [1]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


class _DummyCausalLM(nn.Module):
    def __init__(self, vocab: int = 160, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, vocab)

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int | None = None, use_cache: bool = False):
        h = self.emb(input_ids).mean(dim=1, keepdim=True)
        logits = self.proj(h)

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        return o


def test_train_inkling_g4_eval_and_loss_pipeline() -> None:
    torch.manual_seed(0)
    tok = _DummyTokenizer()
    model = _DummyCausalLM()
    opt_map = resolve_option_token_ids(tok)
    assert len(opt_map) == 26

    jb = [
        DecisionExample(f"jb{i}", f"jevbench_{tier}", "eval", "choice", f"state {i}", f"q {i}", ["a", "b", "c"], i % 3)
        for i, tier in enumerate(["original", "easy", "hard"] * 4)
    ]
    tr = [
        DecisionExample(f"tr{i}", "mmlu", "eval", "noul", f"tr state {i}", f"tr q {i}", ["no", "yes"], i % 2)
        for i in range(12)
    ]
    cal = [
        DecisionExample(f"c{i}", "cal", "calibration", "choice", f"cal {i}", f"q {i}", ["x", "y"], i % 2)
        for i in range(12)
    ]
    sym = [
        {
            "a": jb[0].to_dict(),
            "b": DecisionExample("jb0__sym", "jevbench_original", "eval", "choice", "state 0", "q 0", ["c", "a", "b"], 1).to_dict(),
            "perm": [2, 0, 1],
        }
    ]

    res = run_full_eval(model, tok, opt_map, jb, tr, cal, sym, max_seq_len=128, use_chat_template=False, tag="unit")
    assert "calibrated" in res and "raw" in res
    assert res["calibrated"]["jevbench_231"]["n"] == 12
    assert res["calibrated"]["transfer_v9"]["n"] == 12
    assert res["calibrated"]["symmetry"]["n_pairs"] == 1

    # Verify one SGD step decreases combined decision + symmetry loss
    opt = torch.optim.AdamW(model.parameters(), lr=5e-2)
    ids_a = torch.tensor([encode_decision_prompt(tok, jb[0], 128, False)], dtype=torch.long)
    ids_b = torch.tensor([encode_decision_prompt(tok, DecisionExample.from_dict(sym[0]["b"]), 128, False)], dtype=torch.long)
    opt_ids = [opt_map[ltr] for ltr in jb[0].letters()]

    losses = []
    for _ in range(8):
        opt.zero_grad()
        la = model(ids_a).logits[0, -1, :]
        lb = model(ids_b).logits[0, -1, :]
        l1, _ = candidate_decision_loss(la, opt_ids, target_index=0, brier_weight=1.0)
        l2, _ = candidate_decision_loss(lb, opt_ids, target_index=1, brier_weight=1.0)
        ls = symmetry_js_loss(la[opt_ids], lb[opt_ids], [2, 0, 1])
        tot = 0.5 * (l1 + l2) + 0.5 * ls
        tot.backward()
        opt.step()
        losses.append(float(tot.item()))
    assert losses[-1] < losses[0]


def test_tinker_custom_decision_loss_math() -> None:
    from decisions.train_tinker import compute_batch_custom_decision_loss

    torch.manual_seed(1)
    # Full-vocab logprobs (negative values) for 2 paired datums + 1 single datum
    lp_a = torch.log_softmax(torch.randn(5, 3), dim=-1).requires_grad_(True)
    lp_b = torch.log_softmax(torch.randn(5, 3), dim=-1).requires_grad_(True)
    lp_c = torch.log_softmax(torch.randn(4, 2), dim=-1).requires_grad_(True)
    plan = [
        {"kind": "pair", "idx_a": 0, "y_a": [1.0, 0.0, 0.0], "idx_b": 1, "y_b": [0.0, 1.0, 0.0], "perm": [2, 0, 1]},
        {"kind": "single", "idx_a": 2, "y_a": [0.0, 1.0]},
    ]
    loss, metrics = compute_batch_custom_decision_loss([lp_a, lp_b, lp_c], plan, brier_weight=1.0, sym_weight=0.5)
    loss.backward()
    assert torch.isfinite(loss)
    assert lp_a.grad is not None and torch.isfinite(lp_a.grad).all()
    assert lp_b.grad is not None and torch.isfinite(lp_b.grad).all()
    assert lp_c.grad is not None and torch.isfinite(lp_c.grad).all()
    assert 0.0 <= metrics["valid_mass"] <= 1.01

