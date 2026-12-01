"""Tests for Phase 0 AA Decision Index v2.1 scoring, >26 options, 2-pass symmetry, and long truncation."""
from __future__ import annotations

import math

import numpy as np
from fastapi.testclient import TestClient

from decisions.metrics import (
    DecisionPrediction,
    TemperatureCalibrator,
    aa_decline_aware_score,
    aa_paperclip_doc_score,
    aa_symmetry_group_score,
    aa_top_option_score,
    compute_aa_proxy_index,
    softmax_np,
)
from decisions.schema import EXTENDED_OPTION_LABELS, DecisionExample, format_decision_user_prompt
from decisions.server import create_app


def test_extended_option_labels_and_server_over_26_and_62_options() -> None:
    assert len(EXTENDED_OPTION_LABELS) == 62
    ex35 = DecisionExample(
        id="o35",
        source="onet",
        split="eval",
        decision_type="choice",
        state="Choose occupation code",
        question="Which occupation?",
        options=[f"opt_{i}" for i in range(35)],
    )
    letters = ex35.letters()
    assert len(letters) == 35
    assert letters[0] == "A" and letters[25] == "Z" and letters[26] == "a" and letters[34] == "i"
    prompt = format_decision_user_prompt(ex35)
    assert "Output ONLY one label from [" in prompt

    def scorer(ex: DecisionExample) -> list[float]:
        # Favor option index 30 ("e")
        return [5.0 if i == 30 else 0.0 for i in range(len(ex.options))]

    client = TestClient(create_app(scorer=scorer))
    # 35 options: scored natively without HTTP 500
    r35 = client.post(
        "/v1/systemone",
        json={
            "state": "Pick one",
            "questions": {"q": {"type": "choice", "instructions": "Pick", "options": [f"opt_{i}" for i in range(35)]}},
        },
    )
    assert r35.status_code == 200
    assert r35.json()["decisions"]["q"]["answer"] == "opt_30"

    # 70 options (>62): falls back cleanly to uniform distribution, never HTTP 500
    r70 = client.post(
        "/v1/systemone",
        json={
            "state": "Pick one",
            "questions": {"q": {"type": "choice", "instructions": "Pick", "options": [f"opt_{i}" for i in range(70)]}},
        },
    )
    assert r70.status_code == 200
    probs70 = r70.json()["decisions"]["q"]["probabilities"]
    assert len(probs70) == 70
    assert math.isclose(probs70["opt_0"], 1.0 / 70, abs_tol=1e-4)


def test_two_pass_symmetry_averaging_cancels_position_bias() -> None:
    def biased_scorer(ex: DecisionExample) -> list[float]:
        # Strong bias toward whichever option is listed first, plus mild true preference for "correct"
        return [
            (2.0 if i == 0 else 0.0) + (0.6 if "correct" in opt else 0.0)
            for i, opt in enumerate(ex.options)
        ]

    client_1 = TestClient(create_app(scorer=biased_scorer, symmetry_passes=1))
    client_2 = TestClient(create_app(scorer=biased_scorer, symmetry_passes=2))
    assert client_2.get("/health").json()["symmetry_passes"] == 2

    q_a = {"type": "choice", "instructions": "Pick", "options": ["wrong", "correct"]}
    q_b = {"type": "choice", "instructions": "Pick", "options": ["correct", "wrong"]}

    # Single-pass flips when option order swaps
    a1 = client_1.post("/v1/systemone", json={"state": "s", "questions": {"q": q_a}}).json()["decisions"]["q"]["answer"]
    b1 = client_1.post("/v1/systemone", json={"state": "s", "questions": {"q": q_b}}).json()["decisions"]["q"]["answer"]
    assert a1 != b1

    # 2-pass symmetry averaging is exact order-invariant and picks "correct" both ways
    r2_a = client_2.post("/v1/systemone", json={"state": "s", "questions": {"q": q_a}}).json()["decisions"]["q"]
    r2_b = client_2.post("/v1/systemone", json={"state": "s", "questions": {"q": q_b}}).json()["decisions"]["q"]
    assert r2_a["answer"] == "correct" and r2_b["answer"] == "correct"
    assert math.isclose(r2_a["probabilities"]["correct"], r2_b["probabilities"]["correct"], abs_tol=1e-5)


def test_aa_v21_exact_scoring_rules() -> None:
    # 1. Top-option Decision Score
    assert math.isclose(aa_top_option_score([1.0, 0.0], 0), 100.0)
    assert math.isclose(aa_top_option_score([1.0, 0.0], 1), 0.0)
    assert math.isclose(aa_top_option_score([0.5, 0.5], 0), 87.5)

    # 2. Decline-aware rule: 100% decline scores exactly 50.0 regardless of gold
    dec_full = aa_decline_aware_score([0.0, 0.0, 0.0, 0.0, 1.0], label_index=2, decline_index=4)
    assert math.isclose(dec_full["score"], 50.0)
    assert dec_full["declined"] is True and dec_full["correct"] == 0

    # Partial decline lowers p_real on wrong answer (better than confident wrong)
    dec_part_wrong = aa_decline_aware_score([0.2, 0.05, 0.05, 0.0, 0.7], label_index=1, decline_index=4)
    assert math.isclose(dec_part_wrong["score"], 50.0 * (1.0 - 0.2**2))

    # Confident right non-decline gets ~100
    dec_right = aa_decline_aware_score([0.0, 0.9, 0.05, 0.0, 0.05], label_index=1, decline_index=4)
    assert math.isclose(dec_right["score"], 50.0 * (2.0 - (0.9 - 1.0) ** 2))
    assert dec_right["declined"] is False and dec_right["correct"] == 1

    # 3. Paperclip all-15 product rule
    all_right = aa_paperclip_doc_score([[0.9, 0.1]] * 15, [0] * 15)
    assert all_right["all_correct"] is True
    assert math.isclose(all_right["p_joint"], 0.9**15, rel_tol=1e-6)
    one_wrong = aa_paperclip_doc_score([[0.9, 0.1]] * 14 + [[0.1, 0.9]], [0] * 15)
    assert one_wrong["all_correct"] is False
    assert one_wrong["score"] < 50.0

    # 4. AA-Symmetry zero-on-flip + margin spread rule
    sym_perfect = aa_symmetry_group_score([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2]])
    assert math.isclose(sym_perfect["score"], 100.0) and not sym_perfect["flipped"]
    sym_spread = aa_symmetry_group_score([[0.9, 0.1], [0.7, 0.3], [0.8, 0.2], [0.7, 0.3]])
    # margins: 0.8, 0.4, 0.6, 0.4 -> spread = 0.4 -> score = 60.0
    assert math.isclose(sym_spread["score"], 60.0, abs_tol=1e-6) and not sym_spread["flipped"]
    sym_flip = aa_symmetry_group_score([[0.9, 0.1], [0.9, 0.1], [0.9, 0.1], [0.49, 0.51]])
    assert sym_flip["score"] == 0.0 and sym_flip["flipped"]

    # 5. Proxy index weighting + AA-score temperature calibration
    idx = compute_aa_proxy_index({"onet": 90.0, "when2call": 80.0})
    assert math.isclose(idx["weight_covered"], 0.25)
    assert math.isclose(idx["proxy_index"], (0.15 * 90.0 + 0.10 * 80.0) / 0.25, abs_tol=1e-3)

    rng = np.random.default_rng(11)
    preds = []
    for i in range(120):
        y = int(rng.integers(0, 3))
        lg = rng.normal(0.0, 3.0, size=3)
        lg[y] += 1.5
        preds.append(DecisionPrediction(f"x{i}", "choice", "s", "f", lg.tolist(), softmax_np(lg).tolist(), y))
    cal = TemperatureCalibrator().fit(preds, objective="aa_score")
    before = np.mean([aa_top_option_score(p.probs, p.label_index) for p in preds])
    after = np.mean([aa_top_option_score(p.probs, p.label_index) for p in cal.apply(preds)])
    assert after >= before


def test_four_form_symmetry_group_loss_and_batch_plan() -> None:
    import torch
    from decisions.loss import symmetry_group_loss
    from decisions.train_tinker import compute_batch_custom_decision_loss

    torch.manual_seed(0)
    # Identical aligned distributions -> zero loss
    base = torch.tensor([2.0, 0.5, -1.0], requires_grad=True)
    perms = [[0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0]]
    forms = [base.index_select(0, torch.tensor(p)) for p in perms]
    zero_loss = symmetry_group_loss(forms, perms)
    assert float(zero_loss.item()) < 1e-5

    # Divergent forms -> positive finite loss with valid gradients
    noisy = [torch.randn(3, requires_grad=True) for _ in range(4)]
    loss_val = symmetry_group_loss(noisy, perms)
    assert float(loss_val.item()) > 0.0
    loss_val.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in noisy)

    # Full batch_plan with kind="group"
    lps = [torch.log_softmax(torch.randn(5, 3), dim=-1).requires_grad_(True) for _ in range(4)]
    plan = [{"kind": "group", "idxs": [0, 1, 2, 3], "ys": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], "perms": perms}]
    total, m = compute_batch_custom_decision_loss(lps, plan, brier_weight=1.0, sym_weight=0.5)
    total.backward()
    assert m["sym_js"] > 0.0
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in lps)
