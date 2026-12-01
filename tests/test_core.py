"""Unit tests for core decision schema, metrics, calibration, losses, and dataset parsing."""
from __future__ import annotations

import math
import random

import numpy as np
import torch

from decisions.datasets import filter_contaminated, parse_jevbench_row, parse_kev_row
from decisions.loss import candidate_decision_loss, symmetry_js_loss
from decisions.metrics import (
    DecisionPrediction,
    TemperatureCalibrator,
    evaluate_predictions,
    evaluate_symmetry_pairs,
    softmax_np,
)
from decisions.schema import (
    OPTION_LETTERS,
    DecisionExample,
    make_negated_noul_twin,
    make_permuted_twin,
    render_inkling_effort0_prompt_text,
)


def test_prompt_rendering_and_effort0_structure() -> None:
    ex = DecisionExample(
        id="t1",
        source="unit",
        split="eval",
        decision_type="choice",
        state="Customer ordered 5 days ago with receipt.",
        question="Approve refund?",
        options=["yes", "no"],
        label_index=0,
    )
    rendered = render_inkling_effort0_prompt_text(ex)
    assert rendered.startswith("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>")
    assert rendered.endswith("<|end_message|><|message_model|><|content_text|>")
    assert "A: yes" in rendered and "B: no" in rendered


def test_symmetry_transforms_preserve_label_semantics() -> None:
    rng = random.Random(42)
    ex = DecisionExample(
        id="s1",
        source="unit",
        split="train",
        decision_type="choice",
        state="Text",
        question="Pick one",
        options=["alpha", "beta", "gamma", "delta"],
        label_index=2,
        soft_targets=[0.1, 0.2, 0.6, 0.1],
    )
    twin, perm = make_permuted_twin(ex, rng, swap_letters=True)
    assert twin.options[twin.label_index] == "gamma"
    assert math.isclose(twin.soft_targets[twin.label_index], 0.6)
    assert twin.option_letters is not None and len(set(twin.option_letters)) == 4
    for new_i, orig_i in enumerate(perm):
        assert twin.options[new_i] == ex.options[orig_i]

    noul = DecisionExample(
        id="n1",
        source="unit",
        split="train",
        decision_type="noul",
        state="X is true",
        question="Is X true?",
        options=["no", "yes"],
        label_index=1,
    )
    neg_res = make_negated_noul_twin(noul)
    assert neg_res is not None
    neg_twin, neg_perm = neg_res
    assert neg_twin.label_index == 0
    assert neg_perm == [1, 0]


def test_metrics_and_temperature_calibrator() -> None:
    rng = np.random.default_rng(7)
    preds = []
    # Overconfident logits (temperature ~ 3.0 would calibrate them)
    for i in range(200):
        true_lbl = int(rng.integers(0, 3))
        logits = rng.normal(0.0, 2.5, size=3)
        logits[true_lbl] += 2.2
        probs = softmax_np(logits, temperature=1.0)
        preds.append(
            DecisionPrediction(
                id=f"p{i}",
                decision_type="choice",
                source="synth",
                family="synth",
                logits=logits.tolist(),
                probs=probs.tolist(),
                label_index=true_lbl,
            )
        )
    before = evaluate_predictions(preds)
    cal = TemperatureCalibrator().fit(preds, objective="nll_brier")
    after = evaluate_predictions(cal.apply(preds))
    assert cal.get_temperature("choice") > 1.05
    assert after["brier"] < before["brier"]
    assert after["nll"] < before["nll"]
    assert after["aa_decision_score"] > before["aa_decision_score"]


def test_symmetry_eval_alignment() -> None:
    p1 = DecisionPrediction("a", "choice", "s", "f", [1.0, 0.0, -1.0], [0.7, 0.2, 0.1], 0)
    # Perm [2, 0, 1] -> twin[0]=orig[2](0.1), twin[1]=orig[0](0.7), twin[2]=orig[1](0.2)
    p2 = DecisionPrediction("a__sym", "choice", "s", "f", [-1.0, 1.0, 0.0], [0.1, 0.7, 0.2], 1)
    res = evaluate_symmetry_pairs([p1], [p2], [[2, 0, 1]])
    assert math.isclose(res["symmetry_score"], 100.0, abs_tol=1e-4)
    assert res["flip_rate"] == 0.0


def test_differentiable_decision_and_symmetry_losses() -> None:
    torch.manual_seed(0)
    logits_a = torch.randn(100, requires_grad=True)
    logits_b = torch.randn(100, requires_grad=True)
    opt_ids = [10, 20, 30]

    loss_a, m_a = candidate_decision_loss(logits_a, opt_ids, target_index=1, brier_weight=1.0)
    loss_b, _ = candidate_decision_loss(logits_b, opt_ids, target_index=2, brier_weight=1.0)
    js = symmetry_js_loss(logits_a[opt_ids], logits_b[opt_ids], perm_b_to_a=[2, 0, 1])
    total = loss_a + loss_b + 0.5 * js
    total.backward()

    assert logits_a.grad is not None and torch.isfinite(logits_a.grad).all()
    assert logits_b.grad is not None and torch.isfinite(logits_b.grad).all()
    assert 0.0 < m_a["valid_mass"] <= 1.0


def test_jevbench_and_kev_parsers_and_contamination_filter() -> None:
    jb_row = {
        "id": "orig-1",
        "family": "policy",
        "group": "g1",
        "state": "Refund policy: 30 days with receipt.",
        "labels": ["no", "yes"],
        "expected": "no",
        "question": {
            "type": "noul",
            "instructions": "Is a refund allowed?",
            "criteria": {"false": "Missing requirement", "true": "All met"},
        },
    }
    jb = parse_jevbench_row(jb_row, tier="original")
    assert jb.decision_type == "noul"
    assert jb.label_index == 0

    kev_row = {
        "state": "Refund policy: 30 days with receipt.",
        "_meta": {"id": "k1", "source": "hard"},
        "questions": {
            "q1": {
                "type": "noul",
                "instructions": "Is a refund allowed?",
                "label": False,
            },
            "q2": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"cannot_determine": "Missing", "ok": "OK"},
                "label": "cannot_determine",
            },
        },
    }
    parsed = parse_kev_row(kev_row, split="train", suite_name="hard", rng=random.Random(1), diversify_abstention=True)
    assert len(parsed) == 2
    kept, dropped = filter_contaminated(parsed, [jb])
    assert dropped == 2 and len(kept) == 0
    assert len(OPTION_LETTERS) == 26
