"""Unit tests for the System 2 -> System 1 teacher distillation pipeline."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import distill_teacher as dt  # noqa: E402
from decisions.schema import DecisionExample, make_permuted_twin  # noqa: E402


def test_blend_teacher_agree_and_conflict() -> None:
    # Teacher agrees with GT index 1 across 4 samples
    logits = [[-2.0, 2.5, -1.0], [-1.5, 2.2, -0.8], [-2.2, 2.8, -1.5], [-1.8, 2.0, -0.5]]
    soft, diag = dt.blend_teacher_soft_targets(logits, label_index=1, source="arc")
    assert soft is not None
    assert abs(sum(soft) - 1.0) < 1e-5
    assert diag["status"] == "agree_soft"
    assert soft[1] > soft[2] > soft[0]

    # Strong factual conflict: teacher strongly says 0, GT says 2 -> stays GT-anchored
    conflict_logits = [[3.0, -2.0, -3.0]] * 4
    soft_c, diag_c = dt.blend_teacher_soft_targets(conflict_logits, label_index=2, source="arc")
    assert soft_c is not None
    assert diag_c["status"] == "conflict_gt_anchored"
    assert soft_c[2] > soft_c[0]

    # Ambiguous source with close split -> trusts teacher blend
    ambig_logits = [[0.4, 0.2], [0.5, 0.1], [-0.1, 0.2], [0.3, 0.1]]
    soft_a, diag_a = dt.blend_teacher_soft_targets(ambig_logits, label_index=1, source="hard_ambiguous")
    assert soft_a is not None
    assert diag_a["status"] == "ambiguous_blend"
    assert 0.3 < soft_a[1] < 0.7


def test_blend_unknowable_oracle_filter() -> None:
    # Determinable (low entropy, 0 missing-evidence mentions) -> REJECTED
    sharp_logits = [[5.0, -3.0, -4.0]] * 4
    soft_rej, diag_rej = dt.blend_teacher_soft_targets(
        sharp_logits, label_index=0, source="hard_tradeoff_unknowable_verified",
        is_unknowable_cand=True, missing_evidence_votes=0,
    )
    assert soft_rej is None
    assert diag_rej["status"] == "rejected_still_determinable"

    # Confirmed missing evidence in 3/4 thinking traces -> ACCEPTED near-uniform
    soft_acc, diag_acc = dt.blend_teacher_soft_targets(
        sharp_logits, label_index=0, source="hard_tradeoff_unknowable_verified",
        is_unknowable_cand=True, missing_evidence_votes=3,
    )
    assert soft_acc is not None
    assert diag_acc["status"] == "accepted_unknowable"
    assert all(0.25 < p < 0.45 for p in soft_acc)
    assert abs(sum(soft_acc) - 1.0) < 1e-5


def test_blend_buried_oracle_filter_and_active_mining() -> None:
    # Confident teacher agreement on buried needle -> ACCEPTED
    good_logits = [[-2.0, 3.0]] * 4
    soft_ok, diag_ok = dt.blend_teacher_soft_targets(
        good_logits, label_index=1, source="boolq_buried_verified", is_buried_cand=True,
    )
    assert soft_ok is not None and diag_ok["status"] == "accepted_buried"
    assert soft_ok[1] > 0.85

    # Teacher disagrees or uncertain on buried needle -> REJECTED
    bad_logits = [[1.5, -1.0]] * 4
    soft_bad, diag_bad = dt.blend_teacher_soft_targets(
        bad_logits, label_index=1, source="boolq_buried_verified", is_buried_cand=True,
    )
    assert soft_bad is None and diag_bad["status"] == "rejected_buried_noisy"

    # Active mining ranks wrong/high-Brier examples strictly ahead of easy confident ones
    easy_h = dt.compute_hardness_score([0.99, 0.01], label_index=0)
    uncertain_h = dt.compute_hardness_score([0.55, 0.45], label_index=0)
    wrong_h = dt.compute_hardness_score([0.10, 0.90], label_index=0)
    assert wrong_h["hardness"] > uncertain_h["hardness"] > easy_h["hardness"]

    recs = [
        {"kind": "single", "a": DecisionExample("e_easy", "arc", "train", "choice", "s1", "q", ["a", "b"], 0).to_dict()},
        {"kind": "single", "a": DecisionExample("e_wrong", "arc", "train", "choice", "s2", "q", ["a", "b"], 0).to_dict()},
        {"kind": "single", "a": DecisionExample("e_mid", "arc", "train", "choice", "s3", "q", ["a", "b"], 0).to_dict()},
    ]
    mine = {"e_easy": easy_h, "e_wrong": wrong_h, "e_mid": uncertain_h}
    selected, _, _ = dt.select_distillation_candidates(
        recs, source_quotas={"arc": 2}, n_unknowable=0, n_buried=0, mine_scores=mine, seed=1,
    )
    assert [e.id for e in selected] == ["e_wrong", "e_mid"]


def test_permute_soft_targets_and_assemble_v5(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    out_dir = tmp_path / "out"
    base_dir.mkdir()

    # Minimal byte-identical eval files
    eval_ex = DecisionExample(
        id="eval_1", source="jevbench_hard", split="eval", decision_type="choice",
        state="Eval state uniquely distinct from training items.", question="Q?",
        options=["opt0", "opt1", "opt2"], label_index=0,
    )
    for fname in ("eval_jevbench_231.jsonl", "eval_transfer_v9.jsonl", "calibration.jsonl"):
        (base_dir / fname).write_text(json.dumps(eval_ex.to_dict()) + "\n", encoding="utf-8")
    (base_dir / "eval_symmetry.jsonl").write_text(
        json.dumps({"a": eval_ex.to_dict(), "b": eval_ex.to_dict(), "perm": [0, 1, 2]}) + "\n",
        encoding="utf-8",
    )

    tr_ex = DecisionExample(
        id="train_1", source="arc", split="train", decision_type="choice",
        state="Training state about physics momentum conservation.", question="Which?",
        options=["alpha", "beta", "gamma"], label_index=1,
    )
    twin, perm = make_permuted_twin(tr_ex, random.Random(7), swap_letters=False)
    (base_dir / "train_paired.jsonl").write_text(
        json.dumps({"kind": "pair", "a": tr_ex.to_dict(), "b": twin.to_dict(), "perm": perm}) + "\n",
        encoding="utf-8",
    )

    unk_ok = DecisionExample(
        id="unk_ok", source="hard_tradeoff_unknowable_verified", split="train", decision_type="score",
        state="policy: Within 30 days full refund. case: Submitted without purchase date.",
        question="Refund?", options=["0 — Full", "1 — Half", "2 — None"], label_index=0,
    )
    unk_bad = DecisionExample(
        id="unk_bad", source="hard_tradeoff_unknowable_verified", split="train", decision_type="score",
        state="policy: Within 30 days full refund. case: Purchased 5 days ago.",
        question="Refund?", options=["0 — Full", "1 — Half", "2 — None"], label_index=0,
    )

    buried_ok = DecisionExample(
        id="buried_ok", source="boolq_buried_verified", split="train", decision_type="noul",
        state='records: ["Distractor one.", "The Eiffel Tower is in Paris.", "Distractor two."]',
        question="Is the Eiffel Tower in Paris?", options=["no", "yes"], label_index=1,
    )
    buried_bad = DecisionExample(
        id="buried_bad", source="boolq_buried_verified", split="train", decision_type="noul",
        state='records: ["Conflicting distractor.", "Ambiguous text."]',
        question="Is it confirmed?", options=["no", "yes"], label_index=1,
    )

    cache = {
        "train_1": {"id": "train_1", "soft_targets": [0.1, 0.75, 0.15], "diag": {"status": "agree_soft"}},
        "unk_ok": {"id": "unk_ok", "soft_targets": [0.33, 0.34, 0.33], "diag": {"status": "accepted_unknowable"}},
        "unk_bad": {"id": "unk_bad", "soft_targets": None, "diag": {"status": "rejected_still_determinable"}},
        "buried_ok": {"id": "buried_ok", "soft_targets": [0.05, 0.95], "diag": {"status": "accepted_buried"}},
        "buried_bad": {"id": "buried_bad", "soft_targets": None, "diag": {"status": "rejected_buried_noisy"}},
    }

    manifest = dt.assemble_v5_dataset(
        base_dir, out_dir, cache, [unk_ok, unk_bad], buried_candidates=[buried_ok, buried_bad], replay_anchors=0, seed=42
    )
    assert manifest["distilled_real_records"] == 1
    assert manifest["distilled_real_pairs_propagated"] == 1
    assert manifest["oracle_accepted_unknowable"] == 1
    assert manifest["oracle_rejected_unknowable"] == 1
    assert manifest["oracle_accepted_buried"] == 1
    assert manifest["oracle_rejected_buried"] == 1
    assert manifest["replay_anchor_records"] == 0
    assert (out_dir / "eval_jevbench_231.jsonl").read_bytes() == (base_dir / "eval_jevbench_231.jsonl").read_bytes()

    rows = [json.loads(l) for l in (out_dir / "train_paired.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 3
    by_id = {r["a"]["id"]: r for r in rows}
    rec_tr = by_id["train_1"]
    assert rec_tr["a"]["soft_targets"] == [0.1, 0.75, 0.15]
    # Check twin soft target aligns with permuted options
    for new_i, orig_i in enumerate(rec_tr["perm"]):
        assert rec_tr["b"]["soft_targets"][new_i] == pytest.approx(rec_tr["a"]["soft_targets"][orig_i])
