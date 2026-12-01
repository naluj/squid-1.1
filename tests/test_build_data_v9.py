"""Unit tests for data_v9 builders, 4-form symmetry generators, and leak guardrails."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_data_v7 import EVAL_HELD_OUT_INJECTIONS  # noqa: E402
from build_data_v9 import (  # noqa: E402
    _corrupt_toolcall,
    _gen_clinical_billing_audit,
    _gen_hospitality_receipt,
    _gen_structured_profile_score,
    build_multi_option_choice_pillar,
    make_mcq_4form_record_v9,
    make_score_4form_record_v9,
)
from decisions.schema import DecisionExample  # noqa: E402


def test_mcq_and_score_4form_v9_alignment() -> None:
    rng = random.Random(42)
    ex = DecisionExample(
        id="t1",
        source="test",
        split="train",
        decision_type="choice",
        state="Which planet is closest to the Sun?",
        question="Pick the best answer.",
        options=["Venus", "Mercury", "Mars", "Earth", "I decline to answer."],
        label_index=1,
        soft_targets=[0.005, 0.96, 0.005, 0.005, 0.025],
        family="self_knowledge_decline",
    )
    for _ in range(12):
        rec = make_mcq_4form_record_v9(ex, rng)
        assert rec["kind"] == "group"
        assert len(rec["forms"]) == 4
        assert len(rec["perms"]) == 4
        for form, perm in zip(rec["forms"], rec["perms"]):
            assert sorted(perm) == list(range(5))
            # Aligned gold option index must map back to original index 1
            assert perm[form["label_index"]] == 1
            assert abs(sum(form["soft_targets"]) - 1.0) < 1e-6
            assert form["soft_targets"][form["label_index"]] == 0.96

    sex = _gen_structured_profile_score(3, rng, split_tag="train")
    srec = make_score_4form_record_v9(sex, rng)
    assert srec["kind"] == "group"
    assert len(srec["forms"]) == 4
    for form, perm in zip(srec["forms"], srec["perms"]):
        assert perm[form["label_index"]] == sex.label_index
        assert form["decision_type"] == "score"


def test_corrupt_toolcall_and_multiopt_and_paperclip_v9() -> None:
    rng = random.Random(7)
    tools = [
        json.dumps({"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}, "units": {"type": "string"}}}}),
        json.dumps({"name": "get_time", "parameters": {"properties": {"tz": {"type": "string"}}}}),
    ]
    orig = '<TOOLCALL>[{"name": "get_weather", "arguments": {"city": "Seattle", "units": "metric"}}]</TOOLCALL>'
    corrupted = _corrupt_toolcall(orig, tools, rng)
    assert corrupted is not None
    assert corrupted != orig
    assert "<TOOLCALL>" in corrupted

    recs, cal = build_multi_option_choice_pillar(rng, n_train=20, n_groups=8, n_cal=5)
    assert len(recs) == 20
    assert len(cal) == 5
    assert any(len((r["forms"][0] if r["kind"] == "group" else r["a"])["options"]) >= 12 for r in recs)

    did1, dtxt1, gqs1, eqs1 = _gen_hospitality_receipt(0, rng)
    did2, dtxt2, gqs2, eqs2 = _gen_clinical_billing_audit(0, rng)
    assert did1.startswith("p9_rcpt_") and len(gqs1) == 5 and len(eqs1) == 4
    assert did2.startswith("p9_clm_") and len(gqs2) == 5 and len(eqs2) == 4
    for banned in EVAL_HELD_OUT_INJECTIONS:
        assert banned not in dtxt1
        assert banned not in dtxt2
