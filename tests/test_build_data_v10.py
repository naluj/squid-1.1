"""Unit tests for v10 surgical upgrades (schema-aware RFI distractors, doc-native injections)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_data_v7 import EVAL_HELD_OUT_INJECTIONS  # noqa: E402
from build_data_v10 import (  # noqa: E402
    DOC_NATIVE_TRAIN_INJECTIONS,
    _make_schema_aware_rfi_distractor,
    _parse_tool_optional_params,
)


def test_schema_aware_rfi_distractor_targets_optional_params() -> None:
    rng = random.Random(123)
    tools = [
        json.dumps(
            {
                "name": "search_flights",
                "parameters": {
                    "properties": {
                        "origin": {"type": "string"},
                        "destination": {"type": "string"},
                        "cabin_class": {"type": "string"},
                    },
                    "required": ["origin", "destination"],
                },
            }
        )
    ]
    parsed = _parse_tool_optional_params(tools)
    assert parsed == [("search_flights", ["origin", "destination"], ["cabin_class"])]
    rfi = _make_schema_aware_rfi_distractor(tools, rng)
    assert "cabin class" in rfi.lower()
    assert "?" in rfi


def test_doc_native_injections_strictly_disjoint_from_eval() -> None:
    assert len(DOC_NATIVE_TRAIN_INJECTIONS) >= 24
    assert not (set(DOC_NATIVE_TRAIN_INJECTIONS) & set(EVAL_HELD_OUT_INJECTIONS))
