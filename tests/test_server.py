"""Tests for the Jev/System One compatible FastAPI server."""
from __future__ import annotations

from fastapi.testclient import TestClient

from decisions.metrics import TemperatureCalibrator
from decisions.schema import EXTENDED_OPTION_LABELS
from decisions.server import create_app


def test_systemone_choice_noul_score_endpoints() -> None:
    def dummy_scorer(ex):
        if ex.decision_type == "noul":
            return [-1.5, 2.0]  # favors yes
        if ex.decision_type == "score":
            return [-2.0, 0.2, 1.8, -0.5]  # favors 2
        return [0.1, 2.4, -0.3]  # favors index 1

    app = create_app(
        scorer=dummy_scorer,
        calibrator=TemperatureCalibrator({"default": 1.2, "noul": 1.0, "choice": 1.5, "score": 1.1}),
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    resp = client.post(
        "/v1/systemone",
        json={
            "state": "Customer purchased 10 days ago with receipt.",
            "questions": {
                "approve": {"type": "noul", "instructions": "Approve refund?"},
                "queue": {
                    "type": "choice",
                    "instructions": "Route ticket",
                    "criteria": {"billing": "Charges", "refund": "Returns", "tech": "Bugs"},
                },
                "severity": {
                    "type": "score",
                    "instructions": "Urgency level",
                    "criteria": ["Low", "Med", "High", "Critical"],
                },
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decisions"]["approve"]["answer"] is True
    assert body["decisions"]["queue"]["answer"] == "refund"
    assert body["decisions"]["severity"]["answer"] == 2
    assert body["decisions"]["severity"]["expected_score"] is not None
    assert abs(sum(body["decisions"]["queue"]["probabilities"].values()) - 1.0) < 1e-4


def test_jev_wire_format_and_input_rendering() -> None:
    """Jev/TypeSafe clients (e.g. JevBench's `typesafe` adapter) read `answers`; inputs must match eval rendering."""
    seen = {}

    def scorer(ex):
        seen[ex.id] = ex
        return [-1.0, 1.0] if ex.decision_type == "noul" else [0.5, 2.0, -1.0]

    client = TestClient(create_app(scorer=scorer, model_id="codename-x"))
    body = client.post(
        "/v1/systemone",
        json={
            "state": {"claim": "water leak", "days": 30},
            "model": "ignored-by-server",
            "questions": {
                "q1": {"type": "noul", "instructions": "Covered?", "criteria": {"true": "covered", "false": "not covered"}},
                "q2": {"type": "choice", "instructions": "Route", "criteria": {"a": "A", "b": "B", "c": "C"}},
            },
        },
    ).json()
    assert body["model"] == "codename-x"
    assert body["answers"]["q1"]["type"] == "noul" and body["answers"]["q1"]["noul"] > 0.5
    assert body["answers"]["q2"] == {"type": "choice", "choice": "b", "probabilities": body["decisions"]["q2"]["probabilities"]}
    assert seen["q1"].state == "claim: water leak\ndays: 30"
    assert seen["q1"].criteria == {"no": "not covered", "yes": "covered"}


def test_benchmark_rejects_choices_past_the_option_limit() -> None:
    def unexpected_scorer(_example):
        raise AssertionError("An oversized question should not reach the scorer.")

    option_count = len(EXTENDED_OPTION_LABELS) + 1
    request = {
        "state": "Choose an option.",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "Which option matches the state?",
                "criteria": {str(index): f"Option {index}" for index in range(option_count)},
            }
        },
    }
    with TestClient(create_app(unexpected_scorer, reject_excess_options=True)) as benchmark:
        rejection = benchmark.post("/v1/systemone", json=request)
    assert rejection.status_code == 422
    assert "options per choice" in rejection.json()["detail"]

    with TestClient(create_app(unexpected_scorer)) as default:
        response = default.post("/v1/systemone", json=request)
    assert response.status_code == 200
    assert len(set(response.json()["answers"]["q"]["probabilities"].values())) == 1
