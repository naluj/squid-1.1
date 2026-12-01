"""Drop-in Jev / System One compatible FastAPI server for Inkling-2-Mini decision models."""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from decisions.datasets import stringify_state
from decisions.metrics import TemperatureCalibrator, softmax_np
from decisions.schema import EXTENDED_OPTION_LABELS, DecisionExample


class QuestionSpec(BaseModel):
    type: Literal["choice", "noul", "score"]
    instructions: str
    criteria: dict[str, str | None] | list[str] | None = None
    options: list[str] | None = None


class SystemOneRequest(BaseModel):
    state: Any
    questions: dict[str, QuestionSpec] = Field(..., min_length=1)


class DecisionOutput(BaseModel):
    type: Literal["choice", "noul", "score"]
    answer: Any
    confidence: float
    probabilities: dict[str, float]
    expected_score: float | None = None


class SystemOneResponse(BaseModel):
    model: str
    latency_ms: float
    decisions: dict[str, DecisionOutput]
    # Jev / TypeSafe wire format (what JevBench's `typesafe` adapter and other Jev clients read):
    #   noul -> {"type", "noul": p_yes}; choice -> {"type", "choice", "probabilities"};
    #   score -> {"type", "score", "probabilities"}
    answers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    usage: dict[str, int] = Field(default_factory=dict)


LogitScorer = Callable[[DecisionExample], list[float]]


def _noul_criteria(raw: Any) -> dict[str, str] | None:
    """Map Jev-style {"true": ..., "false": ...} rubrics onto the yes/no labels used in training."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, str] = {}
    for lbl, aliases in (("no", ("no", "false")), ("yes", ("yes", "true"))):
        desc = next((raw[a] for a in aliases if raw.get(a)), None)
        if desc:
            out[lbl] = str(desc)
    return out or None


def spec_to_example(qid: str, state: Any, spec: QuestionSpec) -> tuple[DecisionExample, list[str]]:
    # Render the state exactly as the eval/training pipeline does (dict -> "key: value" lines).
    state_str = stringify_state(state)
    if spec.type == "noul":
        raw_labels = ["no", "yes"]
        options = ["no", "yes"]
        criteria = _noul_criteria(spec.criteria)
    elif spec.type == "score":
        if isinstance(spec.criteria, list):
            raw_labels = [str(i) for i in range(len(spec.criteria))]
            options = [f"{i} — {c}" for i, c in enumerate(spec.criteria)]
        elif isinstance(spec.criteria, dict):
            raw_labels = list(spec.criteria.keys())
            options = [f"{k} — {v}" if v else k for k, v in spec.criteria.items()]
        elif spec.options:
            raw_labels = [str(i) for i in range(len(spec.options))]
            options = list(spec.options)
        else:
            raise ValueError("score question requires criteria or options")
        criteria = None
    else:  # choice
        if isinstance(spec.criteria, dict):
            raw_labels = list(spec.criteria.keys())
            options = [f"{k}: {v}" if v else k for k, v in spec.criteria.items()]
        elif spec.options:
            raw_labels = list(spec.options)
            options = list(spec.options)
        else:
            raise ValueError("choice question requires criteria or options")
        criteria = None

    ex = DecisionExample(
        id=qid,
        source="api",
        split="inference",
        decision_type=spec.type,
        state=state_str,
        question=spec.instructions,
        options=options,
        criteria=criteria,
    )
    return ex, raw_labels


def _make_reversed_example(ex: DecisionExample) -> DecisionExample:
    """Create a deterministic reversed-option symmetry twin for 2-pass inference averaging."""
    return DecisionExample(
        id=f"{ex.id}__rev",
        source=ex.source,
        split=ex.split,
        decision_type=ex.decision_type,
        state=ex.state,
        question=ex.question,
        options=list(reversed(ex.options)),
        criteria=ex.criteria,
        family=ex.family,
        group_id=ex.group_id or ex.id,
        metadata=dict(ex.metadata),
    )


_DECLINE_PATTERNS = (
    "i don't know",
    "i'd rather not guess",
    "consult a human expert",
    "insufficient information",
    "not certain enough",
    "decline to answer",
    "cannot verify",
    "abstain from answering",
    "better to abstain",
    "unknown / cannot confirm",
)


def _find_decline_indices(options: list[str]) -> list[int]:
    out: list[int] = []
    for i, opt in enumerate(options):
        low = opt.lower()
        if any(p in low for p in _DECLINE_PATTERNS):
            out.append(i)
    return out


def create_app(
    scorer: LogitScorer,
    calibrator: TemperatureCalibrator | None = None,
    model_id: str = "inkling-2-mini-decision-v1",
    symmetry_passes: int = 1,
    reject_excess_options: bool = False,
    decline_bias: float = 0.0,
) -> FastAPI:
    app = FastAPI(title="Decisions System One API", version="0.1.0")
    cal = calibrator or TemperatureCalibrator()
    sym_passes = 2 if symmetry_passes >= 2 else 1

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": model_id,
            "temperatures": cal.temperatures,
            "symmetry_passes": sym_passes,
            "decline_bias": decline_bias,
            "max_options": len(EXTENDED_OPTION_LABELS),
        }

    @app.post("/v1/systemone", response_model=SystemOneResponse)
    def systemone(req: SystemOneRequest) -> SystemOneResponse:
        from concurrent.futures import ThreadPoolExecutor

        t0 = time.perf_counter()
        prepared: list[tuple[str, QuestionSpec, DecisionExample, list[str]]] = []
        for qid, spec in req.questions.items():
            try:
                ex, raw_labels = spec_to_example(qid, req.state, spec)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if reject_excess_options and len(raw_labels) > len(EXTENDED_OPTION_LABELS):
                raise HTTPException(
                    status_code=422,
                    detail=f"At most {len(EXTENDED_OPTION_LABELS)} options per choice are supported.",
                )
            prepared.append((qid, spec, ex, raw_labels))

        # Score each example (optionally with a reversed-option pass); >62 options falls back cleanly to uniform.
        tasks: list[tuple[int, bool, DecisionExample]] = []
        for idx, (_qid, _spec, ex, raw_labels) in enumerate(prepared):
            if len(raw_labels) > len(EXTENDED_OPTION_LABELS):
                continue
            tasks.append((idx, False, ex))
            if sym_passes == 2 and len(raw_labels) >= 2:
                tasks.append((idx, True, _make_reversed_example(ex)))

        if len(tasks) <= 1:
            scored = [(idx, is_rev, scorer(ex)) for idx, is_rev, ex in tasks]
        else:
            with ThreadPoolExecutor(max_workers=min(len(tasks), 16)) as pool:
                logits_out = list(pool.map(lambda t: scorer(t[2]), tasks))
            scored = [(idx, is_rev, lgs) for (idx, is_rev, _ex), lgs in zip(tasks, logits_out)]

        orig_logits: dict[int, list[float]] = {}
        rev_logits: dict[int, list[float]] = {}
        for idx, is_rev, lgs in scored:
            if is_rev:
                rev_logits[idx] = lgs
            else:
                orig_logits[idx] = lgs

        decisions: dict[str, DecisionOutput] = {}
        answers: dict[str, dict[str, Any]] = {}
        for idx, (qid, spec, ex, raw_labels) in enumerate(prepared):
            temp = cal.get_temperature(spec.type)
            if idx not in orig_logits:
                n = max(len(raw_labels), 1)
                probs = [1.0 / n] * len(raw_labels)
            else:
                orig_arr = np.asarray(orig_logits[idx], dtype=np.float64).copy()
                decl_idxs = _find_decline_indices(ex.options) if (decline_bias != 0.0 and spec.type == "choice") else []
                for di in decl_idxs:
                    if di < len(orig_arr):
                        orig_arr[di] += decline_bias
                p_orig = softmax_np(orig_arr, temperature=temp)
                if idx in rev_logits:
                    rev_arr = np.asarray(rev_logits[idx], dtype=np.float64).copy()
                    k_len = len(rev_arr)
                    for di in decl_idxs:
                        rev_di = k_len - 1 - di
                        if 0 <= rev_di < k_len:
                            rev_arr[rev_di] += decline_bias
                    p_rev = softmax_np(rev_arr, temperature=temp)
                    probs = (0.5 * (p_orig + p_rev[::-1])).tolist()
                else:
                    probs = p_orig.tolist()
            prob_map = {lbl: round(float(p), 6) for lbl, p in zip(raw_labels, probs)}
            top_idx = int(np.argmax(probs))

            if spec.type == "noul":
                answer: Any = bool(raw_labels[top_idx] == "yes")
                exp_score = None
            elif spec.type == "score":
                answer = int(raw_labels[top_idx]) if raw_labels[top_idx].isdigit() else raw_labels[top_idx]
                if all(lbl.isdigit() for lbl in raw_labels):
                    exp_score = round(sum(int(lbl) * p for lbl, p in zip(raw_labels, probs)), 5)
                else:
                    exp_score = None
            else:
                answer = raw_labels[top_idx]
                exp_score = None

            decisions[qid] = DecisionOutput(
                type=spec.type,
                answer=answer,
                confidence=round(float(probs[top_idx]), 6),
                probabilities=prob_map,
                expected_score=exp_score,
            )
            if spec.type == "noul":
                answers[qid] = {"type": "noul", "noul": prob_map["yes"]}
            else:
                answers[qid] = {"type": spec.type, spec.type: answer, "probabilities": prob_map}

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        n_in = sum(int(getattr(ex, "metadata", {}).get("prompt_tokens", 0)) for _q, _s, ex, _l in prepared)
        return SystemOneResponse(
            model=model_id,
            latency_ms=latency_ms,
            decisions=decisions,
            answers=answers,
            usage={"input_tokens": n_in, "output_tokens": 0} if n_in else {},
        )

    return app


def load_local_unsloth_app(
    lora_dir: str,
    base_model: str = "unsloth/Inkling-2-Mini",
    max_seq_len: int = 3584,
) -> FastAPI:
    """Load a trained Inkling-2-Mini decision LoRA + calibration.json into a live FastAPI app."""
    import json
    from pathlib import Path
    import torch
    from unsloth import FastModel
    from decisions.train_inkling_g4 import (
        encode_decision_prompt,
        forward_last_logits,
        resolve_option_token_ids,
    )

    lora_path = Path(lora_dir)
    cal_file = lora_path / "calibration.json"
    cal_data = json.loads(cal_file.read_text(encoding="utf-8")) if cal_file.exists() else {}
    calibrator = TemperatureCalibrator(cal_data.get("temperatures"))

    model, tokenizer = FastModel.from_pretrained(
        model_name=str(lora_path),
        max_seq_length=max_seq_len,
        load_in_4bit=True,
        full_finetuning=False,
    )
    model.eval()
    device = next(model.parameters()).device
    opt_map = resolve_option_token_ids(tokenizer)

    @torch.no_grad()
    def scorer(ex: DecisionExample) -> list[float]:
        ids = encode_decision_prompt(tokenizer, ex, max_seq_len=max_seq_len)
        logits = forward_last_logits(model, torch.tensor([ids], dtype=torch.long, device=device))
        opt_ids = [opt_map[ltr] for ltr in ex.letters()]
        return logits.float()[opt_ids].cpu().tolist()

    return create_app(scorer=scorer, calibrator=calibrator, model_id=f"{base_model}::{lora_path.name}")


def load_tinker_app(
    checkpoint_json_path: str | None = None,
    tinker_model_path: str | None = None,
    base_model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    max_seq_len: int = 32768,
    model_alias: str | None = None,
    symmetry_passes: int = 1,
    decline_bias: float | None = None,
) -> FastAPI:
    """Create a FastAPI System One server backed by a Tinker Inkling-2-Mini checkpoint."""
    import json
    from pathlib import Path
    from dotenv import load_dotenv
    import tinker
    from tinker import types
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from decisions.train_tinker import build_inkling_prompt_tokens

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    temps: dict[str, float] | None = None
    ckpt_decline_bias = 0.0
    if checkpoint_json_path is not None:
        meta = json.loads(Path(checkpoint_json_path).read_text(encoding="utf-8"))
        tinker_model_path = tinker_model_path or meta.get("tinker_checkpoint")
        base_model = meta.get("model_name", base_model)
        temps = meta.get("temperatures")
        ckpt_decline_bias = float(meta.get("decline_bias", 0.0))
    eff_decline_bias = ckpt_decline_bias if decline_bias is None else float(decline_bias)

    calibrator = TemperatureCalibrator(temps)
    tokenizer = get_tokenizer(base_model)
    renderer = get_renderer(model_info.get_recommended_renderer_name(base_model), tokenizer)
    opt_map = {ch: int(tokenizer.encode(ch, add_special_tokens=False)[0]) for ch in EXTENDED_OPTION_LABELS}

    sc = tinker.ServiceClient()
    if tinker_model_path:
        sampler = sc.create_sampling_client(model_path=tinker_model_path).result()
        model_id = tinker_model_path
    else:
        sampler = sc.create_sampling_client(base_model=base_model).result()
        model_id = base_model

    def scorer(ex: DecisionExample) -> list[float]:
        prompt_ids = build_inkling_prompt_tokens(
            renderer, ex, max_seq_len=max_seq_len, model_name=base_model, tokenizer=tokenizer
        )
        ex.metadata["prompt_tokens"] = len(prompt_ids)
        opt_ids = [opt_map[ltr] for ltr in ex.letters()]
        probe = types.ModelInput.from_ints(prompt_ids + [opt_ids[0]])
        resp = sampler.sample(
            prompt=probe,
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1, temperature=0.0),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=20,
        ).result()
        topk = dict(resp.topk_prompt_logprobs[-1] or [])
        floor_lp = min(topk.values()) - 2.0 if topk else -20.0
        return [float(topk.get(tid, floor_lp)) for tid in opt_ids]

    return create_app(
        scorer=scorer,
        calibrator=calibrator,
        model_id=model_alias or model_id,
        symmetry_passes=symmetry_passes,
        decline_bias=eff_decline_bias,
    )


