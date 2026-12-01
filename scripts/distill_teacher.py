"""System 2 -> System 1 distillation pipeline using Inkling-2-Small (effort=0.5).

Three-stage leak-free pipeline:
  1. Zero-cost active hard-example mining ($0.00 on :free): scores the data_v4 hard+MCQ
     training pool with v4_step_100 and selects the hardest 2,250 items (wrong or highest
     Brier/entropy error) instead of random sampling.
  2. System 2 teacher labeling via Inkling-2-Small (effort=0.5, K=4, temp=0.7) with
     cached-prefill post-thought logprobs and hard --max-usd budget cap:
       - 2,250 active-mined hard + knowledge MCQ items
       - ~450 evidence-ablated unknowable candidates (oracle-verified; fakes rejected)
       - ~300 buried-needle candidates (oracle-verified; noisy distractors rejected)
  3. Tight ~5,000-record data_v5 assembly (all ~2,800-3,000 distilled items + 2,000 clean
     stratified v4 replay anchors, byte-identical eval/calibration splits) ready for Stage-2
     low-LR polish from v4_step_100.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import numpy as np
from dotenv import load_dotenv

from decisions.datasets import filter_contaminated, read_jsonl
from decisions.metrics import compute_brier, softmax_np
from decisions.schema import (
    OPTION_LETTERS,
    SYSTEM_DECISION_INSTRUCTION,
    DecisionExample,
    format_decision_user_prompt,
    make_negated_noul_twin,
    make_permuted_twin,
)

CandidateKind = Literal["real", "unknowable", "buried"]

ASSISTANT_OPEN_TOKENS = (200001, 200004)  # <|message_model|><|content_text|>
END_MESSAGE_TOKEN = 200010  # <|end_message|>

# Official Tinker pricing for thinkingmachines/Inkling-2-Small (64K SKU)
PRICE_PREFILL_PER_M = 0.30
PRICE_CACHED_PREFILL_PER_M = 0.03
PRICE_OUTPUT_PER_M = 1.00

AMBIGUOUS_SOURCES = {"hard_ambiguous", "hard_tradeoff", "hard_judge", "hard_probability"}

DEFAULT_SOURCE_QUOTAS: dict[str, int] = {
    "hard_ambiguous": 300,
    "hard_tradeoff": 300,
    "hard_multi_hop": 300,
    "hard_temporal_numeric": 225,
    "hard_judge": 225,
    "hard_long_policy": 225,
    "compositional": 150,
    "arc": 175,
    "csqa": 175,
    "openbookqa": 175,
}

MISSING_EVIDENCE_PATTERNS = re.compile(
    r"(?i)\b("
    r"not provided|not specified|not given|not mentioned|not stated|"
    r"missing|omitted|cannot be determined|can't be determined|"
    r"impossible to determine|insufficient information|no way to know|"
    r"unknown|does not specify|doesn't specify|no date|no purchase date|"
    r"no promised date|lack(s|ing)? (the )?(required |key |deciding )?(information|details|facts|date|data)"
    r")\b"
)


def find_subseq(seq: list[int], sub: tuple[int, ...]) -> int:
    m = len(sub)
    for i in range(len(seq) - m + 1):
        if tuple(seq[i : i + m]) == sub:
            return i
    return -1


def extract_cand_logits(topk_list: Any, opt_ids: list[int]) -> list[float]:
    topk = dict(topk_list or [])
    floor_lp = min(topk.values()) - 2.0 if topk else -20.0
    return [float(topk.get(tid, floor_lp)) for tid in opt_ids]


def build_thinking_prompt_ids(renderer: Any, ex: DecisionExample, effort: float, max_seq_len: int = 8192) -> list[int]:
    from tinker_cookbook.renderers import Message

    user_text = f"{SYSTEM_DECISION_INSTRUCTION}\n\n{format_decision_user_prompt(ex)}"
    prompt = renderer.build_generation_prompt([Message(role="user", content=user_text)], effort=effort)
    ids = list(prompt.to_ints())
    if len(ids) > max_seq_len:
        ids = ids[:24] + ids[-(max_seq_len - 24) :]
    return ids


def compute_hardness_score(probs: np.ndarray, label_index: int) -> dict[str, float]:
    """Compute student error/uncertainty metrics used for active hard-example mining."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / max(float(np.sum(p)), 1e-12)
    k = len(p)
    wrong = 1.0 if int(np.argmax(p)) != label_index else 0.0
    brier = compute_brier(p, label_index)
    ent = -float(np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
    norm_ent = ent / max(math.log(k), 1e-9)
    # Strongly prioritize mistakes first, then high Brier / high uncertainty borderline cases
    hardness = 2.0 * wrong + brier + 0.5 * norm_ent
    return {
        "wrong": wrong,
        "brier": round(brier, 5),
        "norm_ent": round(norm_ent, 5),
        "hardness": round(hardness, 5),
    }


def make_evidence_ablated_candidate(ex: DecisionExample, rng: random.Random) -> DecisionExample | None:
    """Ablate deciding dates/numbers from a clean policy+case example for oracle verification."""
    state = ex.state.strip()
    if len(state) < 60 or len(ex.options) < 2:
        return None
    if "case:" in state.lower():
        m = re.search(r"(?i)\bcase\s*:", state)
        if not m:
            return None
        head = state[: m.end()]
        case_body = state[m.end() :].strip()
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", case_body) if s.strip()]
        if len(sents) < 2:
            return None
        non_num = [s for s in sents if not re.search(r"\d", s)]
        kept = non_num[:1] if non_num else ["The case was submitted for review without supporting measurements or dates."]
        new_state = f"{head} {' '.join(kept)}"
    else:
        lines = [ln.strip() for ln in state.splitlines() if ln.strip()]
        if len(lines) < 3:
            return None
        kept_lines = list(lines[:2]) + [
            "Supporting transaction dates, amounts, and verification details were omitted from the record."
        ]
        new_state = "\n".join(kept_lines)

    return DecisionExample(
        id=f"{ex.id}__unk_cand",
        source=f"{ex.source}_unknowable_verified",
        split="train",
        decision_type=ex.decision_type,
        state=new_state,
        question=ex.question,
        options=list(ex.options),
        label_index=ex.label_index,
        soft_targets=None,
        criteria=ex.criteria,
        family="unknowable_oracle",
        group_id=ex.group_id or ex.id,
        metadata={**ex.metadata, "distill_kind": "unknowable_candidate"},
    )


def make_buried_needle_candidate(
    ex: DecisionExample,
    distractors: list[str],
    rng: random.Random,
) -> DecisionExample | None:
    """Bury ex.state inside 4-8 unrelated distractor chunks from clean train data for oracle verification."""
    if not distractors or len(ex.state.strip()) < 40 or len(ex.options) < 2:
        return None
    k = rng.randint(4, 8)
    chosen = rng.sample(distractors, min(k, len(distractors)))
    needle = ex.state.strip()
    pos = rng.randint(0, len(chosen))
    chunks = chosen[:pos] + [needle] + chosen[pos:]
    if rng.random() < 0.55:
        new_state = "records: " + json.dumps([c[:420] for c in chunks], ensure_ascii=False)
    else:
        new_state = "\n\n---\n\n".join(c[:650] for c in chunks)

    return DecisionExample(
        id=f"{ex.id}__buried_cand",
        source=f"{ex.source}_buried_verified",
        split="train",
        decision_type=ex.decision_type,
        state=new_state[:9000],
        question=ex.question,
        options=list(ex.options),
        label_index=ex.label_index,
        soft_targets=None,
        criteria=ex.criteria,
        family="buried_oracle",
        group_id=ex.group_id or ex.id,
        metadata={**ex.metadata, "distill_kind": "buried_candidate"},
    )


def blend_teacher_soft_targets(
    sample_logits_list: list[list[float]],
    label_index: int | None,
    source: str,
    teacher_temp: float = 1.5,
    is_unknowable_cand: bool = False,
    missing_evidence_votes: int = 0,
    is_buried_cand: bool = False,
) -> tuple[list[float] | None, dict[str, Any]]:
    """Aggregate K post-thought logit vectors into a calibrated soft target vector.

    - For unknowable candidates: returns None unless oracle confirms missing deciding info.
    - For buried-needle candidates: returns None unless oracle confidently agrees with GT
      (auto-rejecting cases where random distractors contradicted or obscured the needle).
    - For real mined items: blends teacher dark knowledge with GT anchor based on agreement.
    """
    if not sample_logits_list:
        return None, {"status": "empty"}
    k_opts = len(sample_logits_list[0])
    n_samples = len(sample_logits_list)

    per_sample_probs = [softmax_np(np.asarray(lps, dtype=np.float64), temperature=teacher_temp) for lps in sample_logits_list]
    mean_p = np.mean(per_sample_probs, axis=0)
    mean_p = mean_p / max(float(np.sum(mean_p)), 1e-12)

    ent = -float(np.sum(mean_p * np.log(np.clip(mean_p, 1e-12, 1.0))))
    norm_ent = ent / max(math.log(k_opts), 1e-9)
    argmax_idx = int(np.argmax(mean_p))

    if is_unknowable_cand:
        confirmed = (missing_evidence_votes >= math.ceil(n_samples * 0.5)) or (norm_ent >= 0.65)
        if not confirmed:
            return None, {
                "status": "rejected_still_determinable",
                "norm_ent": round(norm_ent, 4),
                "missing_votes": missing_evidence_votes,
            }
        uniform = np.full(k_opts, 1.0 / k_opts, dtype=np.float64)
        blended = 0.85 * uniform + 0.15 * mean_p
        blended = blended / float(np.sum(blended))
        return [round(float(x), 6) for x in blended], {
            "status": "accepted_unknowable",
            "norm_ent": round(norm_ent, 4),
            "missing_votes": missing_evidence_votes,
        }

    if is_buried_cand:
        if label_index is None or not (0 <= label_index < k_opts):
            return None, {"status": "rejected_buried_no_label"}
        p_gt = float(mean_p[label_index])
        if argmax_idx != label_index or p_gt < 0.55:
            return None, {
                "status": "rejected_buried_noisy",
                "p_gt": round(p_gt, 4),
                "norm_ent": round(norm_ent, 4),
            }
        gt_vec = np.zeros(k_opts, dtype=np.float64)
        gt_vec[label_index] = 1.0
        blended = 0.85 * mean_p + 0.15 * gt_vec
        blended = blended / float(np.sum(blended))
        return [round(float(x), 6) for x in blended], {
            "status": "accepted_buried",
            "p_gt": round(p_gt, 4),
            "norm_ent": round(norm_ent, 4),
        }

    # Standard real training item with ground-truth label_index
    if label_index is None or not (0 <= label_index < k_opts):
        return [round(float(x), 6) for x in mean_p], {"status": "unlabeled_teacher_only", "norm_ent": round(norm_ent, 4)}

    gt_vec = np.zeros(k_opts, dtype=np.float64)
    gt_vec[label_index] = 1.0
    p_gt = float(mean_p[label_index])
    agrees = argmax_idx == label_index
    is_ambiguous = source in AMBIGUOUS_SOURCES

    if agrees:
        alpha = 0.85 if not is_ambiguous else 0.90
        blended = alpha * mean_p + (1.0 - alpha) * gt_vec
        status = "agree_soft"
    elif is_ambiguous and p_gt >= 0.15:
        blended = 0.75 * mean_p + 0.25 * gt_vec
        status = "ambiguous_blend"
    elif p_gt >= 0.20:
        blended = 0.50 * mean_p + 0.50 * gt_vec
        status = "close_disagree_blend"
    else:
        blended = 0.25 * mean_p + 0.75 * gt_vec
        status = "conflict_gt_anchored"

    blended = blended / float(np.sum(blended))
    return [round(float(x), 6) for x in blended], {
        "status": status,
        "agrees": agrees,
        "p_gt": round(p_gt, 4),
        "norm_ent": round(norm_ent, 4),
    }


def permute_soft_targets(soft_targets: list[float], perm: list[int]) -> list[float]:
    """Align soft_targets from record `a` to symmetry twin `b` where b.options[new_i] == a.options[perm[new_i]]."""
    return [soft_targets[orig_i] for orig_i in perm]


def load_jsonl_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cache
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                cache[row["id"]] = row
    return cache


load_teacher_cache = load_jsonl_cache


async def run_active_mining(
    student_state_path: str,
    base_model: str,
    pool_examples: list[DecisionExample],
    cache_path: Path,
    batch_size: int = 48,
    pipeline_depth: int = 3,
    max_seq_len: int = 4096,
) -> dict[str, dict[str, Any]]:
    """Score pool_examples with v4_step_100 via pipelined Tinker forward() at $0.00/token."""
    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from decisions.train_tinker import make_candidate_2d_datum

    if ":free" not in base_model:
        raise ValueError(f"Active mining must run on a :free model ($0.00), got {base_model!r}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_jsonl_cache(cache_path)
    todo = [ex for ex in pool_examples if ex.id not in cache]
    print(f"[Active Mining $0.00] pool={len(pool_examples)}, cached={len(cache)}, remaining={len(todo)}", flush=True)
    if not todo:
        return cache

    tokenizer = get_tokenizer(base_model)
    renderer = get_renderer(model_info.get_recommended_renderer_name(base_model), tokenizer)
    opt_map = {ch: int(tokenizer.encode(ch, add_special_tokens=False)[0]) for ch in OPTION_LETTERS}

    sc = tinker.ServiceClient()
    print(f"[Active Mining] Loading student state: {student_state_path}", flush=True)
    tc = await sc.create_training_client_from_state(student_state_path)

    batches: list[tuple[list[DecisionExample], list[Any]]] = []
    for start in range(0, len(todo), batch_size):
        chunk = todo[start : start + batch_size]
        datums = [make_candidate_2d_datum(renderer, opt_map, ex, max_seq_len)[0] for ex in chunk]
        batches.append((chunk, datums))

    done = 0
    wrong_cnt = 0
    t0 = time.perf_counter()
    with cache_path.open("a", encoding="utf-8") as fh:
        for w_start in range(0, len(batches), pipeline_depth):
            window = batches[w_start : w_start + pipeline_depth]
            futs = [tc.forward(datums, "cross_entropy") for _, datums in window]
            results = [await f for f in futs]
            for (chunk, _), fwd in zip(window, results):
                for ex, out in zip(chunk, fwd.loss_fn_outputs):
                    cand_lps = out["logprobs"].to_torch()[-1].float().numpy()
                    probs = softmax_np(cand_lps, temperature=1.0)
                    h = compute_hardness_score(probs, int(ex.label_index or 0))
                    row = {"id": ex.id, "source": ex.source, **h}
                    cache[ex.id] = row
                    fh.write(json.dumps(row) + "\n")
                    wrong_cnt += int(h["wrong"])
                done += len(chunk)
            fh.flush()
            dt = time.perf_counter() - t0
            rate = done / max(dt, 1e-6)
            eta_m = (len(todo) - done) / max(rate, 1e-6) / 60.0
            print(
                f"  [mine] {done}/{len(todo)} | wrong={wrong_cnt} ({100*wrong_cnt/max(done,1):.1f}%) | "
                f"{rate:.1f} items/s | ETA {eta_m:.1f}m",
                flush=True,
            )
    return cache


def select_distillation_candidates(
    train_records: list[dict[str, Any]],
    source_quotas: dict[str, int],
    n_unknowable: int,
    n_buried: int = 0,
    mine_scores: dict[str, dict[str, Any]] | None = None,
    seed: int = 2026,
) -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    """Select active-mined hard+MCQ items + unknowable + buried candidates from clean train_records."""
    rng = random.Random(seed)
    by_src: dict[str, list[DecisionExample]] = {}
    for rec in train_records:
        ex = DecisionExample.from_dict(rec["a"])
        by_src.setdefault(ex.source, []).append(ex)

    real_selected: list[DecisionExample] = []
    for src, quota in source_quotas.items():
        pool = list(by_src.get(src, []))
        rng.shuffle(pool)  # deterministic tie-breaker
        if mine_scores:
            pool.sort(key=lambda e: float(mine_scores.get(e.id, {}).get("hardness", -1.0)), reverse=True)
        real_selected.extend(pool[:quota])

    # Evidence-ablated unknowable candidates from policy/case sources
    unk_pool_srcs = ("compositional", "legacy_policy", "hard_tradeoff", "hard_temporal_numeric", "hard_long_policy", "hard_judge")
    unk_base: list[DecisionExample] = []
    for src in unk_pool_srcs:
        unk_base.extend(by_src.get(src, []))
    rng.shuffle(unk_base)
    if mine_scores:
        # Prefer cases where student is reasonably competent intact (so ablation creates clean contrast)
        unk_base.sort(key=lambda e: float(mine_scores.get(e.id, {}).get("brier", 0.5)))

    unk_selected: list[DecisionExample] = []
    for ex in unk_base:
        if len(unk_selected) >= n_unknowable:
            break
        cand = make_evidence_ablated_candidate(ex, rng)
        if cand is not None:
            unk_selected.append(cand)

    # Buried-needle candidates using distractors strictly from clean train docs
    buried_selected: list[DecisionExample] = []
    if n_buried > 0:
        distractors = [
            ex.state[:500]
            for src in ("cfpb", "agnews", "dbpedia14", "yelp", "imdb")
            for ex in by_src.get(src, [])
            if len(ex.state) >= 120
        ]
        rng.shuffle(distractors)
        buried_srcs = ("boolq", "mnli", "compositional", "legacy_policy", "hard_long_policy", "hard_multi_hop", "hard_ambiguous")
        buried_base = [
            ex
            for src in buried_srcs
            for ex in by_src.get(src, [])
            if 50 <= len(ex.state) <= 1600
        ]
        rng.shuffle(buried_base)
        for ex in buried_base:
            if len(buried_selected) >= n_buried:
                break
            cand = make_buried_needle_candidate(ex, distractors, rng)
            if cand is not None:
                buried_selected.append(cand)

    return real_selected, unk_selected, buried_selected


def estimate_usd(prefill_toks: int, cached_prefill_toks: int, output_toks: int) -> float:
    return (
        (prefill_toks / 1e6) * PRICE_PREFILL_PER_M
        + (cached_prefill_toks / 1e6) * PRICE_CACHED_PREFILL_PER_M
        + (output_toks / 1e6) * PRICE_OUTPUT_PER_M
    )


async def run_teacher_labeling(
    model_name: str,
    candidates: list[tuple[DecisionExample, CandidateKind]],
    cache_path: Path,
    num_samples: int = 4,
    effort: float = 0.5,
    temperature: float = 0.7,
    teacher_temp: float = 1.5,
    max_think_tokens: int = 1536,
    concurrency: int = 16,
    max_usd: float = 5.50,
    max_seq_len: int = 8192,
) -> dict[str, dict[str, Any]]:
    import tinker
    from tinker import types
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_jsonl_cache(cache_path)
    todo = [(ex, kind) for ex, kind in candidates if ex.id not in cache]
    print(f"Teacher cache: {len(cache)} already labeled, {len(todo)} remaining.", flush=True)
    if not todo:
        return cache

    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(model_info.get_recommended_renderer_name(model_name), tokenizer)
    opt_map = {ch: int(tokenizer.encode(ch, add_special_tokens=False)[0]) for ch in OPTION_LETTERS}
    stop_seqs = renderer.get_stop_sequences()

    sc = tinker.ServiceClient()
    sampler = await sc.create_sampling_client(base_model=model_name)

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {
        "prefill_tokens": 0,
        "cached_prefill_tokens": 0,
        "output_tokens": 0,
        "done": 0,
        "errors": 0,
        "budget_stopped": False,
    }
    t0 = time.perf_counter()

    with cache_path.open("a", encoding="utf-8") as out_fh:

        async def label_one(ex: DecisionExample, kind: CandidateKind) -> None:
            if stats["budget_stopped"]:
                return

            prompt_ids = build_thinking_prompt_ids(renderer, ex, effort=effort, max_seq_len=max_seq_len)
            opt_ids = [opt_map[ltr] for ltr in ex.letters()]

            async with sem:
                if stats["budget_stopped"]:
                    return
                try:
                    gen_resp = await sampler.sample(
                        prompt=types.ModelInput.from_ints(prompt_ids),
                        num_samples=num_samples,
                        sampling_params=types.SamplingParams(
                            max_tokens=max_think_tokens,
                            temperature=temperature,
                            stop=stop_seqs,
                        ),
                    )
                except Exception as exc:
                    async with lock:
                        stats["errors"] += 1
                        print(f"  [warn] gen failed for {ex.id}: {exc}", flush=True)
                    return

                item_prefill = len(prompt_ids)
                item_cached_prefill = 0
                item_output = 0
                sample_logits: list[list[float]] = []
                missing_votes = 0

                lp_futs = []
                for seq in gen_resp.sequences:
                    gen_tokens = list(seq.tokens)
                    item_output += len(gen_tokens)
                    if kind == "unknowable":
                        parsed_msg, _ = renderer.parse_response(gen_tokens)
                        think_text = " ".join(
                            c.get("thinking", "")
                            for c in parsed_msg.get("content", [])
                            if isinstance(c, dict) and c.get("type") == "thinking"
                        )
                        if MISSING_EVIDENCE_PATTERNS.search(think_text):
                            missing_votes += 1

                    open_pos = find_subseq(gen_tokens, ASSISTANT_OPEN_TOKENS)
                    if open_pos >= 0:
                        prefix_before_answer = prompt_ids + gen_tokens[: open_pos + len(ASSISTANT_OPEN_TOKENS)]
                    else:
                        prefix_before_answer = prompt_ids + gen_tokens + [END_MESSAGE_TOKEN, *ASSISTANT_OPEN_TOKENS]

                    item_cached_prefill += len(prefix_before_answer) + 1
                    item_output += 1
                    lp_futs.append(
                        sampler.sample(
                            prompt=types.ModelInput.from_ints(prefix_before_answer + [opt_ids[0]]),
                            num_samples=1,
                            sampling_params=types.SamplingParams(max_tokens=1, temperature=0.0),
                            include_prompt_logprobs=True,
                            topk_prompt_logprobs=20,
                        )
                    )

                try:
                    lp_resps = await asyncio.gather(*lp_futs)
                except Exception as exc:
                    async with lock:
                        stats["errors"] += 1
                        print(f"  [warn] logprob probe failed for {ex.id}: {exc}", flush=True)
                    return

                for lp_resp in lp_resps:
                    sample_logits.append(extract_cand_logits(lp_resp.topk_prompt_logprobs[-1], opt_ids))

            soft_targets, diag = blend_teacher_soft_targets(
                sample_logits_list=sample_logits,
                label_index=ex.label_index,
                source=ex.source,
                teacher_temp=teacher_temp,
                is_unknowable_cand=(kind == "unknowable"),
                missing_evidence_votes=missing_votes,
                is_buried_cand=(kind == "buried"),
            )

            record = {
                "id": ex.id,
                "source": ex.source,
                "kind": kind,
                "soft_targets": soft_targets,
                "diag": diag,
                "tokens": {
                    "prefill": item_prefill,
                    "cached_prefill": item_cached_prefill,
                    "output": item_output,
                },
            }

            async with lock:
                stats["prefill_tokens"] += item_prefill
                stats["cached_prefill_tokens"] += item_cached_prefill
                stats["output_tokens"] += item_output
                stats["done"] += 1
                cache[ex.id] = record
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()

                usd_now = estimate_usd(
                    stats["prefill_tokens"],
                    stats["cached_prefill_tokens"],
                    stats["output_tokens"],
                )
                if usd_now >= max_usd and not stats["budget_stopped"]:
                    stats["budget_stopped"] = True
                    print(f"  [BUDGET CAP] Hit ${usd_now:.3f} >= ${max_usd:.2f}; stopping new submissions cleanly.", flush=True)

                if stats["done"] % 50 == 0 or stats["done"] == len(todo):
                    dt = time.perf_counter() - t0
                    avg_out = stats["output_tokens"] / max(stats["done"] * num_samples, 1)
                    rate = stats["done"] / max(dt, 1e-6)
                    eta_m = (len(todo) - stats["done"]) / max(rate, 1e-6) / 60.0
                    print(
                        f"  [distill] {stats['done']}/{len(todo)} | avg_out={avg_out:.0f} tok/sample | "
                        f"est_usd=${usd_now:.3f}/${max_usd:.2f} | {rate:.2f} items/s | ETA {eta_m:.1f}m",
                        flush=True,
                    )

        await asyncio.gather(*(label_one(ex, kind) for ex, kind in todo))

    final_usd = estimate_usd(stats["prefill_tokens"], stats["cached_prefill_tokens"], stats["output_tokens"])
    print(
        f"Teacher labeling complete: +{stats['done']} items (errors={stats['errors']}, "
        f"session_est_usd=${final_usd:.3f})",
        flush=True,
    )
    return cache


def _stratified_sample_records(records: list[dict[str, Any]], target_n: int, rng: random.Random) -> list[dict[str, Any]]:
    if target_n < 0 or len(records) <= target_n:
        return list(records)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_src.setdefault(rec["a"]["source"], []).append(rec)
    for lst in by_src.values():
        rng.shuffle(lst)
    out: list[dict[str, Any]] = []
    sources = sorted(by_src.keys())
    idx = {s: 0 for s in sources}
    while len(out) < target_n:
        progressed = False
        for s in sources:
            if idx[s] < len(by_src[s]):
                out.append(by_src[s][idx[s]])
                idx[s] += 1
                progressed = True
                if len(out) >= target_n:
                    break
        if not progressed:
            break
    return out


def _pair_and_append(
    items: list[DecisionExample],
    out_records: list[dict[str, Any]],
    rng: random.Random,
    pair_prob: float = 0.5,
) -> int:
    pairs_added = 0
    for idx, ex in enumerate(items):
        if rng.random() < pair_prob:
            twin_pair = make_negated_noul_twin(ex) if (ex.decision_type == "noul" and rng.random() < 0.5) else None
            if twin_pair is None:
                twin_pair = make_permuted_twin(ex, rng, swap_letters=(idx % 4 == 0))
            twin, perm = twin_pair
            out_records.append({"kind": "pair", "a": ex.to_dict(), "b": twin.to_dict(), "perm": perm})
            pairs_added += 1
        else:
            out_records.append({"kind": "single", "a": ex.to_dict()})
    return pairs_added


def assemble_v5_dataset(
    base_data_dir: Path,
    out_dir: Path,
    teacher_cache: dict[str, dict[str, Any]],
    unk_candidates: list[DecisionExample],
    buried_candidates: list[DecisionExample] | None = None,
    replay_anchors: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build tight ~5,000-record data_v5/ (all distilled items + clean replay anchors, byte-identical evals)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("eval_jevbench_231.jsonl", "eval_transfer_v9.jsonl", "eval_symmetry.jsonl", "calibration.jsonl"):
        shutil.copy2(base_data_dir / fname, out_dir / fname)

    eval_items = (
        read_jsonl(out_dir / "eval_jevbench_231.jsonl")
        + read_jsonl(out_dir / "eval_transfer_v9.jsonl")
        + read_jsonl(out_dir / "calibration.jsonl")
    )

    base_train = [
        json.loads(l)
        for l in (base_data_dir / "train_paired.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    rng = random.Random(seed)
    status_counts: Counter[str] = Counter()
    distilled_real_recs: list[dict[str, Any]] = []
    undistilled_recs: list[dict[str, Any]] = []
    upgraded_pairs = 0

    for rec in base_train:
        rec_copy = json.loads(json.dumps(rec))
        ex_id = rec_copy["a"]["id"]
        hit = teacher_cache.get(ex_id)
        if hit and hit.get("soft_targets") is not None:
            st = hit["soft_targets"]
            rec_copy["a"]["soft_targets"] = st
            rec_copy["a"].setdefault("metadata", {})["distill_status"] = hit["diag"].get("status", "distilled")
            status_counts[hit["diag"].get("status", "distilled")] += 1
            if rec_copy["kind"] == "pair":
                rec_copy["b"]["soft_targets"] = permute_soft_targets(st, rec_copy["perm"])
                rec_copy["b"].setdefault("metadata", {})["distill_status"] = hit["diag"].get("status", "distilled")
                upgraded_pairs += 1
            distilled_real_recs.append(rec_copy)
        else:
            undistilled_recs.append(rec_copy)

    # Sample clean replay anchors (fixes dilution trap!)
    replay_selected = _stratified_sample_records(undistilled_recs, replay_anchors, rng)
    out_records: list[dict[str, Any]] = list(distilled_real_recs) + list(replay_selected)

    def collect_oracle_accepted(cands: list[DecisionExample], default_status: str) -> tuple[list[DecisionExample], int, int]:
        accepted: list[DecisionExample] = []
        rejected = 0
        for cand in cands:
            hit = teacher_cache.get(cand.id)
            if not hit:
                continue
            if hit.get("soft_targets") is None:
                rejected += 1
                status_counts[hit["diag"].get("status", "rejected")] += 1
                continue
            cand_copy = DecisionExample.from_dict(cand.to_dict())
            cand_copy.soft_targets = hit["soft_targets"]
            cand_copy.metadata["distill_status"] = hit["diag"].get("status", default_status)
            accepted.append(cand_copy)
            status_counts[hit["diag"].get("status", default_status)] += 1
        accepted, dropped = filter_contaminated(accepted, eval_items)
        return accepted, rejected, dropped

    accepted_unks, rejected_unks, dropped_unk = collect_oracle_accepted(unk_candidates, "accepted_unknowable")
    accepted_buried, rejected_buried, dropped_buried = collect_oracle_accepted(
        buried_candidates or [], "accepted_buried"
    )

    unk_pairs_added = _pair_and_append(accepted_unks, out_records, rng, pair_prob=0.5)
    buried_pairs_added = _pair_and_append(accepted_buried, out_records, rng, pair_prob=0.5)

    rng.shuffle(out_records)
    with (out_dir / "train_paired.jsonl").open("w", encoding="utf-8") as fh:
        for rec in out_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_sym = sum(1 for r in out_records if r["kind"] == "pair")
    total_distilled = len(distilled_real_recs) + len(accepted_unks) + len(accepted_buried)
    manifest = {
        "base_data_dir": str(base_data_dir),
        "train_records": len(out_records),
        "train_symmetry_pairs": n_sym,
        "distilled_total_records": total_distilled,
        "distilled_fraction": round(total_distilled / max(len(out_records), 1), 4),
        "replay_anchor_records": len(replay_selected),
        "distilled_real_records": len(distilled_real_recs),
        "distilled_real_pairs_propagated": upgraded_pairs,
        "oracle_accepted_unknowable": len(accepted_unks),
        "oracle_rejected_unknowable": rejected_unks,
        "dropped_unk_contaminated": dropped_unk,
        "unknowable_pairs_added": unk_pairs_added,
        "oracle_accepted_buried": len(accepted_buried),
        "oracle_rejected_buried": rejected_buried,
        "dropped_buried_contaminated": dropped_buried,
        "buried_pairs_added": buried_pairs_added,
        "distill_status_counts": dict(status_counts),
        "train_types": dict(Counter(r["a"]["decision_type"] for r in out_records)),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_quotas(total_real: int) -> dict[str, int]:
    base_sum = sum(DEFAULT_SOURCE_QUOTAS.values())
    scale = total_real / max(base_sum, 1)
    return {k: max(1, int(round(v * scale))) for k, v in DEFAULT_SOURCE_QUOTAS.items()}


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-data-dir", type=Path, default=Path("data_v4"))
    ap.add_argument("--out-dir", type=Path, default=Path("data_v5"))
    ap.add_argument("--teacher-model", default="thinkingmachines/Inkling-2-Small")
    ap.add_argument("--student-model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument(
        "--mine-from-state",
        type=str,
        default="tinker://44957c95-34d2-595d-a937-d73b8595f5d0:train:0/weights/inkling2_decision_v4_step_100",
        help="Tinker weights/ state checkpoint for $0.00 active hard-example mining (empty to disable)",
    )
    ap.add_argument("--real-budget-items", type=int, default=2250, help="Number of active-mined hard+MCQ items to distill")
    ap.add_argument("--unk-budget-items", type=int, default=450, help="Number of evidence-ablated candidates for oracle verification")
    ap.add_argument("--buried-budget-items", type=int, default=300, help="Number of buried-needle candidates for oracle verification")
    ap.add_argument("--replay-anchors", type=int, default=2000, help="Number of clean v4 replay anchors to mix with distilled items (-1 = keep all)")
    ap.add_argument("--num-samples", type=int, default=4)
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--teacher-temp", type=float, default=1.5)
    ap.add_argument("--max-think-tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-usd", type=float, default=5.50, help="Hard USD budget guardrail")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--mine-only", action="store_true", help="Only run $0.00 active mining and exit")
    ap.add_argument("--dry-run", action="store_true", help="Show candidate plan & cost estimate without calling teacher API")
    args = ap.parse_args()

    train_records = [
        json.loads(l)
        for l in (args.base_data_dir / "train_paired.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    quotas = parse_quotas(args.real_budget_items)

    # Stage 1: Zero-cost active hard-example mining with v4_step_100 on :free
    mine_scores: dict[str, dict[str, Any]] | None = None
    if args.mine_from_state:
        mine_pool = [
            DecisionExample.from_dict(rec["a"])
            for rec in train_records
            if rec["a"]["source"] in quotas
        ]
        mine_cache_path = args.out_dir / "student_mine_cache.jsonl"
        if args.dry_run and mine_cache_path.exists():
            mine_scores = load_jsonl_cache(mine_cache_path)
        elif not args.dry_run:
            mine_scores = asyncio.run(
                run_active_mining(
                    student_state_path=args.mine_from_state,
                    base_model=args.student_model,
                    pool_examples=mine_pool,
                    cache_path=mine_cache_path,
                )
            )

    real_cands, unk_cands, buried_cands = select_distillation_candidates(
        train_records,
        source_quotas=quotas,
        n_unknowable=args.unk_budget_items,
        n_buried=args.buried_budget_items,
        mine_scores=mine_scores,
        seed=args.seed,
    )

    if mine_scores:
        sel_wrong = sum(1 for e in real_cands if mine_scores.get(e.id, {}).get("wrong", 0.0) >= 0.5)
        sel_brier = float(np.mean([mine_scores.get(e.id, {}).get("brier", 0.0) for e in real_cands]))
        pool_brier = float(np.mean([v["brier"] for v in mine_scores.values()]))
        print(
            f"[Active Mining Selection] Selected {len(real_cands)} hardest items: "
            f"{sel_wrong}/{len(real_cands)} ({100*sel_wrong/max(len(real_cands),1):.1f}%) WRONG by v4_step_100 | "
            f"mean Brier={sel_brier:.4f} (vs pool avg {pool_brier:.4f})",
            flush=True,
        )

    if args.mine_only:
        return

    all_cands: list[tuple[DecisionExample, CandidateKind]] = (
        [(ex, "real") for ex in real_cands]
        + [(ex, "unknowable") for ex in unk_cands]
        + [(ex, "buried") for ex in buried_cands]
    )

    cache_path = args.out_dir / "teacher_cache.jsonl"
    existing = load_jsonl_cache(cache_path)
    remaining = [(ex, k) for ex, k in all_cands if ex.id not in existing]

    est_prefill = len(remaining) * 400
    est_output = len(remaining) * args.num_samples * 330
    est_cached = len(remaining) * args.num_samples * (400 + 330)
    est_cost = estimate_usd(est_prefill, est_cached, est_output)

    print("=== Distillation Plan (v5: Inkling-2-Small -> Inkling-2-Mini) ===")
    print(f"Teacher model    : {args.teacher_model} (effort={args.effort}, K={args.num_samples}, temp={args.temperature})")
    print(f"Real candidates  : {len(real_cands)} ({dict(Counter(e.source for e in real_cands))})")
    print(f"Unk candidates   : {len(unk_cands)} (oracle-verified missing-evidence twins)")
    print(f"Buried candidates: {len(buried_cands)} (oracle-verified buried-needle twins)")
    print(f"Replay anchors   : {args.replay_anchors} clean v4 records")
    print(f"Total / Cached   : {len(all_cands)} total | {len(existing)} cached | {len(remaining)} to query")
    print(f"Est. API cost    : ~${est_cost:.2f} (budget cap=${args.max_usd:.2f})")

    if args.dry_run:
        return

    cache = asyncio.run(
        run_teacher_labeling(
            model_name=args.teacher_model,
            candidates=all_cands,
            cache_path=cache_path,
            num_samples=args.num_samples,
            effort=args.effort,
            temperature=args.temperature,
            teacher_temp=args.teacher_temp,
            max_think_tokens=args.max_think_tokens,
            concurrency=args.concurrency,
            max_usd=args.max_usd,
        )
    )
    manifest = assemble_v5_dataset(
        base_data_dir=args.base_data_dir,
        out_dir=args.out_dir,
        teacher_cache=cache,
        unk_candidates=unk_cands,
        buried_candidates=buried_cands,
        replay_anchors=args.replay_anchors,
        seed=args.seed,
    )
    print("\n=== data_v5 Manifest ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
