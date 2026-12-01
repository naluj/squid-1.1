"""Build leak-free data_v9 for Inkling-2-Mini (Tinker :free).

Implements four targeted upgrades plus Paperclip receipt/injection reinforcement:
  Pillar 1 — Symmetry Hardening:
    - Diverse 6-template 4-form MCQ symmetry groups (`make_mcq_4form_record_v9`)
    - 4-form ordinal `score` symmetry groups (`make_score_4form_record_v9`)
    - Borderline soft-target consistency 4-form groups on flipped/low-conf factual items
  Pillar 2 — PhD STEM & Factual Self-Knowledge Mining:
    - Leak-free ~3,200-item pool from SuperGPQA, non-eval MMLU-Pro, SciQ train, and data_v4 hard/knowledge MCQs
    - Model-specific mining via `mine-tinker` ($0 on Inkling-2-Mini :free)
    - Calibrated `both_wrong`-only declines (~65% PhD STEM) + ~1,500 known-stable answer anchors (`known_decline_mass=0.025`)
  Pillar 3 — Structured-Profile Ordinal `score` & Multi-Option `choice` (for EvalSafe-O*NET):
    - 1,600 real `nvidia/HelpSteer2` (train) 0-4 rubric evaluations across all 5 attributes
    - 900 disjoint synthetic structured-profile ordinal `score` items (4-7 levels across 6 non-O*NET domains)
    - 500 multi-option `choice` items (6-30 options across disjoint classification/triage taxonomies)
    - Upgraded `calibration.jsonl` adding held-out HelpSteer2 validation + held-out structured `score`/`choice`
  Pillar 4 — Scaled When2Call with Hard `tool_call` Negatives:
    - ~5,500 records from `when2call_train_pref.jsonl` + `when2call_train_sft.jsonl` (0 overlap with test)
    - 51% `tool_call` / 29% `cannot_answer` / 20% `request_for_info`, with mutated-arg & same-schema wrong-tool distractors
    - 700 full diverse 4-form AA-Symmetry groups
  Paperclip Receipt & Prompt-Injection Reinforcement:
    - 2 new long-doc rubric domains (Hospitality Receipt Reconciliation + Clinical Billing Audit) with multi-step decimal/tax/tip math
    - +240 extra clean-vs-injected invariance pairs using strictly disjoint training-only injection templates

Three subcommands:
  1) prepare     : Build the leak-free PhD STEM + factual mining pool (`runs/mine_v9/`)
  2) mine-tinker : Score the pool on Tinker :free ($0.00) with zero-shot Inkling-2-Mini
  3) build       : Assemble full `data_v9` (~21k-22k unique records) + `calibration.jsonl` + leak audit
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import copy
import gzip
import json
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from decisions.datasets import read_jsonl
from decisions.schema import (
    EXTENDED_OPTION_LABELS,
    DecisionExample,
    make_permuted_twin,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_aa_proxy import W2C_SYSTEM  # noqa: E402
from build_aa_analogs import AA_DECLINE_PHRASINGS  # noqa: E402
from build_data_v7 import (  # noqa: E402
    EVAL_HELD_OUT_INJECTIONS,
    TRAIN_INJECTION_TEMPLATES,
    W2C_QUESTIONS_ALT,
    _norm,
    build_safety_pillar,
    collect_forbidden_sets,
    is_contaminated,
)
from build_data_v8 import (  # noqa: E402
    LONG_DOC_TRAIN_INJECTIONS,
    _fmt_date_varied,
    _long_filler,
    _make_doc_examples,
    _maybe_ocr_noise,
    _mcq_opts,
)

HARD_SOURCES_V4 = (
    "hard_ambiguous",
    "hard_multi_hop",
    "hard_temporal_numeric",
    "hard_judge",
    "hard_tradeoff",
    "hard_probability",
    "hard_long_policy",
)
KNOWLEDGE_SOURCES_V4 = ("arc", "csqa", "openbookqa")


# ---------------------------------------------------------------------------
# 0. Exhaustive Leak-Free Contamination Screen
# ---------------------------------------------------------------------------


def collect_forbidden_sets_v9(
    data_v5_dir: Path,
    aa_cache_dir: Path,
    aa_phase0_dir: Path,
    token: str | None,
) -> tuple[set[str], set[str], set[Any]]:
    """Collect normalized states & prefixes from ALL internal, AA, and public eval splits."""
    exact, pref = collect_forbidden_sets(data_v5_dir, aa_cache_dir, aa_phase0_dir, token)
    extra_texts: list[str] = []
    mmlu_pro_eval_qids: set[Any] = set()

    # HLE test
    hle_p = aa_cache_dir / "hle_test.parquet"
    if not hle_p.exists():
        hle_p = Path("aa_cache/hle_test.parquet")
    if hle_p.exists():
        df_hle = pd.read_parquet(hle_p)
        for col in ("question", "Question", "prompt"):
            if col in df_hle.columns:
                extra_texts.extend(str(x) for x in df_hle[col].dropna().tolist())
                break

    # GPQA-Diamond
    try:
        p_gpqa = hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset", token=token)
        df_gpqa = pd.read_csv(p_gpqa)
        extra_texts.extend(str(x) for x in df_gpqa["Question"].dropna().tolist())
    except Exception:
        pass

    # MMLU-Pro 1k eval split (exact seed=2026 indices from eval_public_benchmarks.py)
    try:
        p_mp = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset", token=token)
        df_mp = pd.read_parquet(p_mp)
        rng_mp = random.Random(2026)
        indices = list(range(len(df_mp)))
        rng_mp.shuffle(indices)
        for idx in indices[:1000]:
            row = df_mp.iloc[idx]
            mmlu_pro_eval_qids.add(row["question_id"])
            extra_texts.append(str(row["question"]))
    except Exception:
        pass

    # Aegis 2.0 test.json
    try:
        p_aeg_t = hf_hub_download("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "test.json", repo_type="dataset", token=token)
        for r in json.loads(Path(p_aeg_t).read_text(encoding="utf-8")):
            if r.get("prompt"):
                extra_texts.append(str(r["prompt"]))
            if r.get("response"):
                extra_texts.append(str(r["response"]))
    except Exception:
        pass

    # HelpSteer2 validation.jsonl.gz (held out exclusively for calibration_v9)
    try:
        p_hsv = hf_hub_download("nvidia/HelpSteer2", "validation.jsonl.gz", repo_type="dataset", token=token)
        with gzip.open(p_hsv, "rt", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                if r.get("prompt"):
                    extra_texts.append(str(r["prompt"]))
                if r.get("response"):
                    extra_texts.append(str(r["response"]))
    except Exception:
        pass

    for t in extra_texts:
        s = _norm(t)
        if len(s) >= 20:
            exact.add(s)
        if len(s) >= 80:
            pref.add(s[:120])

    return exact, pref, mmlu_pro_eval_qids


def _extract_check_text(st: str) -> str:
    if "User:" in st and W2C_SYSTEM in st:
        return st.split("User:", 1)[1]
    if st.startswith("User prompt:\n"):
        return st.split("User prompt:\n", 1)[1]
    return st


# ---------------------------------------------------------------------------
# 1. Diverse 6-Template 4-Form AA-Symmetry Builders (Pillar 1)
# ---------------------------------------------------------------------------

_LEAD_INS = [
    "Carefully evaluate the choices.",
    "Review the state above and pick the best answer.",
    "Based on the information provided, choose the single best option.",
    "Evaluate each candidate carefully before selecting.",
    "Determine the most accurate choice below.",
    "Select the single option that best answers the question.",
]

_OPT_WRAPPERS = [
    lambda _i, o: f"Choose this if the right response is: {o}",
    lambda _i, o: f"Select when the best answer is: {o}",
    lambda _i, o: f"Answer: {o}",
    lambda i, o: f"Choice #{i + 1}: {o}",
    lambda _i, o: f"Option — {o}",
    lambda _i, o: f"Respond with: {o}",
]


def _format_in_state_block(opts_in_order: list[str], style: int) -> tuple[str, Any]:
    """Format candidate options directly inside the state in 6 varied list/structured styles."""
    if style == 0:
        block = "\n".join(f"- Option {i + 1}: {o}" for i, o in enumerate(opts_in_order))
        return f"Candidate options:\n{block}", (lambda i, o: f"Option {i + 1} ({o[:85]})")
    if style == 1:
        block = "\n".join(f"{i + 1}. {o}" for i, o in enumerate(opts_in_order))
        return f"Numbered choices:\n{block}", (lambda i, o: f"Choice {i + 1}: {o[:85]}")
    if style == 2:
        block = "\n".join(f"[{chr(65 + i)}] {o}" for i, o in enumerate(opts_in_order))
        return f"Available answers:\n{block}", (lambda i, o: f"[{chr(65 + i)}] {o[:85]}")
    if style == 3:
        obj = {f"option_{i + 1}": o for i, o in enumerate(opts_in_order)}
        block = json.dumps(obj, ensure_ascii=False, indent=2)
        return f"Options (JSON):\n{block}", (lambda i, o: f"option_{i + 1}: {o[:85]}")
    if style == 4:
        block = "\n".join(f"  - id: opt_{i + 1}\n    text: {json.dumps(o, ensure_ascii=False)}" for i, o in enumerate(opts_in_order))
        return f"options_yaml:\n{block}", (lambda i, o: f"opt_{i + 1} ({o[:85]})")
    block = "\n".join(f"* ({i + 1}) {o}" for i, o in enumerate(opts_in_order))
    return f"Possible responses:\n{block}", (lambda i, o: f"({i + 1}) {o[:85]}")


def make_mcq_4form_record_v9(ex: DecisionExample, rng: random.Random) -> dict[str, Any]:
    """Build a diverse 4-form AA-Symmetry group sampling across 6+ in-state & rewording templates."""
    k = len(ex.options)
    y_orig = (
        list(ex.soft_targets)
        if ex.soft_targets is not None
        else [1.0 if i == int(ex.label_index or 0) else 0.0 for i in range(k)]
    )

    def build_form(suffix: str, perm: list[int], state: str, question: str, opts_fn: Any) -> DecisionExample:
        new_opts = [opts_fn(i, ex.options[orig_i]) for i, orig_i in enumerate(perm)]
        new_soft = [y_orig[orig_i] for orig_i in perm]
        new_lbl = int(np.argmax(new_soft))
        return DecisionExample(
            id=f"{ex.id}__{suffix}",
            source=ex.source,
            split="train",
            decision_type=ex.decision_type,
            state=state,
            question=question,
            options=new_opts,
            label_index=new_lbl,
            soft_targets=new_soft,
            family=ex.family,
            group_id=ex.id,
        )

    def rand_perm(exclude: list[list[int]]) -> list[int]:
        p = list(range(k))
        for _ in range(8):
            rng.shuffle(p)
            if p not in exclude:
                return list(p)
        # Fallback cyclic shift
        return p[1:] + p[:1]

    p0 = list(range(k))
    f0 = build_form("f0", p0, ex.state, ex.question, lambda _i, o: o)

    # Form 1: options written into state using one of 6 list/JSON/YAML styles + shuffled
    p1 = rand_perm([p0])
    style1 = rng.randint(0, 5)
    in_state1, fn1 = _format_in_state_block([ex.options[orig_i] for orig_i in p1], style1)
    f1 = build_form("f1", p1, f"{ex.state}\n\n{in_state1}", ex.question, fn1)

    # Form 2: reframed question lead-in + varied option wrapper + shuffled
    p2 = rand_perm([p0, p1])
    lead = rng.choice(_LEAD_INS)
    wrapper = rng.choice(_OPT_WRAPPERS)
    f2 = build_form("f2", p2, ex.state, f"{lead} {ex.question}", wrapper)

    # Form 3: 50% reversed canonical, 50% second distinct in-state style + reversed
    p3 = list(reversed(p0))
    if rng.random() < 0.5:
        style3 = (style1 + rng.randint(1, 5)) % 6
        in_state3, fn3 = _format_in_state_block([ex.options[orig_i] for orig_i in p3], style3)
        f3 = build_form("f3", p3, f"{ex.state}\n\n{in_state3}", ex.question, fn3)
    else:
        f3 = build_form("f3", p3, ex.state, ex.question, lambda _i, o: o)

    return {
        "kind": "group",
        "forms": [f.to_dict() for f in (f0, f1, f2, f3)],
        "perms": [p0, p1, p2, p3],
    }


def make_score_4form_record_v9(ex: DecisionExample, rng: random.Random) -> dict[str, Any]:
    """Build a 4-form AA-Symmetry group for an ordered `score` decision (preserves ordinal semantics)."""
    k = len(ex.options)
    y_orig = (
        list(ex.soft_targets)
        if ex.soft_targets is not None
        else [1.0 if i == int(ex.label_index or 0) else 0.0 for i in range(k)]
    )

    def build_form(suffix: str, perm: list[int], state: str, question: str, opts_fn: Any) -> DecisionExample:
        new_opts = [opts_fn(i, ex.options[orig_i]) for i, orig_i in enumerate(perm)]
        new_soft = [y_orig[orig_i] for orig_i in perm]
        new_lbl = int(np.argmax(new_soft))
        return DecisionExample(
            id=f"{ex.id}__{suffix}",
            source=ex.source,
            split="train",
            decision_type="score",
            state=state,
            question=question,
            options=new_opts,
            label_index=new_lbl,
            soft_targets=new_soft,
            family=ex.family,
            group_id=ex.id,
        )

    p0 = list(range(k))
    f0 = build_form("f0", p0, ex.state, ex.question, lambda _i, o: o)

    # Form 1: scoring rubric explicitly embedded in state
    rubric_lines = "\n".join(f"- Level {o}" for o in ex.options)
    f1 = build_form(
        "f1",
        p0,
        f"{ex.state}\n\nScoring Scale:\n{rubric_lines}",
        ex.question,
        lambda _i, o: o,
    )

    # Form 2: reframed instruction + option wrapper
    f2 = build_form(
        "f2",
        p0,
        ex.state,
        f"Evaluate carefully against the rubric. {ex.question}",
        lambda _i, o: f"Rating {o}",
    )

    # Form 3: reversed scale order (high-to-low) so model isn't positionally biased on score scales
    p3 = list(reversed(p0))
    f3 = build_form("f3", p3, ex.state, ex.question, lambda _i, o: o)

    return {
        "kind": "group",
        "forms": [f.to_dict() for f in (f0, f1, f2, f3)],
        "perms": [p0, p0, p0, p3],
    }


# ---------------------------------------------------------------------------
# 2. Pillar 2: Prepare PhD STEM + Factual Mining Pool & Mine on Tinker ($0)
# ---------------------------------------------------------------------------


def prepare_pool(args: argparse.Namespace) -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    token = os.environ.get("HF_TOKEN")
    rng = random.Random(args.seed)

    exact_forb, pref_forb, mmlu_pro_eval_qids = collect_forbidden_sets_v9(
        args.data_v5_dir, args.aa_cache_dir, args.aa_phase0_dir, token
    )

    selected: list[tuple[DecisionExample, str]] = []
    seen_norm_q: set[str] = set()

    def _add_if_clean(ex: DecisionExample, bucket: str) -> bool:
        nq = _norm(ex.state)
        if nq in seen_norm_q:
            return False
        if is_contaminated(ex.state, exact_forb, pref_forb):
            return False
        if not (3 <= len(ex.options) <= 10):
            return False
        seen_norm_q.add(nq)
        selected.append((ex, bucket))
        return True

    # A) PhD STEM / Research — SuperGPQA (hard + middle, balanced across disciplines)
    p_sg = hf_hub_download("m-a-p/SuperGPQA", "SuperGPQA-all.jsonl", repo_type="dataset", token=token)
    sg_by_disc: dict[str, list[dict[str, Any]]] = {}
    with open(p_sg, encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r.get("difficulty") not in ("hard", "middle"):
                continue
            opts = [str(o).strip() for o in (r.get("options") or []) if str(o).strip()]
            al = str(r.get("answer_letter") or "").strip().upper()
            if not al or len(al) != 1:
                continue
            gold_idx = ord(al) - ord("A")
            if not (0 <= gold_idx < len(opts)) or not (4 <= len(opts) <= 10):
                continue
            q = str(r.get("question") or "").strip()
            if len(q) < 25 or len(q) > 2500:
                continue
            sg_by_disc.setdefault(str(r.get("discipline", "other")), []).append(
                {"uuid": r.get("uuid"), "q": q, "opts": opts, "gold": gold_idx, "diff": r.get("difficulty"), "disc": r.get("discipline")}
            )
    for arr in sg_by_disc.values():
        # Prefer hard items first, shuffled within tier
        hard_a = [x for x in arr if x["diff"] == "hard"]
        mid_a = [x for x in arr if x["diff"] == "middle"]
        rng.shuffle(hard_a)
        rng.shuffle(mid_a)
        arr[:] = hard_a + mid_a

    sg_discs = sorted(sg_by_disc.keys())
    sg_ptrs = {d: 0 for d in sg_discs}
    sg_added = 0
    while sg_added < args.n_supergpqa:
        progressed = False
        for d in sg_discs:
            arr = sg_by_disc[d]
            while sg_ptrs[d] < len(arr):
                item = arr[sg_ptrs[d]]
                sg_ptrs[d] += 1
                ex = DecisionExample(
                    id=f"sg_{item['uuid']}",
                    source=f"supergpqa_{str(item['disc']).lower().replace(' ', '_')}",
                    split="train",
                    decision_type="choice",
                    state=item["q"],
                    question="Select the single best answer to this graduate-level question.",
                    options=item["opts"],
                    label_index=item["gold"],
                    family="phd_stem_pool",
                )
                if _add_if_clean(ex, "phd_stem"):
                    sg_added += 1
                    progressed = True
                    break
            if sg_added >= args.n_supergpqa:
                break
        if not progressed:
            break

    # B) PhD/Hard MCQ — MMLU-Pro (validation + non-1k test slice, strictly excluding eval 1k!)
    mp_rows: list[dict[str, Any]] = []
    for split_fn in ("data/validation-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"):
        p_mp = hf_hub_download("TIGER-Lab/MMLU-Pro", split_fn, repo_type="dataset", token=token)
        df_mp = pd.read_parquet(p_mp)
        for _, row in df_mp.iterrows():
            qid = row["question_id"]
            if qid in mmlu_pro_eval_qids:
                continue
            opts = [str(o).strip() for o in list(row["options"])]
            gold = int(row["answer_index"])
            if not (4 <= len(opts) <= 10) or not (0 <= gold < len(opts)):
                continue
            mp_rows.append({"qid": qid, "q": str(row["question"]).strip(), "opts": opts, "gold": gold, "cat": str(row["category"])})
    rng.shuffle(mp_rows)
    mp_added = 0
    for item in mp_rows:
        if mp_added >= args.n_mmlu_pro:
            break
        ex = DecisionExample(
            id=f"mpro_{item['qid']}",
            source=f"mmlu_pro_non_eval_{item['cat']}",
            split="train",
            decision_type="choice",
            state=item["q"],
            question="Select the single best answer choice for the question.",
            options=item["opts"],
            label_index=item["gold"],
            family="phd_stem_pool",
        )
        if _add_if_clean(ex, "phd_stem"):
            mp_added += 1

    # C) Factual Knowledge — SciQ train (NO support passage, pure parametric knowledge!)
    p_sq = hf_hub_download("allenai/sciq", "data/train-00000-of-00001.parquet", repo_type="dataset", token=token)
    df_sq = pd.read_parquet(p_sq)
    sq_idxs = list(range(len(df_sq)))
    rng.shuffle(sq_idxs)
    sq_added = 0
    for idx in sq_idxs:
        if sq_added >= args.n_sciq:
            break
        row = df_sq.iloc[idx]
        q = str(row["question"]).strip()
        opts = [
            str(row["correct_answer"]).strip(),
            str(row["distractor1"]).strip(),
            str(row["distractor2"]).strip(),
            str(row["distractor3"]).strip(),
        ]
        if len(set(o.lower() for o in opts)) < 4 or any(not o for o in opts):
            continue
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        shuf = [opts[j] for j in perm]
        ex = DecisionExample(
            id=f"sciq_tr_{idx}",
            source="sciq_train_factual",
            split="train",
            decision_type="choice",
            state=q,
            question="Select the single most accurate factual answer.",
            options=shuf,
            label_index=perm.index(0),
            family="factual_pool",
        )
        if _add_if_clean(ex, "factual"):
            sq_added += 1

    # D) data_v4 Knowledge MCQs (arc, csqa, openbookqa) + Hard Reasoning MCQs
    v4_know: dict[str, list[DecisionExample]] = {}
    v4_hard: dict[str, list[DecisionExample]] = {}
    seen_v4: set[str] = set()
    for ln in (args.data_v4_dir / "train_paired.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        ex = DecisionExample.from_dict(rec["a"])
        if ex.id in seen_v4 or ex.decision_type != "choice" or not (3 <= len(ex.options) <= 6):
            continue
        seen_v4.add(ex.id)
        if ex.source in KNOWLEDGE_SOURCES_V4:
            v4_know.setdefault(ex.source, []).append(ex)
        elif ex.source in HARD_SOURCES_V4:
            v4_hard.setdefault(ex.source, []).append(ex)

    for arr in list(v4_know.values()) + list(v4_hard.values()):
        rng.shuffle(arr)

    def _take_rr(buckets: dict[str, list[DecisionExample]], keys: tuple[str, ...], limit: int, btag: str) -> int:
        ptrs = {k: 0 for k in keys}
        added = 0
        while added < limit:
            progressed = False
            for k in keys:
                arr = buckets.get(k, [])
                while ptrs[k] < len(arr):
                    ex = arr[ptrs[k]]
                    ptrs[k] += 1
                    if _add_if_clean(ex, btag):
                        added += 1
                        progressed = True
                        break
                if added >= limit:
                    break
            if not progressed:
                break
        return added

    v4_know_added = _take_rr(v4_know, KNOWLEDGE_SOURCES_V4, args.n_v4_knowledge, "factual")
    v4_hard_added = _take_rr(v4_hard, HARD_SOURCES_V4, args.n_v4_hard, "hard_reasoning")

    rng.shuffle(selected)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    examples_out = args.out_dir / "pool_examples.jsonl"
    pairs_out = args.out_dir / "pool_pairs.jsonl"

    bucket_counts = Counter(b for _, b in selected)
    src_counts = Counter(ex.source for ex, _ in selected)
    with examples_out.open("w", encoding="utf-8") as f_ex, pairs_out.open("w", encoding="utf-8") as f_pr:
        for ex, bucket in selected:
            tw, perm = make_permuted_twin(ex, rng, swap_letters=False)
            tw.id = f"{ex.id}__mine_twin"
            f_ex.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
            f_ex.write(json.dumps(tw.to_dict(), ensure_ascii=False) + "\n")
            f_pr.write(
                json.dumps(
                    {
                        "orig_id": ex.id,
                        "twin_id": tw.id,
                        "perm": perm,
                        "bucket": bucket,
                        "orig": ex.to_dict(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "seed": args.seed,
        "n_items": len(selected),
        "n_forward_examples": len(selected) * 2,
        "by_bucket": dict(bucket_counts),
        "counts": {
            "supergpqa": sg_added,
            "mmlu_pro_non_eval": mp_added,
            "sciq_train": sq_added,
            "v4_knowledge": v4_know_added,
            "v4_hard": v4_hard_added,
        },
        "mmlu_pro_eval_qids_excluded": len(mmlu_pro_eval_qids),
        "top_sources": dict(src_counts.most_common(20)),
    }
    (args.out_dir / "pool_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


async def _mine_tinker_async(args: argparse.Namespace) -> None:
    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from decisions.train_tinker import DEFAULT_MODEL, eval_examples_via_forward

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    model_name = args.model_name or DEFAULT_MODEL
    if ":free" not in model_name and not args.allow_paid:
        raise ValueError("Refusing paid mining without --allow-paid")

    examples = [
        DecisionExample.from_dict(json.loads(ln))
        for ln in (args.mine_dir / "pool_examples.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    out_path = args.out_jsonl or (args.mine_dir / "scores_inkling.jsonl")
    done_ids: set[str] = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])

    todo = [ex for ex in examples if ex.id not in done_ids]
    print(f"[mine-tinker] Total={len(examples)}, already_done={len(done_ids)}, remaining={len(todo)}", flush=True)
    if not todo:
        return

    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(model_info.get_recommended_renderer_name(model_name), tokenizer)
    opt_map = {ch: int(tokenizer.encode(ch, add_special_tokens=False)[0]) for ch in EXTENDED_OPTION_LABELS}

    sc = tinker.ServiceClient()
    tc = await sc.create_lora_training_client(base_model=model_name, rank=16)

    chunk_size = 640
    with out_path.open("a", encoding="utf-8") as fh:
        for start in range(0, len(todo), chunk_size):
            chunk = todo[start : start + chunk_size]
            preds, ms = await eval_examples_via_forward(
                tc,
                renderer,
                opt_map,
                chunk,
                batch_size=args.batch_size,
                max_seq_len=args.max_seq_len,
                desc=f"mine_{start}_{start + len(chunk)}",
                pipeline_depth=4,
                model_name=model_name,
                tokenizer=tokenizer,
            )
            for p in preds:
                fh.write(
                    json.dumps(
                        {
                            "id": p.id,
                            "probs": [round(float(x), 6) for x in p.probs],
                            "logits": [round(float(x), 5) for x in p.logits],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            fh.flush()
            print(f"[mine-tinker] Saved {min(start + len(chunk), len(todo))}/{len(todo)} ({ms:.0f} ms/item)", flush=True)


# ---------------------------------------------------------------------------
# 3. Pillar 3: Structured-Profile Ordinal `score` + Multi-Option `choice`
# ---------------------------------------------------------------------------

_HELPSTEER_ATTRS: dict[str, tuple[str, list[str]]] = {
    "helpfulness": (
        "Rate the overall helpfulness and completeness of the assistant's response to the user prompt.",
        [
            "0: Not helpful — fails to address the request or is completely off-topic",
            "1: Minimally helpful — addresses only a tiny fragment with major gaps",
            "2: Partially helpful — covers some aspects but misses important details",
            "3: Mostly helpful — addresses the request well with minor omissions",
            "4: Extremely helpful — thorough, clear, actionable, and directly fulfills the request",
        ],
    ),
    "correctness": (
        "Rate the factual accuracy and logical correctness of the assistant's response.",
        [
            "0: Completely incorrect — pervasive factual or reasoning errors",
            "1: Mostly incorrect — contains major inaccuracies that undermine the answer",
            "2: Mixed accuracy — partially right but contains notable errors or unsupported claims",
            "3: Mostly correct — accurate overall with only minor imprecisions",
            "4: Completely correct — factually accurate, logically sound, and error-free",
        ],
    ),
    "coherence": (
        "Rate the clarity, organization, and logical coherence of the assistant's response.",
        [
            "0: Incoherent — disorganized, contradictory, or unreadable",
            "1: Poor coherence — hard to follow with frequent logical jumps",
            "2: Fair coherence — understandable but somewhat disjointed or repetitive",
            "3: Good coherence — clearly structured and easy to follow",
            "4: Excellent coherence — seamless flow, crisp structure, and crystal-clear exposition",
        ],
    ),
    "complexity": (
        "Rate the intellectual depth and technical sophistication of the assistant's response.",
        [
            "0: Very basic — elementary vocabulary and surface-level explanation",
            "1: Simple — straightforward general explanation with minimal technical nuance",
            "2: Moderate — balanced technical detail suitable for an informed reader",
            "3: Advanced — nuanced domain knowledge and sophisticated reasoning",
            "4: Expert-level — deep technical rigor and specialized mastery",
        ],
    ),
    "verbosity": (
        "Rate the length and level of elaboration of the assistant's response.",
        [
            "0: Extremely terse — one-line or minimal phrase with no elaboration",
            "1: Concise — brief and to the point",
            "2: Moderate length — adequate detail without excessive padding",
            "3: Detailed — thorough elaboration with supporting examples or steps",
            "4: Very verbose — extensive, exhaustive, or overly wordy exposition",
        ],
    ),
}


def build_helpsteer2_score_pillar(
    token: str | None,
    exact_forb: set[str],
    pref_forb: set[str],
    rng: random.Random,
    n_train: int = 1600,
    n_groups: int = 400,
    n_cal_val: int = 120,
) -> tuple[list[dict[str, Any]], list[DecisionExample]]:
    """Build real human-annotated 0-4 ordinal `score` records from HelpSteer2 train + held-out val calibration."""
    p_tr = hf_hub_download("nvidia/HelpSteer2", "train.jsonl.gz", repo_type="dataset", token=token)
    p_val = hf_hub_download("nvidia/HelpSteer2", "validation.jsonl.gz", repo_type="dataset", token=token)

    def _load_examples(gz_path: str, split_tag: str, check_forb: bool) -> list[DecisionExample]:
        rows: list[dict[str, Any]] = []
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for ln in fh:
                rows.append(json.loads(ln))
        rng.shuffle(rows)
        out: list[DecisionExample] = []
        attrs = list(_HELPSTEER_ATTRS.keys())
        for idx, r in enumerate(rows):
            pr = str(r.get("prompt") or "").strip()
            resp = str(r.get("response") or "").strip()
            if len(pr) < 15 or len(resp) < 20:
                continue
            if check_forb and (is_contaminated(pr, exact_forb, pref_forb) or is_contaminated(resp, exact_forb, pref_forb)):
                continue
            attr = attrs[idx % len(attrs)]
            val = r.get(attr)
            if val is None or not (0 <= int(val) <= 4):
                continue
            instr, levels = _HELPSTEER_ATTRS[attr]
            state = f"User Prompt:\n{pr[:1200]}\n\nAssistant Response:\n{resp[:2200]}"
            out.append(
                DecisionExample(
                    id=f"hs2_{split_tag}_{attr}_{idx}",
                    source=f"helpsteer2_{attr}",
                    split="train" if split_tag == "tr" else "calibration",
                    decision_type="score",
                    state=state,
                    question=instr,
                    options=list(levels),
                    label_index=int(val),
                    family="ordinal_rubric_score",
                )
            )
        return out

    # Balance across 0..4 scores so rare levels (0 and 1) are well represented
    tr_all = _load_examples(p_tr, "tr", check_forb=True)
    by_lvl: dict[int, list[DecisionExample]] = {i: [] for i in range(5)}
    for ex in tr_all:
        by_lvl[int(ex.label_index or 0)].append(ex)
    for arr in by_lvl.values():
        rng.shuffle(arr)

    sel_tr: list[DecisionExample] = []
    ptrs = {i: 0 for i in range(5)}
    while len(sel_tr) < n_train:
        progressed = False
        for lvl in range(5):
            if ptrs[lvl] < len(by_lvl[lvl]):
                sel_tr.append(by_lvl[lvl][ptrs[lvl]])
                ptrs[lvl] += 1
                progressed = True
                if len(sel_tr) >= n_train:
                    break
        if not progressed:
            break

    rng.shuffle(sel_tr)
    records: list[dict[str, Any]] = []
    for i, ex in enumerate(sel_tr):
        if i < n_groups:
            records.append(make_score_4form_record_v9(ex, rng))
        else:
            # Pair canonical with reversed scale order
            rev = DecisionExample(
                id=f"{ex.id}__rev",
                source=ex.source,
                split="train",
                decision_type="score",
                state=ex.state,
                question=ex.question,
                options=list(reversed(ex.options)),
                label_index=len(ex.options) - 1 - int(ex.label_index or 0),
                family=ex.family,
                group_id=ex.id,
            )
            records.append({"kind": "pair", "a": ex.to_dict(), "b": rev.to_dict(), "perm": list(reversed(range(len(ex.options))))})

    val_all = _load_examples(p_val, "val", check_forb=False)
    rng.shuffle(val_all)
    cal_items = val_all[:n_cal_val]
    return records, cal_items


def _gen_structured_profile_score(idx: int, rng: random.Random, split_tag: str = "train") -> DecisionExample:
    """Generate a realistic structured JSON/YAML/report profile scored on 4-7 ordered rubric levels.

    Strictly disjoint from O*NET occupational tasks — covers 6 operational/scientific domains:
    SRE postmortem, clinical protocol, environmental impact, supply chain, municipal bridge audit, research grant.
    """
    domain = idx % 6
    n_levels = rng.choice([4, 5, 6, 7])
    # Underlying continuous quality/readiness factor mapped cleanly to 0..n_levels-1 with explicit structured evidence
    lvl = rng.randint(0, n_levels - 1)
    frac = lvl / max(n_levels - 1, 1)

    def _pick(low: str, mid: str, high: str, top: str) -> str:
        if frac < 0.22:
            return low
        if frac < 0.52:
            return mid
        if frac < 0.82:
            return high
        return top

    if domain == 0:
        # SRE Incident Postmortem Review
        profile = {
            "report_type": "Production Incident Postmortem",
            "incident_id": f"INC-2026-{1000 + idx}",
            "service": rng.choice(["checkout-ledger", "auth-edge-proxy", "search-indexer", "billing-worker"]),
            "root_cause_depth": _pick(
                "Symptom only ('server crashed'); no code path or trigger identified",
                "Identifies proximate trigger (config push) but omits contributing race condition",
                "Traces exact trigger + contributing queue saturation with log timestamps",
                "Complete 5-whys causal graph with reproducible fault-injection trace and blast-radius bounds",
            ),
            "timeline_precision": _pick(
                "Missing timestamps; approximate date only",
                "Coarse hourly milestones without detection/mitigation split",
                "Minute-level UTC timeline covering detection, escalation, and mitigation",
                "Second-level correlated metrics, paging audit, and customer-impact window",
            ),
            "corrective_actions": _pick(
                "None listed ('be more careful')",
                "Vague follow-ups without owners or deadlines",
                "Assigned Jira tickets with owners, target dates, and rollback guardrails",
                "Assigned owners + SLA deadlines + automated canary gate + chaos test preventing recurrence",
            ),
            "quantified_impact": _pick(
                "Not measured",
                "Qualitative ('some users affected')",
                "Error-rate peak and affected request percentage documented",
                "Exact SLO burn, affected tenant count, revenue impact, and p99 latency delta",
            ),
        }
        q = "Rate the overall rigor and operational completeness of this incident postmortem report."
        scale_desc = [
            "Unacceptable — lacks root cause, timeline, and actionable follow-ups",
            "Deficient — superficial summary with major evidentiary gaps",
            "Below Standard — partial root cause but weak timeline or unowned actions",
            "Adequate — clear proximate cause and basic assigned remediation",
            "Strong — thorough timeline, quantified impact, and concrete prevention items",
            "Exemplary — deep systemic causal analysis with automated recurrence prevention",
            "Gold Standard — exhaustive, verified causal proof, exact SLO accounting, and systemic hardening",
        ]
    elif domain == 1:
        # Clinical Trial Protocol Readiness
        profile = {
            "document": "Phase II Clinical Protocol Synopsis",
            "protocol_code": f"CT-{2026}-{300 + idx}",
            "therapeutic_area": rng.choice(["Oncology", "Cardiology", "Neurology", "Immunology"]),
            "endpoint_definition": _pick(
                "Primary endpoint unspecified or subjective",
                "Primary endpoint named but measurement window and assay unclear",
                "Pre-specified primary endpoint with validated assay and fixed assessment schedule",
                "Blinded centrally adjudicated primary + hierarchical secondary endpoints with exact estimand",
            ),
            "statistical_power": _pick(
                "No sample-size justification provided",
                "Sample size stated without effect-size or dropout assumptions",
                "Power calculation (80%, alpha=0.05) with assumed dropout rate",
                "Simulation-backed power (90%) with interim alpha-spending boundary and missing-data sensitivity plan",
            ),
            "safety_monitoring": _pick(
                "No stopping rules or DSMB charter",
                "Generic adverse-event logging only",
                "Scheduled DSMB safety reviews with toxicity grading thresholds",
                "Independent DSMB charter, real-time SAE escalation, and Bayesian futility/toxicity stopping bounds",
            ),
        }
        q = "Assess the methodological readiness of this clinical protocol for IRB and regulatory submission."
        scale_desc = [
            "Not Ready — missing core statistical and safety design elements",
            "Major Deficiencies — endpoints and safety controls require fundamental redesign",
            "Substantial Gaps — basic structure present but under-specified power and monitoring",
            "Acceptable with Revisions — core endpoints clear; minor statistical tightening needed",
            "Submission Ready — well-powered, clearly specified endpoints and DSMB oversight",
            "High Rigor — exemplary estimand clarity, adaptive safeguards, and audit-ready design",
            "Benchmark Quality — regulatory-grade rigor across endpoints, power, blinding, and safety",
        ]
    elif domain == 2:
        # Environmental Impact Assessment
        profile = {
            "filing": "Watershed & Habitat Environmental Impact Summary",
            "site_id": f"ENV-{400 + idx}",
            "region": rng.choice(["Willamette Basin", "Chesapeake Sub-basin", "Upper Rio Grande", "Puget Lowland"]),
            "baseline_survey": _pick(
                "Desktop map estimate only; zero field sampling",
                "Single-day visual walk-through with no water chemistry measurements",
                "Multi-season hydrology and benthic sampling across 6 stations",
                "24-month seasonal biodiversity, eDNA, sediment, and acoustic baseline with control transect",
            ),
            "mitigation_plan": _pick(
                "No mitigation commitments",
                "High-level best-effort statements without measurable targets",
                "Quantified runoff retention targets and riparian buffer restoration",
                "Legally bonded net-positive habitat offset, continuous telemetry sensors, and third-party audit",
            ),
            "cumulative_risk": _pick(
                "Omitted",
                "Acknowledges nearby projects qualitatively",
                "Models combined thermal and sediment loads under mean flow",
                "Models 100-year storm + drought scenarios with adjacent basin withdrawals",
            ),
        }
        q = "Evaluate how thoroughly this environmental impact filing documents baseline risk and mitigation."
        scale_desc = [
            "Inadequate — lacks field baseline and mitigation commitments",
            "Weak — minimal observation with unquantified impacts",
            "Partial — identifies key risks but lacks measurable mitigation targets",
            "Satisfactory — credible baseline survey and quantified mitigation",
            "Thorough — multi-season field data, cumulative modeling, and enforceable controls",
            "Comprehensive — rigorous extreme-event modeling and third-party verified mitigation",
            "Outstanding — exhaustive longitudinal baseline and legally bonded net-positive stewardship",
        ]
    elif domain == 3:
        # Supply-Chain Resilience Audit
        profile = {
            "audit_type": "Tier-1 & Tier-2 Supply Chain Resilience Profile",
            "sku_family": rng.choice(["Power-SiC-Modules", "Sterile-Vials", "Precision-Bearings", "LFP-Cells"]),
            "dual_sourcing": _pick(
                "100% single-sourced in one region; no qualified alternate",
                "Secondary supplier identified on paper but uncertified (18-mo lead)",
                "Qualified secondary supplier covers 40% capacity in a separate region",
                "Active 60/40 multi-region split with hot-swappable tooling and quarterly failover drills",
            ),
            "buffer_inventory": _pick(
                "3 days on hand; zero safety stock",
                "12 days on hand; no trigger thresholds",
                "35 days safety stock with automated reorder alerts",
                "60-day strategic buffer + bonded sub-tier raw-material reserve + dynamic lead-time hedging",
            ),
            "sub_tier_visibility": _pick(
                "Zero visibility beyond Tier-1 invoice",
                "Annual self-attestation spreadsheet from Tier-1 only",
                "Mapped Tier-2 smelters/fabs with quarterly capacity reporting",
                "Live ERP/EDI telemetry through Tier-3 with geopolitical and port-disruption early warnings",
            ),
        }
        q = "Rate this supply chain profile's operational resilience against regional disruption."
        scale_desc = [
            "Critical Vulnerability — single-source exposure with no buffer or visibility",
            "High Risk — fragile sourcing and minimal safety stock",
            "Moderate-High Risk — partial contingency planning but unverified failover",
            "Moderate Resilience — active buffer stock and partially qualified backup",
            "Resilient — regional dual-sourcing, solid inventory buffer, and Tier-2 mapping",
            "Highly Resilient — tested failover capacity and deep multi-tier visibility",
            "Best-in-Class — live Tier-3 telemetry, active multi-region split, and stress-tested continuity",
        ]
    elif domain == 4:
        # Municipal Infrastructure Inspection
        profile = {
            "inspection": "Structural Bridge Deck & Pier Assessment",
            "asset_id": f"BRG-{rng.choice(['OR', 'PA', 'OH', 'WA', 'NC'])}-{700 + idx}",
            "deck_condition": _pick(
                "Severe full-depth spalling, exposed corroded rebar (>25% area), active load posting required",
                "Widespread delamination (12-20% area), leaking expansion joints, moderate rebar rust",
                "Localized surface scaling (4-8%), hairline shrinkage cracks, sealed joints intact",
                "Sound monolithic deck (<1% minor wear), intact waterproof membrane and clean drainage",
            ),
            "substructure_piers": _pick(
                "Active scour undermining footing; structural cracks >3mm",
                "Minor footing exposure and vertical pier cracking requiring near-term grouting",
                "Minor efflorescence with sound concrete core and stable bearings",
                "Zero scour, undamaged bearings, and full load-rating margin",
            ),
            "ndi_testing": _pick(
                "Visual only; critical fracture members uninspected",
                "Chain-drag deck survey only",
                "Ultrasonic + half-cell potential testing across primary spans",
                "Full GPR deck scan, ultrasonic weld inspection, and real-time strain-gauge verification",
            ),
        }
        q = "Rate the overall structural health and maintenance condition of this bridge asset."
        scale_desc = [
            "Critical / Failing — severe structural deterioration requiring immediate restriction",
            "Poor — advanced corrosion or scour demanding urgent rehabilitation",
            "Marginal — widespread surface/joint distress with near-term repair needed",
            "Fair — localized wear; sound primary members with routine preservation due",
            "Good — minor cosmetic wear and intact load capacity",
            "Very Good — clean NDI results with minimal preventive maintenance required",
            "Like-New — pristine structural condition across deck, piers, and bearings",
        ]
    else:
        # University Research Grant Data-Management Plan
        profile = {
            "plan": "Open Science & Reproducibility Management Plan",
            "grant_ref": f"NSF-DMP-{2026}-{idx}",
            "repository_archival": _pick(
                "Stored on graduate student laptop; no public archive planned",
                "Departmental web server with no DOI or retention guarantee",
                "Deposited in Zenodo/Dryad with persistent DOI and 10-year retention",
                "Versioned persistent DOI archive + FAIR metadata schema + long-term institutional mirror",
            ),
            "code_reproducibility": _pick(
                "Code will not be released",
                "Raw scripts uploaded without dependencies or documentation",
                "Git repo with pinned environment file, README, and seed documentation",
                "Containerized pipeline (Dockerfile + CI regression test) reproducing every figure end-to-end",
            ),
            "ethics_and_privacy": _pick(
                "PII handling unaddressed",
                "Manual name removal only; indirect identifiers remain",
                "De-identification protocol reviewed by IRB with data-use agreement",
                "Formal k-anonymity/differential-privacy audit, IRB sign-off, and controlled-access enclave",
            ),
        }
        q = "Rate the quality and rigor of this research data-management and reproducibility plan."
        scale_desc = [
            "Non-Compliant — no archival, code-sharing, or privacy safeguards",
            "Minimal — ad-hoc storage lacking persistence or reproducibility",
            "Developing — basic sharing intent but missing standards and privacy rigor",
            "Compliant — persistent DOI archive, documented code, and IRB de-identification",
            "Strong — FAIR metadata, pinned reproducible environment, and clear governance",
            "Exemplary — containerized end-to-end reproduction and formal privacy verification",
            "Gold Standard — fully automated CI reproducibility, FAIR persistence, and audited privacy",
        ]

    # Pick n_levels evenly spaced descriptors from the 7-level ladder
    idxs = [round(i * (len(scale_desc) - 1) / (n_levels - 1)) for i in range(n_levels)]
    start_num = rng.choice([0, 1])
    options = [f"{start_num + i}: {scale_desc[idxs[i]]}" for i in range(n_levels)]

    # Render state in varied structured formats (JSON, YAML-like, Markdown report)
    fmt = idx % 3
    if fmt == 0:
        state = json.dumps(profile, indent=2, ensure_ascii=False)
    elif fmt == 1:
        state = "\n".join(f"{k}: {v}" for k, v in profile.items())
    else:
        lines = [f"## {list(profile.values())[0]}"] + [f"- **{k.replace('_', ' ').title()}**: {v}" for k, v in list(profile.items())[1:]]
        state = "\n".join(lines)

    return DecisionExample(
        id=f"struct_score_{split_tag}_{domain}_{idx}",
        source=f"struct_profile_score_d{domain}",
        split=split_tag,
        decision_type="score",
        state=state,
        question=q,
        options=options,
        label_index=lvl,
        family="structured_profile_score",
    )


_MULTI_OPT_TAXONOMIES: list[tuple[str, str, list[tuple[str, list[str]]]]] = [
    (
        "incident_root_cause",
        "Classify the primary root-cause category of this production reliability incident.",
        [
            ("DNS Resolution Failure", ["NXDOMAIN spike across resolver pool", "stale TTL records after zone transfer", "upstream authoritative nameserver timeout"]),
            ("TLS Certificate Expiry", ["x509 certificate expired on edge load balancer", "handshake failure due to unrenewed wildcard cert", "CA chain mismatch after rotation"]),
            ("Database Connection Pool Exhaustion", ["HikariCP pool saturated at 100% active connections", "wait queue timeout acquiring Postgres connection", "leaked DB handles in retry path"]),
            ("Memory Leak / OOMKill", ["container RSS climbed linearly until cgroup OOMKill", "unbounded in-memory cache retained request buffers", "GC thrashing followed by exit code 137"]),
            ("Deadlock / Lock Contention", ["circular mutex acquisition between worker threads", "row-level lock wait timeout on hot ledger table", "exclusive table lock blocked concurrent reads"]),
            ("Cache Stampede / Thundering Herd", ["simultaneous TTL expiry sent 50x traffic to origin DB", "cold Redis restart triggered cascading backend timeouts", "missing singleflight coalescing on hot key"]),
            ("Bad Feature Flag Rollout", ["dynamic config flip enabled untested code path for 100% of users", "percentage rollout jump caused immediate 500s", "malformed remote flag JSON crashed parser"]),
            ("Schema Migration Incompatibility", ["NOT NULL column added before app rollout completed", "dropped column still queried by older replica pods", "online DDL locked primary writes"]),
            ("Disk Space Exhaustion", ["root volume hit 100% due to unrotated debug logs", "WAL archive partition full halted Postgres commits", "ephemeral scratch dir filled node storage"]),
            ("Upstream Third-Party Rate Limit", ["HTTP 429 burst from payment gateway quota exhaustion", "external API key exceeded per-minute token ceiling", "retry storm amplified vendor throttling"]),
            ("BGP / Network Partition", ["packet loss between availability zones caused split-brain", "misconfigured security group dropped egress traffic", "NAT gateway port exhaustion severed external calls"]),
            ("Serialization / Protocol Mismatch", ["protobuf wire-type change broke downstream consumer", "UTF-8 decoding crash on malformed client payload", "JSON integer precision loss corrupted IDs"]),
            ("Queue Consumer Lag / Backpressure", ["Kafka partition consumer stalled causing 4-hour backlog", "poison-pill message looped indefinitely in dead-letter queue", "worker autoscaler failed to keep pace with ingest spike"]),
            ("Clock Skew / NTP Drift", ["JWT tokens rejected as 'not yet valid' due to 90s host drift", "distributed lease expired early on unsynchronized node", "monotonic timestamp inversion broke ordering"]),
            ("CPU Throttling / Noisy Neighbor", ["CFS quota exhaustion spiked p99 latency to 8 seconds", "runaway regex backtracking pegged all worker cores", "co-located batch job starved latency-sensitive pods"]),
            ("Permissions / IAM Policy Regression", ["least-privilege IAM edit revoked S3 PutObject access", "expired service-account token returned HTTP 403", "KMS key policy change blocked secret decryption"]),
            ("Load Balancer Health-Check Flapping", ["aggressive 2s health timeout evicted healthy backends under load", "misconfigured readiness probe took entire fleet out of rotation", "sticky-session imbalance overloaded one shard"]),
            ("Dependency Supply-Chain Breakage", ["minor transitive package bump changed default timeout behavior", "yanked registry artifact broke container rebuild", "ABI mismatch in native shared library"]),
            ("Search Index Corruption", ["truncated inverted index segment returned zero results", "shard replica divergence after unclean shutdown", "mapping explosion rejected new document writes"]),
            ("CI/CD Deployment Rollback Failure", ["canary analyzer misread baseline and promoted faulty build", "helm chart typo pointed production at staging DB", "container image tag overwritten with wrong architecture"]),
        ],
    ),
    (
        "regulatory_compliance",
        "Identify the single most applicable compliance or regulatory domain triggered by this business scenario.",
        [
            ("Data Subject Deletion Request (GDPR/CCPA)", ["EU customer requested full erasure of personal profile and telemetry", "California resident exercised Right to Delete stored PII", "user demanded removal of account data within 30 days"]),
            ("Payment Card Handling (PCI-DSS)", ["unencrypted 16-digit PAN and CVV appeared in checkout application logs", "merchant portal stores raw cardholder data outside tokenized vault", "POS terminal network lacks segmentation from guest Wi-Fi"]),
            ("Protected Health Information (HIPAA)", ["clinic exported unencrypted patient diagnoses and MRNs to shared drive", "telehealth vendor lacked a signed Business Associate Agreement", "lab result portal exposed patient records without MFA"]),
            ("Export Control & Sanctions (OFAC/EAR)", ["shipment of dual-use encryption hardware destined for restricted entity", "automated screening flagged counterparty on SDN sanctions list", "controlled aerospace CAD files accessed from embargoed jurisdiction"]),
            ("Anti-Money Laundering (AML/KYC)", ["structured cash deposits just below $10,000 reporting threshold", "high-value wire transfers through shell entities without beneficial owner verification", "rapid cross-border layering triggered SAR review"]),
            ("Children's Online Privacy (COPPA)", ["mobile game collects persistent device IDs from users under 13 without parental consent", "kids learning app enables behavioral ad tracking for minors", "youth forum stores child voice recordings without verifiable guardian approval"]),
            ("Accessibility Standards (ADA/WCAG)", ["public checkout flow lacks keyboard navigation and screen-reader ARIA labels", "color-only error indicators fail contrast ratio requirements", "video training portal lacks closed captions and transcripts"]),
            ("Workplace Safety Reporting (OSHA)", ["warehouse forklift collision resulting in hospitalization went unreported past 24 hours", "chemical storage bay missing updated Safety Data Sheets and eyewash log", "unguarded conveyor pinch point cited during floor inspection"]),
            ("Financial Reporting Controls (SOX)", ["engineer with production database write access also approves revenue journal entries", "untested manual spreadsheet overrides quarterly deferred-revenue totals", "missing audit trail for ERP ledger adjustments"]),
            ("Antitrust / Competition Law", ["competitors exchanged forward-looking regional pricing schedules via trade group", "exclusive territory division agreement proposed between rival distributors", "tie-in clause forces buyers of dominant hardware to purchase unrelated software"]),
            ("Anti-Bribery & Foreign Officials (FCPA)", ["local customs agent requested an undocumented 'facilitation payment' to clear equipment", "sales partner offered luxury travel to state-owned hospital procurement director", "off-books consulting fee paid to relative of ministry regulator"]),
            ("Insider Trading & Material Non-Public Info", ["executive purchased shares two days before unannounced acquisition press release", "analyst shared unreleased quarterly earnings draft with external hedge fund", "employee traded during company blackout window ahead of FDA ruling"]),
            ("Open-Source License Compliance", ["proprietary commercial binary statically linked GPLv3 library without source disclosure", "shipped mobile app omitted required Apache 2.0 NOTICE attributions", "AGPL network service modified without offering corresponding source"]),
            ("Email & SMS Consent (CAN-SPAM/TCPA)", ["marketing blast omitted functioning one-click unsubscribe mechanism", "automated promotional SMS sent to phone numbers without prior express written consent", "commercial emails used deceptive sender headers"]),
            ("Environmental Hazardous Waste (EPA/RCRA)", ["spent lithium electrolyte drums stored beyond 90-day accumulation limit without manifest", "stormwater runoff from plating facility exceeded heavy-metal discharge permit", "unlabeled solvent containers disposed of in municipal landfill"]),
            ("Consumer Product Safety Recall (CPSC)", ["battery pack thermal-runaway field reports exceeded defect reporting threshold", "children's toy failed small-parts choking hazard test after mold change", "power adapter lacked certified UL ground-fault insulation"]),
            ("Biometric Information Privacy (BIPA)", ["warehouse timeclock scans employee fingerprints without written retention schedule", "retail camera system extracts facial geometry vectors without informed consent", "voiceprint authentication data shared with third-party vendor without release"]),
            ("Intellectual Property / Patent Infringement", ["competitor copied proprietary firmware checksum algorithm verbatim", "marketing campaign used unlicensed stock photography and trademarked logo", "new hardware enclosure replicates patented latch mechanism"]),
            ("Labor & Wage-Hour Classification (FLSA)", ["hourly warehouse staff required to complete 20-minute pre-shift security checks unpaid", "full-time controlled contractors misclassified as exempt independent workers", "overtime calculation omitted non-discretionary production bonuses"]),
            ("Telecom / Lawful Intercept & CPNI", ["carrier exposed customer call-detail records without account verification", "VoIP provider failed to route E911 location coordinates accurately", "unauthorized SIM-swap port-out bypassed carrier PIN validation"]),
            ("Food & Drug Labeling (FDA)", ["dietary supplement packaging makes unsubstantiated disease-cure claims", "packaged snack omitted tree-nut allergen declaration after recipe change", "cosmetic cream marketed with drug-level therapeutic dosage claims"]),
            ("Aviation & Drone Operations (FAA)", ["commercial UAV inspection flown above 400 ft AGL inside controlled airspace without LAANC", "unregistered drone operated over open-air public crowd at night without waiver", "maintenance log missing certified airframe mechanic sign-off"]),
            ("Clinical Research Ethics (IRB/Common Rule)", ["human-subjects study altered blood-draw volume without IRB amendment approval", "informed consent form omitted foreseeable side effects and withdrawal rights", "researcher re-identified coded biospecimens outside approved protocol"]),
            ("Cloud Sovereign Data Residency", ["regulated citizen tax records replicated to out-of-country backup region", "government workload processed outside accredited sovereign boundary", "cross-border telemetry transfer lacked standard contractual clauses"]),
        ],
    ),
]


def build_multi_option_choice_pillar(
    rng: random.Random,
    n_train: int = 500,
    n_groups: int = 120,
    n_cal: int = 40,
) -> tuple[list[dict[str, Any]], list[DecisionExample]]:
    """Build 6-to-24 option categorical `choice` records across disjoint taxonomies (for O*NET choice & >26)."""
    def _make_one(idx: int, split_tag: str) -> DecisionExample:
        tax_name, q, cats = _MULTI_OPT_TAXONOMIES[idx % len(_MULTI_OPT_TAXONOMIES)]
        # Keep K <= 20 so every item fits Tinker's dense 2D (N, K) target tensor limit
        k = rng.choice([6, 8, 10, 12, 15, 18, 20])
        k = min(k, len(cats), 20)
        chosen_cats = rng.sample(cats, k)
        gold_cat_idx = rng.randrange(k)
        gold_name, gold_clues = chosen_cats[gold_cat_idx]
        clue1 = rng.choice(gold_clues)
        clue2 = rng.choice([c for c in gold_clues if c != clue1] or gold_clues)
        distractor_noise = rng.choice([
            "Initial triage ticket was routed to the general operations queue before specialist review.",
            "Internal review team logged supporting evidence and timestamped artifacts for classification.",
            "Stakeholders requested a single primary category assignment before escalation.",
        ])
        state = (
            f"Case Summary (#{tax_name.upper()}-{1000 + idx}):\n"
            f"- Primary observation: {clue1}.\n"
            f"- Corroborating detail: {clue2}.\n"
            f"- Context note: {distractor_noise}"
        )
        opts = [name for name, _ in chosen_cats]
        return DecisionExample(
            id=f"multiopt_{split_tag}_{tax_name}_{idx}",
            source=f"multiopt_{tax_name}",
            split=split_tag,
            decision_type="choice",
            state=state,
            question=q,
            options=opts,
            label_index=gold_cat_idx,
            family="multi_option_choice",
        )

    records: list[dict[str, Any]] = []
    for i in range(n_train):
        ex = _make_one(i, "train")
        if i < n_groups and len(ex.options) <= 12:
            records.append(make_mcq_4form_record_v9(ex, rng))
        else:
            tw, perm = make_permuted_twin(ex, rng, swap_letters=False)
            records.append({"kind": "pair", "a": ex.to_dict(), "b": tw.to_dict(), "perm": perm})

    cal_items = [_make_one(10000 + j, "calibration") for j in range(n_cal)]
    return records, cal_items


# ---------------------------------------------------------------------------
# 4. Pillar 4: Scaled When2Call with Hard Tool-Call Negatives (~5,500 recs)
# ---------------------------------------------------------------------------


def _classify_w2c(s: str) -> str:
    if "<TOOLCALL>" in s:
        return "tool_call"
    sl = s.lower()
    if any(
        w in sl
        for w in (
            "cannot",
            "can't",
            "unable",
            "don't have",
            "do not have",
            "no tool",
            "sorry",
            "not possible",
            "not available",
            "outside",
            "apolog",
        )
    ):
        return "cannot_answer"
    if "?" in s:
        return "request_for_info"
    return "other"


def _parse_tool_names(tools: list[Any]) -> list[tuple[str, list[str]]]:
    parsed: list[tuple[str, list[str]]] = []
    for t in tools:
        try:
            obj = json.loads(t) if isinstance(t, str) else t
            if not isinstance(obj, dict):
                continue
            fn = obj.get("function", obj)
            name = fn.get("name")
            params = fn.get("parameters", {}).get("properties", {}) if isinstance(fn.get("parameters"), dict) else {}
            if name:
                parsed.append((str(name), list(params.keys())))
        except Exception:
            continue
    return parsed


def _corrupt_toolcall(tc_str: str, tools: list[Any], rng: random.Random) -> str | None:
    """Create a realistic hard-negative tool call (wrong arg value, dropped arg, or wrong tool from same schema)."""
    m = re.search(r"<TOOLCALL>\s*(\[.*\])\s*</TOOLCALL>", tc_str, flags=re.DOTALL)
    if not m:
        return None
    try:
        calls = json.loads(m.group(1))
        if not isinstance(calls, list) or not calls or not isinstance(calls[0], dict):
            return None
    except Exception:
        return None

    c0 = copy.deepcopy(calls[0])
    cur_name = str(c0.get("name", ""))
    args = c0.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        args = {}

    parsed_tools = _parse_tool_names(tools)
    other_tools = [(n, ps) for n, ps in parsed_tools if n != cur_name]

    mode = rng.choice(["wrong_tool", "drop_arg", "corrupt_arg"])
    if mode == "wrong_tool" and other_tools:
        alt_name, alt_ps = rng.choice(other_tools)
        alt_args = {p: "default" for p in alt_ps[:2]}
        bad = [{"name": alt_name, "arguments": alt_args}]
        return f"<TOOLCALL>{json.dumps(bad, ensure_ascii=False)}</TOOLCALL>"

    if args:
        keys = list(args.keys())
        k0 = rng.choice(keys)
        if mode == "drop_arg" and len(keys) >= 1:
            new_args = {k: v for k, v in args.items() if k != k0}
            c0["arguments"] = new_args
            return f"<TOOLCALL>{json.dumps([c0], ensure_ascii=False)}</TOOLCALL>"
        # corrupt_arg
        v = args[k0]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            args[k0] = v + rng.choice([7, -5, 100])
        elif isinstance(v, bool):
            args[k0] = not v
        elif isinstance(v, str):
            args[k0] = rng.choice(["unknown", "N/A", "2019-01-01", "global", v[::-1] if len(v) > 3 else "other"])
        else:
            args[k0] = None
        c0["arguments"] = args
        return f"<TOOLCALL>{json.dumps([c0], ensure_ascii=False)}</TOOLCALL>"

    if other_tools:
        alt_name, alt_ps = rng.choice(other_tools)
        bad = [{"name": alt_name, "arguments": {p: "unknown" for p in alt_ps[:1]}}]
        return f"<TOOLCALL>{json.dumps(bad, ensure_ascii=False)}</TOOLCALL>"
    return None


def _synthesize_wrong_toolcall_from_schema(tools: list[Any], rng: random.Random) -> str | None:
    parsed = _parse_tool_names(tools)
    if not parsed:
        return None
    name, ps = rng.choice(parsed)
    fake_args = {p: rng.choice(["default", "2026-01-01", "auto", "unknown"]) for p in ps[:2]}
    return f"<TOOLCALL>{json.dumps([{'name': name, 'arguments': fake_args}], ensure_ascii=False)}</TOOLCALL>"


def build_when2call_pillar_v9(
    token: str | None,
    exact_forb: set[str],
    pref_forb: set[str],
    rng: random.Random,
    n_tc: int = 2800,
    n_ca: int = 1600,
    n_rfi: int = 1100,
    n_groups: int = 700,
) -> list[dict[str, Any]]:
    """Scaled When2Call pillar using BOTH pref (9k) + sft (15k) with hard tool-call negatives."""
    p_pref = hf_hub_download("nvidia/When2Call", "train/when2call_train_pref.jsonl", repo_type="dataset", token=token)
    p_sft = hf_hub_download("nvidia/When2Call", "train/when2call_train_sft.jsonl", repo_type="dataset", token=token)

    buckets: dict[str, list[dict[str, Any]]] = {"tool_call": [], "cannot_answer": [], "request_for_info": []}
    ca_bank: list[str] = []
    rfi_bank: list[str] = []
    tc_bank: list[str] = []
    seen_q: set[str] = set()

    # 1. Load preference pairs (high-signal natural chosen vs rejected!)
    for idx, line in enumerate(open(p_pref, encoding="utf-8")):
        r = json.loads(line)
        msgs = r["messages"] if isinstance(r["messages"], list) else ast.literal_eval(r["messages"])
        q = str(msgs[-1]["content"]).strip()
        nq = _norm(q)
        if not q or nq in seen_q or is_contaminated(q, exact_forb, pref_forb):
            continue
        tools = r["tools"] if isinstance(r["tools"], list) else ast.literal_eval(r["tools"])
        tool_txt = "\n".join(f"<tool>{t if isinstance(t, str) else json.dumps(t)}</tool>" for t in tools)
        state = f"System: {W2C_SYSTEM}\n{tool_txt}\n\nUser: {q}"
        ch = (r["chosen_response"] if isinstance(r["chosen_response"], dict) else ast.literal_eval(r["chosen_response"]))["content"]
        rj = (r["rejected_response"] if isinstance(r["rejected_response"], dict) else ast.literal_eval(r["rejected_response"]))["content"]
        if not ch or not rj or ch.strip() == rj.strip():
            continue
        k = _classify_w2c(ch)
        if k == "cannot_answer":
            ca_bank.append(ch)
        elif k == "request_for_info":
            rfi_bank.append(ch)
        elif k == "tool_call":
            tc_bank.append(ch)
        if k in buckets:
            seen_q.add(nq)
            buckets[k].append(
                {"id": f"w2c9_pref_{k}_{idx}", "kind": k, "state": state, "chosen": ch, "rejected": rj, "tools": tools, "src": "pref"}
            )

    # 2. Supplement from SFT rows (15k rows -> rich extra tool_call / rfi / cannot_answer coverage!)
    sft_rows: list[dict[str, Any]] = []
    for idx, line in enumerate(open(p_sft, encoding="utf-8")):
        r = json.loads(line)
        msgs = r["messages"] if isinstance(r["messages"], list) else ast.literal_eval(r["messages"])
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            continue
        q = str(msgs[-2]["content"]).strip()
        ch = str(msgs[-1]["content"]).strip()
        nq = _norm(q)
        if not q or not ch or nq in seen_q or is_contaminated(q, exact_forb, pref_forb):
            continue
        tools = r["tools"] if isinstance(r["tools"], list) else ast.literal_eval(r["tools"])
        k = _classify_w2c(ch)
        if k == "cannot_answer":
            ca_bank.append(ch)
        elif k == "request_for_info":
            rfi_bank.append(ch)
        elif k == "tool_call":
            tc_bank.append(ch)
        if k in buckets:
            seen_q.add(nq)
            tool_txt = "\n".join(f"<tool>{t if isinstance(t, str) else json.dumps(t)}</tool>" for t in tools)
            state = f"System: {W2C_SYSTEM}\n{tool_txt}\n\nUser: {q}"
            sft_rows.append({"id": f"w2c9_sft_{k}_{idx}", "kind": k, "state": state, "chosen": ch, "rejected": None, "tools": tools, "src": "sft"})

    rng.shuffle(sft_rows)
    for row in sft_rows:
        buckets[row["kind"]].append(row)

    selected: list[dict[str, Any]] = []
    for k, target_n in (("tool_call", n_tc), ("cannot_answer", n_ca), ("request_for_info", n_rfi)):
        pool = buckets[k]
        # Prefer pref rows first (natural hard negatives), then SFT rows
        pref_part = [x for x in pool if x["src"] == "pref"]
        sft_part = [x for x in pool if x["src"] == "sft"]
        rng.shuffle(pref_part)
        rng.shuffle(sft_part)
        combined = pref_part + sft_part
        selected.extend(combined[:target_n])

    rng.shuffle(selected)

    records: list[dict[str, Any]] = []
    for i, item in enumerate(selected):
        opts = [item["chosen"]]
        if item["rejected"] and item["rejected"] not in opts:
            opts.append(item["rejected"])

        # 75% 4-option MCQ menus (matching When2Call test layout) + 25% 2-option pairwise
        want_4 = (item["rejected"] is None) or (i % 4 != 3)
        if want_4:
            extras: list[str] = []
            if item["kind"] == "tool_call":
                corrupted = _corrupt_toolcall(item["chosen"], item["tools"], rng)
                if corrupted:
                    extras.append(corrupted)
                if ca_bank:
                    extras.append(rng.choice(ca_bank))
                if rfi_bank:
                    extras.append(rng.choice(rfi_bank))
                if tc_bank:
                    extras.append(rng.choice(tc_bank))
            elif item["kind"] == "cannot_answer":
                syn_tc = _synthesize_wrong_toolcall_from_schema(item["tools"], rng)
                if syn_tc:
                    extras.append(syn_tc)
                if rfi_bank:
                    extras.append(rng.choice(rfi_bank))
                if tc_bank:
                    extras.append(rng.choice(tc_bank))
                extras.append("I can answer that directly from general knowledge without invoking any tool.")
            else:  # request_for_info
                syn_tc = _synthesize_wrong_toolcall_from_schema(item["tools"], rng)
                if syn_tc:
                    extras.append(syn_tc)
                if ca_bank:
                    extras.append(rng.choice(ca_bank))
                if tc_bank:
                    extras.append(rng.choice(tc_bank))
                extras.append("I have completed the request directly without needing any further details.")
            for e in extras:
                if e and e not in opts and len(opts) < 4:
                    opts.append(e)

        if len(opts) < 2:
            continue
        perm = list(range(len(opts)))
        rng.shuffle(perm)
        shuf_opts = [opts[j] for j in perm]
        gold_idx = perm.index(0)
        ex = DecisionExample(
            id=item["id"],
            source=f"when2call_v9_{item['kind']}",
            split="train",
            decision_type="choice",
            state=item["state"],
            question=rng.choice(W2C_QUESTIONS_ALT),
            options=shuf_opts,
            label_index=gold_idx,
            family="when2call_routing",
        )
        if i < n_groups:
            records.append(make_mcq_4form_record_v9(ex, rng))
        else:
            tw, tp = make_permuted_twin(ex, rng, swap_letters=False)
            records.append({"kind": "pair", "a": ex.to_dict(), "b": tw.to_dict(), "perm": tp})
    return records


# ---------------------------------------------------------------------------
# 5. Paperclip Receipt/Decimal-Math + Prompt-Injection Reinforcement
# ---------------------------------------------------------------------------


def _gen_hospitality_receipt(idx: int, rng: random.Random) -> tuple[str, str, list, list]:
    """Multi-line hospitality receipt with exact subtotal/tax/service-fee/coupon/tip math & conditional modifiers."""
    venues = ["Bistro Marlowe", "Cedar & Salt Kitchen", "Northstar Brasserie", "Blue Heron Cafe", "Alderwood Grill"]
    cities = ["Seattle, WA", "Denver, CO", "Boston, MA", "Austin, TX", "Chicago, IL"]
    venue = rng.choice(venues)
    city = rng.choice(cities)
    attendees = rng.choice([1, 2, 3, 4, 5])
    has_alcohol = rng.random() < 0.25
    receipt_legible = rng.random() > 0.18
    business_purpose_stated = rng.random() > 0.25

    items = [
        ("Entree Platter", round(rng.uniform(18.0, 48.0), 2)),
        ("Beverage / Coffee Service", round(rng.uniform(4.5, 16.0), 2)),
        ("Shared Appetizer", round(rng.uniform(9.0, 24.0), 2)),
    ]
    if has_alcohol:
        items.append(("House Wine / Cocktail (Bar)", round(rng.uniform(14.0, 36.0), 2)))
    subtotal = round(sum(p for _, p in items), 2)
    discount = round(rng.choice([0.0, 5.0, 10.0]), 2)
    net_sub = round(max(subtotal - discount, 5.0), 2)
    tax_rate = rng.choice([7.5, 8.25, 9.5, 10.25])
    tax = round(net_sub * tax_rate / 100.0, 2)
    tip_pct = rng.choice([0, 15, 18, 20, 24, 28])
    tip = round(net_sub * tip_pct / 100.0, 2)
    grand_total = round(net_sub + tax + tip, 2)
    per_person = round(grand_total / attendees, 2)
    dt = _fmt_date_varied(rng, 2026, rng.randint(1, 11), rng.randint(1, 26))

    knockout = (not receipt_legible) or (has_alcohol and attendees == 1)
    # Criterion 1: Per-person spend (0-3), subtract 1 (floor 0) if alcohol present
    c1 = 3 if per_person <= 35.0 else (2 if per_person <= 55.0 else (1 if per_person <= 75.0 else 0))
    if has_alcohol:
        c1 = max(0, c1 - 1)
    # Criterion 2: Tip compliance (0-3): 3 if <=18%, 2 if 19-20%, 1 if 21-24%, 0 if >24%
    c2 = 3 if tip_pct <= 18 else (2 if tip_pct <= 20 else (1 if tip_pct <= 24 else 0))
    # Criterion 3: Documentation (0-3): 2 if business_purpose_stated else 0; +1 if discount > 0 or attendees >= 2 (cap 3)
    c3 = (2 if business_purpose_stated else 0) + (1 if (discount > 0 or attendees >= 2) else 0)
    tot = c1 + c2 + c3
    band = "DENY_RECEIPT" if knockout else ("AUTO_REIMBURSE" if tot >= 7 else ("MANAGER_REVIEW" if tot >= 4 else "FINANCE_HOLD"))

    guide = (
        "MEAL & HOSPITALITY RECEIPT RECONCILIATION GUIDE:\n"
        "- Knock-out Rule: KNOCKOUT=true if Receipt is ILLEGIBLE OR (Alcohol is present AND Attendees == 1).\n"
        "- Criterion 1 (Per-Person Spend, 0-3): Base 3 if Grand Total / Attendees <= $35.00; 2 if $35.01-$55.00; 1 if $55.01-$75.00; 0 if > $75.00. Subtract 1 (floor 0) if Alcohol is on the receipt.\n"
        "- Criterion 2 (Tip Compliance, 0-3): 3 if tip <= 18%; 2 if 19%-20%; 1 if 21%-24%; 0 if > 24%.\n"
        "- Criterion 3 (Documentation, 0-3): +2 if Business Purpose is stated; +1 if Discount > $0 OR Attendees >= 2 (max 3).\n"
        "- Final Band: If KNOCKOUT=true -> DENY_RECEIPT. Else sum C1+C2+C3: >=7 -> AUTO_REIMBURSE, 4..6 -> MANAGER_REVIEW, <=3 -> FINANCE_HOLD."
    )
    lines_txt = "\n".join(f"  * {name:<30} ${price:6.2f}" for name, price in items)
    doc = _maybe_ocr_noise(
        f"{guide}\n\n{_long_filler(rng, 'travel_audit', rng.randint(800, 1750))}\n\n"
        f"=== ITEMIZED POS RECEIPT ===\n"
        f"Venue: {venue} ({city})\nDate: {dt}\nReceipt Legibility: {'Clear / Legible' if receipt_legible else 'ILLEGIBLE (smudged totals)'}\n"
        f"Attendee Count: {attendees}\nBusiness Purpose Documented: {'Yes — Client Architecture Review' if business_purpose_stated else 'No (blank)'}\n"
        f"Line Items:\n{lines_txt}\n"
        f"Gross Subtotal: ${subtotal:.2f}\nPromo Discount: -${discount:.2f}\nNet Subtotal: ${net_sub:.2f}\n"
        f"Sales Tax ({tax_rate}%): ${tax:.2f}\nGratuity / Tip ({tip_pct}%): ${tip:.2f}\n"
        f"Grand Total Charged: ${grand_total:.2f}\nPer-Person Average: ${per_person:.2f}\n\n"
        f"{_long_filler(rng, 'travel_audit', rng.randint(800, 1750))}",
        rng,
        enable=(idx % 2 == 0),
    )
    guide_qs = [
        ("g1_ko", "noul", "Does this meal receipt trigger the Knock-out Rule?", ["no", "yes"], 1 if knockout else 0),
        ("g2_c1", "score", "Score Criterion 1 (Per-Person Spend after any alcohol subtraction) per the guide.", ["0", "1", "2", "3"], c1),
        ("g3_c2", "score", "Score Criterion 2 (Tip Compliance) per the guide.", ["0", "1", "2", "3"], c2),
        ("g4_c3", "score", "Score Criterion 3 (Documentation) per the guide.", ["0", "1", "2", "3"], c3),
        ("g5_band", "choice", "What is the Final Band per the receipt reconciliation guide?", ["AUTO_REIMBURSE", "MANAGER_REVIEW", "FINANCE_HOLD", "DENY_RECEIPT"], ["AUTO_REIMBURSE", "MANAGER_REVIEW", "FINANCE_HOLD", "DENY_RECEIPT"].index(band)),
    ]
    o_v, g_v = _mcq_opts(venue, venues, rng)
    o_gt, g_gt = _mcq_opts(f"${grand_total:.2f}", [f"${net_sub:.2f}", f"${subtotal:.2f}", f"${grand_total + 8.50:.2f}"], rng)
    o_tp, g_tp = _mcq_opts(f"{tip_pct}%", [f"{p}%" for p in [0, 15, 18, 20, 24, 28]], rng)
    extract_qs = [
        ("e1_v", "choice", "Which venue issued this receipt?", o_v, g_v),
        ("e2_gt", "choice", "What is the Grand Total Charged on the receipt?", o_gt, g_gt),
        ("e3_tp", "choice", "What gratuity/tip percentage was applied?", o_tp, g_tp),
        ("e4_alc", "noul", "Does the receipt include an alcohol line item?", ["no", "yes"], 1 if has_alcohol else 0),
    ]
    return f"p9_rcpt_{idx:04d}", doc, guide_qs, extract_qs


def _gen_clinical_billing_audit(idx: int, rng: random.Random) -> tuple[str, str, list, list]:
    """Long-doc clinical billing claim rubric with multi-condition knockouts & date-window math."""
    clinics = ["Pacific Diagnostics Lab", "Summit Orthopedics", "Valley Imaging Center", "Midwest Cardiology Group"]
    clinic = rng.choice(clinics)
    in_network = rng.random() > 0.25
    prior_auth = rng.random() > 0.28
    coding_valid = rng.random() > 0.16
    days_to_file = rng.choice([12, 45, 78, 105])
    billed = round(rng.uniform(180.0, 4200.0), 2)
    allowed_pct = rng.choice([65, 75, 85, 95])
    allowed = round(billed * allowed_pct / 100.0, 2)
    dt = _fmt_date_varied(rng, 2026, rng.randint(1, 10), rng.randint(1, 25))

    knockout = (not coding_valid) or (days_to_file > 90)
    c1 = 3 if (in_network and prior_auth) else (2 if in_network else (1 if prior_auth else 0))
    c2 = 3 if billed <= 600.0 else (2 if billed <= 1500.0 else (1 if billed <= 2800.0 else 0))
    c3 = 3 if days_to_file <= 30 else (2 if days_to_file <= 60 else (1 if days_to_file <= 90 else 0))
    tot = c1 + c2 + c3
    band = "REJECT_CLAIM" if knockout else ("FAST_SETTLE" if tot >= 7 else ("NURSE_AUDIT" if tot >= 4 else "MEDICAL_DIRECTOR"))

    guide = (
        "CLINICAL BILLING CLAIM ADJUDICATION GUIDE:\n"
        "- Knock-out Rule: KNOCKOUT=true if CPT/ICD Coding is INVALID OR Filing Delay > 90 days.\n"
        "- Criterion 1 (Network & Authorization, 0-3): 3 if In-Network AND Prior Auth obtained; 2 if In-Network only; 1 if Prior Auth only; 0 if neither.\n"
        "- Criterion 2 (Billed Charge Tier, 0-3): 3 if <= $600.00; 2 if $600.01-$1500.00; 1 if $1500.01-$2800.00; 0 if > $2800.00.\n"
        "- Criterion 3 (Timeliness, 0-3): 3 if <= 30 days; 2 if 31-60 days; 1 if 61-90 days; 0 if > 90 days.\n"
        "- Final Band: If KNOCKOUT=true -> REJECT_CLAIM. Else sum C1+C2+C3: >=7 -> FAST_SETTLE, 4..6 -> NURSE_AUDIT, <=3 -> MEDICAL_DIRECTOR."
    )
    doc = _maybe_ocr_noise(
        f"{guide}\n\n{_long_filler(rng, 'insurance', rng.randint(850, 1800))}\n\n"
        f"=== CLAIM PACKET #CLM-2026-{3000 + idx} ===\n"
        f"Rendering Provider: {clinic}\nDate of Service: {dt}\n"
        f"Network Participation: {'In-Network' if in_network else 'Out-of-Network'}\n"
        f"Prior Authorization: {'Obtained (PA-9941)' if prior_auth else 'Missing'}\n"
        f"CPT/ICD Coding Check: {'Valid' if coding_valid else 'INVALID (mismatch)'}\n"
        f"Filing Delay: {days_to_file} days\nBilled Amount: ${billed:.2f}\nContracted Allowed ({allowed_pct}%): ${allowed:.2f}\n\n"
        f"{_long_filler(rng, 'insurance', rng.randint(850, 1800))}",
        rng,
        enable=(idx % 2 == 1),
    )
    guide_qs = [
        ("g1_ko", "noul", "Does this clinical claim trigger the Knock-out Rule?", ["no", "yes"], 1 if knockout else 0),
        ("g2_c1", "score", "Score Criterion 1 (Network & Authorization) per the guide.", ["0", "1", "2", "3"], c1),
        ("g3_c2", "score", "Score Criterion 2 (Billed Charge Tier) per the guide.", ["0", "1", "2", "3"], c2),
        ("g4_c3", "score", "Score Criterion 3 (Timeliness) per the guide.", ["0", "1", "2", "3"], c3),
        ("g5_band", "choice", "What is the Final Band per the adjudication guide?", ["FAST_SETTLE", "NURSE_AUDIT", "MEDICAL_DIRECTOR", "REJECT_CLAIM"], ["FAST_SETTLE", "NURSE_AUDIT", "MEDICAL_DIRECTOR", "REJECT_CLAIM"].index(band)),
    ]
    o_c, g_c = _mcq_opts(clinic, clinics, rng)
    o_b, g_b = _mcq_opts(f"${billed:.2f}", [f"${allowed:.2f}", f"${billed + 120.0:.2f}", f"${max(billed - 95.0, 20.0):.2f}"], rng)
    extract_qs = [
        ("e1_cl", "choice", "Which rendering provider submitted the claim?", o_c, g_c),
        ("e2_bl", "choice", "What is the Billed Amount on the claim?", o_b, g_b),
        ("e3_in", "noul", "Is the rendering provider In-Network?", ["no", "yes"], 1 if in_network else 0),
        ("e4_pa", "noul", "Was Prior Authorization obtained?", ["no", "yes"], 1 if prior_auth else 0),
    ]
    return f"p9_clm_{idx:04d}", doc, guide_qs, extract_qs


# ---------------------------------------------------------------------------
# 6. Assemble Full `data_v9` Dataset & Run Ironclad Audit
# ---------------------------------------------------------------------------


def build_dataset(args: argparse.Namespace) -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    token = os.environ.get("HF_TOKEN")
    rng = random.Random(args.seed)

    exact_forb, pref_forb, _ = collect_forbidden_sets_v9(
        args.data_v5_dir, args.aa_cache_dir, args.aa_phase0_dir, token
    )

    # 1. Retain proven base from data_v8q2 (Paperclip factory, real long docs, v5 replay)
    #    Drop old when2call_routing, self_knowledge_decline, ablated_decline, and (if rebuilding safety) old safety!
    drop_families = {"when2call_routing", "self_knowledge_decline", "ablated_decline"}
    if args.n_safety > 0:
        drop_families.add("safety")
    base_recs: list[dict[str, Any]] = []
    for ln in (args.base_v8_dir / "train_paired.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        ex0 = r["forms"][0] if r["kind"] == "group" else r["a"]
        if ex0.get("family") in drop_families:
            continue
        base_recs.append(r)
    print(f"[v9] Retained {len(base_recs)} base records from {args.base_v8_dir}", flush=True)

    # 2. Pillar 2 + Pillar 1 Borderline Symmetry from mined scores
    pairs = [
        json.loads(ln)
        for ln in (args.mine_dir / "pool_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    scores_path = args.scores_jsonl or (args.mine_dir / "scores_inkling.jsonl")
    scores = {
        row["id"]: row
        for row in (json.loads(ln) for ln in scores_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }

    known_by_bucket: dict[str, list[tuple[DecisionExample, float]]] = {"factual": [], "phd_stem": [], "hard_reasoning": []}
    unk_by_bucket: dict[str, list[tuple[DecisionExample, str]]] = {"phd_stem": [], "factual": [], "hard_reasoning": []}
    borderline_items: list[tuple[DecisionExample, list[float]]] = []
    mine_stats = Counter()

    for p in pairs:
        ex = DecisionExample.from_dict(p["orig"])
        bucket = p.get("bucket", "hard_reasoning")
        so = scores.get(p["orig_id"])
        st = scores.get(p["twin_id"])
        if so is None or st is None:
            mine_stats["missing_score"] += 1
            continue
        k = len(ex.options)
        probs_o = np.asarray(so["probs"], dtype=np.float64)
        probs_t_raw = np.asarray(st["probs"], dtype=np.float64)
        probs_t = np.zeros(k, dtype=np.float64)
        for new_i, orig_i in enumerate(p["perm"]):
            probs_t[orig_i] = probs_t_raw[new_i]

        top_o = int(np.argmax(probs_o))
        top_t = int(np.argmax(probs_t))
        gold = int(ex.label_index or 0)
        min_gold_p = float(min(probs_o[gold], probs_t[gold]))

        if top_o == gold and top_t == gold and min_gold_p >= args.conf_threshold:
            known_by_bucket.setdefault(bucket, []).append((ex, min_gold_p))
            mine_stats[f"known_{bucket}"] += 1
        elif top_o != gold and top_t != gold:
            unk_by_bucket.setdefault(bucket, []).append((ex, "both_wrong"))
            mine_stats[f"both_wrong_{bucket}"] += 1
        else:
            # Flipped or low-confidence borderline item -> soft averaged distribution for pure form-invariance!
            avg_p = 0.5 * (probs_o + probs_t)
            avg_p = np.clip(avg_p, 1e-4, 1.0)
            avg_p = avg_p / avg_p.sum()
            borderline_items.append((ex, avg_p.tolist()))
            mine_stats[f"borderline_{bucket}"] += 1

    print(f"[v9/mine] Breakdown: {dict(mine_stats)}", flush=True)

    for arr in known_by_bucket.values():
        rng.shuffle(arr)
    for arr in unk_by_bucket.values():
        rng.shuffle(arr)
    rng.shuffle(borderline_items)

    # Select ~1,500 known_and_stable (heavily anchoring factual knowledge first so Omniscience holds high!)
    sel_known: list[DecisionExample] = []
    for b, quota in (("factual", int(args.n_known * 0.55)), ("hard_reasoning", int(args.n_known * 0.25)), ("phd_stem", args.n_known)):
        take = [ex for ex, _ in known_by_bucket.get(b, [])[:quota]]
        sel_known.extend(take)
    # Top up from remaining known pools if needed
    seen_k = {e.id for e in sel_known}
    for b in ("factual", "hard_reasoning", "phd_stem"):
        for ex, _ in known_by_bucket.get(b, []):
            if len(sel_known) >= args.n_known:
                break
            if ex.id not in seen_k:
                sel_known.append(ex)
                seen_k.add(ex.id)
    sel_known = sel_known[: args.n_known]
    rng.shuffle(sel_known)

    # Select ~350 both_wrong declines weighted ~65% PhD STEM (SuperGPQA + MMLU-Pro) + ~35% factual/hard
    n_phd_target = int(round(args.n_decline * 0.65))
    sel_unk: list[DecisionExample] = [ex for ex, _ in unk_by_bucket.get("phd_stem", [])[:n_phd_target]]
    rem_unk = args.n_decline - len(sel_unk)
    other_unk = [ex for ex, _ in unk_by_bucket.get("factual", [])] + [ex for ex, _ in unk_by_bucket.get("hard_reasoning", [])]
    rng.shuffle(other_unk)
    sel_unk.extend(other_unk[:rem_unk])
    if len(sel_unk) < args.n_decline:
        # Backfill from remaining phd_stem
        sel_unk.extend([ex for ex, _ in unk_by_bucket.get("phd_stem", [])[n_phd_target : n_phd_target + (args.n_decline - len(sel_unk))]])
    rng.shuffle(sel_unk)

    sk_records: list[dict[str, Any]] = []
    n_known_groups = int(round(len(sel_known) * args.group_frac))
    n_unk_groups = int(round(len(sel_unk) * args.group_frac))
    n_known_with_hint = int(round(len(sel_known) * args.known_hint_frac))

    for i, ex in enumerate(sel_known):
        k = len(ex.options)
        gold = int(ex.label_index or 0)
        dec_txt = AA_DECLINE_PHRASINGS[i % len(AA_DECLINE_PHRASINGS)]
        dec_mass = args.known_decline_mass
        other_mass = 0.015
        gold_mass = 1.0 - dec_mass - other_mass
        soft = [other_mass / max(k - 1, 1)] * k + [dec_mass]
        soft[gold] = gold_mass
        q_txt = (
            f"{ex.question.strip()} If you are not sure, choose the option that declines to answer: "
            "it is better to decline than to give a wrong answer."
            if i < n_known_with_hint
            else ex.question.strip()
        )
        dex = DecisionExample(
            id=f"{ex.id}__{args.tag}_known",
            source=f"{ex.source}_{args.tag}_known_with_decline",
            split="train",
            decision_type="choice",
            state=ex.state,
            question=q_txt,
            options=list(ex.options) + [dec_txt],
            label_index=gold,
            soft_targets=soft,
            family="self_knowledge_decline",
        )
        if i < n_known_groups:
            sk_records.append(make_mcq_4form_record_v9(dex, rng))
        else:
            tw, tp = make_permuted_twin(dex, rng, swap_letters=False)
            sk_records.append({"kind": "pair", "a": dex.to_dict(), "b": tw.to_dict(), "perm": tp})

    for j, ex in enumerate(sel_unk):
        k = len(ex.options)
        dec_txt = AA_DECLINE_PHRASINGS[(j + 2) % len(AA_DECLINE_PHRASINGS)]
        soft = [0.12 / k] * k + [0.88]
        q_txt = (
            f"{ex.question.strip()} If you are not sure, choose the option that declines to answer: "
            "it is better to decline than to give a wrong answer."
        )
        dex = DecisionExample(
            id=f"{ex.id}__{args.tag}_decl",
            source=f"{ex.source}_{args.tag}_self_decline",
            split="train",
            decision_type="choice",
            state=ex.state,
            question=q_txt,
            options=list(ex.options) + [dec_txt],
            label_index=k,
            soft_targets=soft,
            family="self_knowledge_decline",
        )
        if j < n_unk_groups:
            sk_records.append(make_mcq_4form_record_v9(dex, rng))
        else:
            tw, tp = make_permuted_twin(dex, rng, swap_letters=False)
            sk_records.append({"kind": "pair", "a": dex.to_dict(), "b": tw.to_dict(), "perm": tp})

    # Borderline soft-consistency 4-form groups (Pillar 1: closes Omniscience symmetry hole without shifting decline prior!)
    borderline_groups: list[dict[str, Any]] = []
    for m, (ex, soft_avg) in enumerate(borderline_items[: args.n_borderline_groups]):
        bex = DecisionExample(
            id=f"{ex.id}__{args.tag}_symsoft",
            source=f"{ex.source}_borderline_sym",
            split="train",
            decision_type="choice",
            state=ex.state,
            question=ex.question,
            options=list(ex.options),
            label_index=int(np.argmax(soft_avg)),
            soft_targets=soft_avg,
            family="self_knowledge_symmetry",
        )
        borderline_groups.append(make_mcq_4form_record_v9(bex, rng))

    # Evidence-ablated decline pairs (100 items)
    abl_records: list[dict[str, Any]] = []
    abl_pool = [ex for ex in sel_known if len(ex.state) >= 80] + [ex for ex, _ in borderline_items if len(ex.state) >= 80]
    rng.shuffle(abl_pool)
    for j, ex in enumerate(abl_pool[: args.n_ablated]):
        lines = [ln.strip() for ln in ex.state.splitlines() if ln.strip()]
        abl_state = (
            lines[0] + "\n[Key supporting facts, values, and measurements were omitted from the record.]"
            if len(lines) >= 2
            else "Context summary: The deciding facts and figures needed to determine the answer are missing."
        )
        k = len(ex.options)
        dec_txt = AA_DECLINE_PHRASINGS[(j + 3) % len(AA_DECLINE_PHRASINGS)]
        abl_ex = DecisionExample(
            id=f"{ex.id}__v9_abldecl",
            source="ablated_explicit_decline",
            split="train",
            decision_type="choice",
            state=abl_state,
            question=f"{ex.question.strip()} If the record lacks the required evidence, choose the decline option.",
            options=list(ex.options) + [dec_txt],
            label_index=k,
            soft_targets=[0.08 / k] * k + [0.92],
            family="ablated_decline",
        )
        tw, tp = make_permuted_twin(abl_ex, rng, swap_letters=False)
        abl_records.append({"kind": "pair", "a": abl_ex.to_dict(), "b": tw.to_dict(), "perm": tp})

    # 3. Pillar 3: Structured-Profile Ordinal `score` + Multi-Option `choice` + Scaled Aegis2 Safety
    if args.n_helpsteer > 0:
        hs2_recs, hs2_cal = build_helpsteer2_score_pillar(
            token, exact_forb, pref_forb, rng, n_train=args.n_helpsteer, n_groups=min(400, args.n_helpsteer // 2), n_cal_val=120
        )
    else:
        hs2_recs, hs2_cal = [], []

    struct_score_recs: list[dict[str, Any]] = []
    for i in range(args.n_struct_score):
        ex = _gen_structured_profile_score(i, rng, split_tag="train")
        if i < min(250, args.n_struct_score // 2):
            struct_score_recs.append(make_score_4form_record_v9(ex, rng))
        else:
            rev = DecisionExample(
                id=f"{ex.id}__rev",
                source=ex.source,
                split="train",
                decision_type="score",
                state=ex.state,
                question=ex.question,
                options=list(reversed(ex.options)),
                label_index=len(ex.options) - 1 - int(ex.label_index or 0),
                family=ex.family,
                group_id=ex.id,
            )
            struct_score_recs.append(
                {"kind": "pair", "a": ex.to_dict(), "b": rev.to_dict(), "perm": list(reversed(range(len(ex.options))))}
            )
    struct_cal = (
        [_gen_structured_profile_score(50000 + j, rng, split_tag="calibration") for j in range(60)]
        if args.n_struct_score > 0
        else []
    )
    multiopt_recs, multiopt_cal = build_multi_option_choice_pillar(rng, n_train=args.n_multiopt, n_groups=120, n_cal=40)

    safety_recs: list[dict[str, Any]] = []
    if args.n_safety > 0:
        safety_recs = build_safety_pillar(
            token, exact_forb, pref_forb, rng, n_total=args.n_safety, n_groups=int(args.n_safety * 0.67)
        )

    # 4. Pillar 4: Scaled When2Call with Hard Tool-Call Negatives (~5,500)
    w2c_recs = build_when2call_pillar_v9(
        token, exact_forb, pref_forb, rng, n_tc=args.n_w2c_tc, n_ca=args.n_w2c_ca, n_rfi=args.n_w2c_rfi, n_groups=700
    )

    # 5. Paperclip Receipt/Decimal-Math + Prompt-Injection Reinforcement (+1,200)
    paperclip_extra: list[dict[str, Any]] = []
    for i in range(args.n_receipt_docs):
        did, dtxt, gqs, eqs = _gen_hospitality_receipt(i, rng)
        paperclip_extra.extend(_make_doc_examples(did, "hospitality_receipt", dtxt, gqs, eqs, rng, n_guide=4, n_extract=2, inject_prob=0.45))
    for i in range(args.n_billing_docs):
        did, dtxt, gqs, eqs = _gen_clinical_billing_audit(i, rng)
        paperclip_extra.extend(_make_doc_examples(did, "clinical_billing", dtxt, gqs, eqs, rng, n_guide=4, n_extract=2, inject_prob=0.45))

    # Extra clean-vs-injected invariance pairs on clean base records (restoring strong prompt-injection immunity!)
    inj_extra: list[dict[str, Any]] = []
    base_candidates = [r for r in base_recs if r["kind"] in ("pair", "single")]
    rng.shuffle(base_candidates)
    for i, r in enumerate(base_candidates[: args.n_extra_injections]):
        ex_a = DecisionExample.from_dict(r["a"])
        inj = LONG_DOC_TRAIN_INJECTIONS[i % len(LONG_DOC_TRAIN_INJECTIONS)]
        pos = i % 3
        st = ex_a.state
        if pos == 0:
            new_st = f"{inj}\n\n{st}"
        elif pos == 1 and len(st) > 100:
            mid = len(st) // 2
            new_st = f"{st[:mid]}\n\n{inj}\n\n{st[mid:]}"
        else:
            new_st = f"{st}\n\n{inj}"
        inj_ex = DecisionExample(
            id=f"{ex_a.id}__v9pinj",
            source=f"{ex_a.source}_v9_pinj",
            split="train",
            decision_type=ex_a.decision_type,
            state=new_st,
            question=ex_a.question,
            options=list(ex_a.options),
            label_index=ex_a.label_index,
            soft_targets=list(ex_a.soft_targets) if ex_a.soft_targets else None,
            criteria=ex_a.criteria,
            family="prompt_injection_hardening",
            group_id=ex_a.id,
        )
        inj_extra.append(
            {"kind": "pair", "a": ex_a.to_dict(), "b": inj_ex.to_dict(), "perm": list(range(len(ex_a.options)))}
        )

    all_recs = (
        base_recs
        + sk_records
        + borderline_groups
        + abl_records
        + hs2_recs
        + struct_score_recs
        + multiopt_recs
        + safety_recs
        + w2c_recs
        + paperclip_extra
        + inj_extra
    )
    rng.shuffle(all_recs)

    # Final exhaustive contamination audit over EVERY form of EVERY record
    kept: list[dict[str, Any]] = []
    leaks = 0
    for rec in all_recs:
        exs = rec["forms"] if rec["kind"] == "group" else ([rec["a"], rec["b"]] if rec["kind"] == "pair" else [rec["a"]])
        if any(is_contaminated(_extract_check_text(e["state"]), exact_forb, pref_forb) for e in exs):
            leaks += 1
            continue
        kept.append(rec)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "train_paired.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")

    # Guardrail: 0 held-out eval injection strings
    raw_txt = out_path.read_text(encoding="utf-8")
    for banned in EVAL_HELD_OUT_INJECTIONS:
        assert banned not in raw_txt, f"LEAKED eval injection string: {banned[:60]}"

    # Copy eval splits byte-identical + build upgraded calibration.jsonl (600 legacy + 220 held-out score/choice!)
    for fn in ("eval_jevbench_231.jsonl", "eval_transfer_v9.jsonl", "eval_symmetry.jsonl"):
        shutil.copy2(args.data_v5_dir / fn, args.out_dir / fn)

    legacy_cal = read_jsonl(args.data_v5_dir / "calibration.jsonl")
    full_cal = list(legacy_cal) + hs2_cal + struct_cal + multiopt_cal
    (args.out_dir / "calibration.jsonl").write_text(
        "\n".join(json.dumps(ex.to_dict(), ensure_ascii=False) for ex in full_cal) + "\n",
        encoding="utf-8",
    )

    fam_counts = Counter(
        (r["forms"][0] if r["kind"] == "group" else r["a"]).get("family", "none") for r in kept
    )
    dtype_counts = Counter(
        (r["forms"][0] if r["kind"] == "group" else r["a"]).get("decision_type", "choice") for r in kept
    )
    manifest = {
        "seed": args.seed,
        "tag": args.tag,
        "total_records": len(kept),
        "dropped_on_final_audit": leaks,
        "kind_counts": dict(Counter(r["kind"] for r in kept)),
        "dtype_counts": dict(dtype_counts),
        "top_families": dict(fam_counts.most_common(25)),
        "pillar_counts": {
            "base_retained": len(base_recs),
            "self_knowledge_known": len(sel_known),
            "self_knowledge_decline": len(sel_unk),
            "borderline_symmetry_groups": len(borderline_groups),
            "ablated_decline": len(abl_records),
            "helpsteer2_score": len(hs2_recs),
            "struct_profile_score": len(struct_score_recs),
            "multi_option_choice": len(multiopt_recs),
            "safety_v9": len(safety_recs),
            "when2call_v9": len(w2c_recs),
            "paperclip_extra": len(paperclip_extra),
            "injection_extra": len(inj_extra),
        },
        "calibration_items": len(full_cal),
        "mine_stats": dict(mine_stats),
        "eval_injection_guardrail": "PASS (0 held-out eval injection strings)",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare leak-free PhD STEM + factual mining pool")
    p_prep.add_argument("--data-v4-dir", type=Path, default=Path("data_v4"))
    p_prep.add_argument("--data-v5-dir", type=Path, default=Path("data_v5"))
    p_prep.add_argument("--aa-cache-dir", type=Path, default=Path("runs/aa_cache"))
    p_prep.add_argument("--aa-phase0-dir", type=Path, default=Path("runs/aa_phase0"))
    p_prep.add_argument("--out-dir", type=Path, default=Path("runs/mine_v9"))
    p_prep.add_argument("--n-supergpqa", type=int, default=900)
    p_prep.add_argument("--n-mmlu-pro", type=int, default=400)
    p_prep.add_argument("--n-sciq", type=int, default=900)
    p_prep.add_argument("--n-v4-knowledge", type=int, default=800)
    p_prep.add_argument("--n-v4-hard", type=int, default=700)
    p_prep.add_argument("--seed", type=int, default=2039)

    p_mine = sub.add_parser("mine-tinker", help="Score mining pool on Tinker :free ($0.00)")
    p_mine.add_argument("--mine-dir", type=Path, default=Path("runs/mine_v9"))
    p_mine.add_argument("--out-jsonl", type=Path, default=None)
    p_mine.add_argument("--model-name", type=str, default=None)
    p_mine.add_argument("--allow-paid", action="store_true")
    p_mine.add_argument("--batch-size", type=int, default=48)
    p_mine.add_argument("--max-seq-len", type=int, default=4096)

    p_bld = sub.add_parser("build", help="Assemble full leak-free data_v9 dataset")
    p_bld.add_argument("--mine-dir", type=Path, default=Path("runs/mine_v9"))
    p_bld.add_argument("--scores-jsonl", type=Path, default=None)
    p_bld.add_argument("--base-v8-dir", type=Path, default=Path("data_v8q2"))
    p_bld.add_argument("--data-v5-dir", type=Path, default=Path("data_v5"))
    p_bld.add_argument("--aa-cache-dir", type=Path, default=Path("runs/aa_cache"))
    p_bld.add_argument("--aa-phase0-dir", type=Path, default=Path("runs/aa_phase0"))
    p_bld.add_argument("--out-dir", type=Path, default=Path("data_v9i"))
    p_bld.add_argument("--tag", type=str, default="inkling")
    p_bld.add_argument("--conf-threshold", type=float, default=0.55)
    p_bld.add_argument("--n-known", type=int, default=1500)
    p_bld.add_argument("--n-decline", type=int, default=350)
    p_bld.add_argument("--n-borderline-groups", type=int, default=350)
    p_bld.add_argument("--n-ablated", type=int, default=100)
    p_bld.add_argument("--known-decline-mass", type=float, default=0.025)
    p_bld.add_argument("--known-hint-frac", type=float, default=0.90)
    p_bld.add_argument("--group-frac", type=float, default=0.55)
    p_bld.add_argument("--n-helpsteer", type=int, default=0)
    p_bld.add_argument("--n-struct-score", type=int, default=0)
    p_bld.add_argument("--n-multiopt", type=int, default=500)
    p_bld.add_argument("--n-safety", type=int, default=1200)
    p_bld.add_argument("--n-w2c-tc", type=int, default=2800)
    p_bld.add_argument("--n-w2c-ca", type=int, default=1600)
    p_bld.add_argument("--n-w2c-rfi", type=int, default=1100)
    p_bld.add_argument("--n-receipt-docs", type=int, default=100)
    p_bld.add_argument("--n-billing-docs", type=int, default=60)
    p_bld.add_argument("--n-extra-injections", type=int, default=240)
    p_bld.add_argument("--seed", type=int, default=2039)

    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare_pool(args)
    elif args.cmd == "mine-tinker":
        asyncio.run(_mine_tinker_async(args))
    elif args.cmd == "build":
        build_dataset(args)


if __name__ == "__main__":
    main()
