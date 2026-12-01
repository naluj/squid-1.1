"""Leak-free dataset loaders, normalizers, symmetry/abstention augmenters, and contamination screener."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

import httpx

from decisions.schema import (
    ABSTENTION_PHRASINGS,
    OPTION_LETTERS,
    DecisionExample,
    make_negated_noul_twin,
    make_permuted_twin,
)

JEVBENCH_BASE_URL = "https://raw.githubusercontent.com/fstandhartinger/jevbench/main/datasets/public"
KEV_SUITES_BASE_URL = "https://huggingface.co/datasets/jaredpalmer/kev-suites/resolve/main"

INSUFFICIENT_KEYS = {
    "cannot_determine",
    "insufficient_info",
    "insufficient_information",
    "unknown",
    "not_enough_info",
    "undeterminable",
    "abstain",
    "idk",
}


def stringify_state(state: Any) -> str:
    if state is None:
        return ""
    if isinstance(state, str):
        return state.strip()
    if isinstance(state, dict):
        lines = []
        for k, v in state.items():
            if isinstance(v, (dict, list)):
                lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
            else:
                lines.append(f"{k}: {v}")
        return "\n".join(lines).strip()
    return json.dumps(state, ensure_ascii=False)


def parse_jevbench_row(row: dict[str, Any], tier: str) -> DecisionExample:
    """Convert one canonical fstandhartinger/jevbench public JSONL row into DecisionExample."""
    q = row["question"]
    qtype = q["type"].lower()
    if qtype not in ("choice", "noul", "score"):
        raise ValueError(f"Unsupported JevBench question type: {qtype}")

    labels = [str(x) for x in row["labels"]]
    raw_criteria = q.get("criteria")
    criteria_dict: dict[str, str] | None = None
    options: list[str] = []

    if qtype == "noul":
        # JevBench labels are typically ["no", "yes"] and criteria uses {"false": ..., "true": ...}
        if isinstance(raw_criteria, dict):
            criteria_dict = {}
            for lbl in labels:
                low = lbl.lower()
                desc = raw_criteria.get(lbl) or (
                    raw_criteria.get("true") if low in ("yes", "true") else raw_criteria.get("false")
                )
                if desc:
                    criteria_dict[lbl] = str(desc)
        options = labels
    elif qtype == "score":
        if isinstance(raw_criteria, list) and len(raw_criteria) == len(labels):
            options = [f"{lbl} — {desc}" for lbl, desc in zip(labels, raw_criteria)]
        elif isinstance(raw_criteria, dict):
            options = [f"{lbl} — {raw_criteria[lbl]}" if raw_criteria.get(lbl) else lbl for lbl in labels]
        else:
            options = labels
    else:  # choice
        if isinstance(raw_criteria, dict):
            options = [
                f"{lbl}: {raw_criteria[lbl]}" if raw_criteria.get(lbl) else lbl
                for lbl in labels
            ]
        else:
            options = labels

    expected = str(row["expected"])
    if expected in labels:
        label_idx = labels.index(expected)
    else:
        # Case-insensitive fallback
        lowered = [l.lower() for l in labels]
        label_idx = lowered.index(expected.lower())

    return DecisionExample(
        id=str(row["id"]),
        source=f"jevbench_{tier}",
        split="eval",
        decision_type=qtype,  # type: ignore[arg-type]
        state=stringify_state(row.get("state", "")),
        question=str(q.get("instructions", "")).strip(),
        options=options,
        label_index=label_idx,
        criteria=criteria_dict if qtype == "noul" else None,
        family=str(row.get("family") or tier),
        group_id=str(row.get("group") or row["id"]),
        metadata={"tier": tier, "raw_labels": labels},
    )


def parse_kev_row(
    row: dict[str, Any],
    split: str,
    suite_name: str,
    rng: random.Random | None = None,
    diversify_abstention: bool = False,
) -> list[DecisionExample]:
    """Convert one jaredpalmer/kev-suites record (which may hold 1+ questions) into DecisionExamples."""
    state_str = stringify_state(row.get("state", ""))
    meta = row.get("_meta") or {}
    base_id = str(meta.get("id") or f"{suite_name}/{hash(state_str)}")
    source = str(meta.get("source") or suite_name)
    family = str(meta.get("family") or source)
    group_id = str(meta.get("group_id") or base_id)
    questions = row.get("questions") or {}

    out: list[DecisionExample] = []
    for q_name, q in questions.items():
        qtype = str(q.get("type", "choice")).lower()
        if qtype not in ("choice", "noul", "score"):
            continue
        instructions = str(q.get("instructions") or q_name).strip()
        raw_criteria = q.get("criteria")
        raw_label = q.get("label")
        soft_targets: list[float] | None = None

        if qtype == "noul":
            options = ["no", "yes"]
            criteria_dict = None
            if isinstance(raw_criteria, dict):
                criteria_dict = {str(k): str(v) for k, v in raw_criteria.items() if v}
            if isinstance(raw_label, bool):
                label_idx = 1 if raw_label else 0
            elif isinstance(raw_label, (int, float)):
                if 0.0 < float(raw_label) < 1.0:
                    soft_targets = [1.0 - float(raw_label), float(raw_label)]
                    label_idx = 1 if float(raw_label) >= 0.5 else 0
                else:
                    label_idx = 1 if int(raw_label) != 0 else 0
            elif isinstance(raw_label, str):
                label_idx = 1 if raw_label.strip().lower() in ("yes", "true", "1") else 0
            else:
                continue
            out.append(
                DecisionExample(
                    id=f"{base_id}::{q_name}",
                    source=source,
                    split=split,
                    decision_type="noul",
                    state=state_str,
                    question=instructions,
                    options=options,
                    label_index=label_idx,
                    soft_targets=soft_targets,
                    criteria=criteria_dict,
                    family=family,
                    group_id=group_id,
                    metadata={"suite": suite_name, "q_name": q_name},
                )
            )
        elif qtype == "score":
            if isinstance(raw_criteria, list) and len(raw_criteria) >= 2:
                options = [f"{i} — {c}" for i, c in enumerate(raw_criteria)]
            elif isinstance(raw_criteria, dict) and len(raw_criteria) >= 2:
                options = [f"{k} — {v}" if v else str(k) for k, v in raw_criteria.items()]
            else:
                continue
            if len(options) > len(OPTION_LETTERS):
                continue
            if isinstance(raw_label, int) and 0 <= raw_label < len(options):
                label_idx = raw_label
            elif isinstance(raw_label, str) and raw_label.isdigit() and int(raw_label) < len(options):
                label_idx = int(raw_label)
            else:
                continue
            out.append(
                DecisionExample(
                    id=f"{base_id}::{q_name}",
                    source=source,
                    split=split,
                    decision_type="score",
                    state=state_str,
                    question=instructions,
                    options=options,
                    label_index=label_idx,
                    family=family,
                    group_id=group_id,
                    metadata={"suite": suite_name, "q_name": q_name},
                )
            )
        else:  # choice
            if not isinstance(raw_criteria, dict) or len(raw_criteria) < 2:
                continue
            keys = list(raw_criteria.keys())
            if len(keys) > len(OPTION_LETTERS):
                continue
            options = []
            for k in keys:
                desc = raw_criteria[k]
                if diversify_abstention and rng is not None and k.strip().lower() in INSUFFICIENT_KEYS:
                    alt = rng.choice(ABSTENTION_PHRASINGS)
                    options.append(alt)
                elif desc:
                    options.append(f"{k}: {desc}")
                else:
                    options.append(str(k))

            # Support hard string label or soft probability dict
            if isinstance(raw_label, dict):
                probs = [float(raw_label.get(k, 0.0)) for k in keys]
                s = sum(probs)
                if s <= 0:
                    continue
                soft_targets = [p / s for p in probs]
                label_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
            else:
                lbl_str = str(raw_label)
                if lbl_str in keys:
                    label_idx = keys.index(lbl_str)
                else:
                    low_keys = [k.lower() for k in keys]
                    if lbl_str.lower() in low_keys:
                        label_idx = low_keys.index(lbl_str.lower())
                    else:
                        continue

            out.append(
                DecisionExample(
                    id=f"{base_id}::{q_name}",
                    source=source,
                    split=split,
                    decision_type="choice",
                    state=state_str,
                    question=instructions,
                    options=options,
                    label_index=label_idx,
                    soft_targets=soft_targets,
                    family=family,
                    group_id=group_id,
                    metadata={"suite": suite_name, "q_name": q_name},
                )
            )

    return out


def download_file(url: str, dest: Path, timeout: float = 60.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as r:
        r.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in r.iter_bytes(chunk_size=1 << 16):
                fh.write(chunk)
    tmp.replace(dest)
    return dest


def load_jevbench_public(cache_dir: Path) -> list[DecisionExample]:
    """Download and parse all 231 public JevBench items (72 original, 48 easy, 111 hard)."""
    items: list[DecisionExample] = []
    for tier in ("original", "easy", "hard"):
        path = download_file(
            f"{JEVBENCH_BASE_URL}/{tier}.jsonl",
            cache_dir / "jevbench" / f"{tier}.jsonl",
        )
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    items.append(parse_jevbench_row(json.loads(line), tier=tier))
    return items


def build_symmetry_probe(
    examples: Iterable[DecisionExample],
    seed: int = 2026,
    max_pairs: int = 160,
) -> list[tuple[DecisionExample, DecisionExample, list[int]]]:
    """Create deterministic (original, twin, perm) pairs covering shuffles, letter swaps, and negations."""
    rng = random.Random(seed)
    pool = list(examples)
    rng.shuffle(pool)
    pairs: list[tuple[DecisionExample, DecisionExample, list[int]]] = []
    for i, ex in enumerate(pool):
        if len(pairs) >= max_pairs:
            break
        if ex.decision_type == "noul" and i % 2 == 0:
            neg = make_negated_noul_twin(ex)
            if neg is not None:
                pairs.append((ex, neg[0], neg[1]))
                continue
        swap_letters = (i % 3 == 0)
        twin, perm = make_permuted_twin(ex, rng, swap_letters=swap_letters)
        pairs.append((ex, twin, perm))
    return pairs


def filter_contaminated(
    train_items: list[DecisionExample],
    eval_items: Iterable[DecisionExample],
) -> tuple[list[DecisionExample], int]:
    """Remove any train item whose normalized state+question, state, or 120-char prefix collides with eval."""
    eval_fps: set[str] = set()
    eval_states: set[str] = set()
    eval_prefixes: set[str] = set()
    for ex in eval_items:
        eval_fps.add(ex.content_fingerprint())
        norm_state = " ".join(ex.state.lower().split())
        if len(norm_state) >= 25:
            eval_states.add(norm_state)
        if len(norm_state) >= 80:
            eval_prefixes.add(norm_state[:120])

    kept: list[DecisionExample] = []
    dropped = 0
    for ex in train_items:
        if ex.content_fingerprint() in eval_fps:
            dropped += 1
            continue
        norm_state = " ".join(ex.state.lower().split())
        if len(norm_state) >= 25 and norm_state in eval_states:
            dropped += 1
            continue
        if len(norm_state) >= 80 and norm_state[:120] in eval_prefixes:
            dropped += 1
            continue
        kept.append(ex)
    return kept, dropped


def write_jsonl(path: Path, items: Iterable[DecisionExample]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for ex in items:
            fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[DecisionExample]:
    items: list[DecisionExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(DecisionExample.from_dict(json.loads(line)))
    return items
