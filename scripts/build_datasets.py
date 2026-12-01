"""Build leak-free eval, calibration, and training datasets for Inkling-2-Mini decision training.

Downloads raw kev-suites & JevBench files into --cache-dir (can be on Windows PC or temp dir),
screens all train splits against JevBench Public 231 + Transfer-v9 test, adds symmetry twins and
abstention phrasing diversity, and writes compact JSONLs to --out-dir.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from decisions.datasets import (
    KEV_SUITES_BASE_URL,
    build_symmetry_probe,
    download_file,
    filter_contaminated,
    load_jevbench_public,
    parse_kev_row,
    write_jsonl,
)
from decisions.schema import DecisionExample, make_negated_noul_twin, make_permuted_twin


def make_buried_needle_example(
    ex: DecisionExample,
    distractors: list[str],
    rng: random.Random,
) -> DecisionExample:
    """Bury ex.state inside 4-9 unrelated distractor chunks from clean train data."""
    k = rng.randint(4, 9)
    chosen = rng.sample(distractors, min(k, len(distractors)))
    needle = ex.state.strip()
    pos = rng.randint(0, len(chosen))
    chunks = chosen[:pos] + [needle] + chosen[pos:]
    if rng.random() < 0.5:
        new_state = "records: " + json.dumps([c[:450] for c in chunks], ensure_ascii=False)
    else:
        new_state = "\n\n---\n\n".join(chunks)
    return DecisionExample(
        id=f"{ex.id}__buried",
        source=f"{ex.source}_buried",
        split="train",
        decision_type=ex.decision_type,
        state=new_state[:11500],
        question=ex.question,
        options=list(ex.options),
        label_index=ex.label_index,
        soft_targets=list(ex.soft_targets) if ex.soft_targets else None,
        criteria=ex.criteria,
        family="buried_needle",
        group_id=ex.group_id or ex.id,
        metadata={**ex.metadata, "booster": "buried_needle"},
    )


def make_missing_evidence_example(
    ex: DecisionExample,
    rng: random.Random,
) -> DecisionExample | None:
    """Create an evidence-ablated twin with calibrated uniform soft_targets [1/K, ..., 1/K].

    Removes numeric/fact sentences from the 'case' portion while keeping the policy/rubric intact,
    teaching the model genuine epistemic uncertainty when deciding evidence is missing.
    """
    state = ex.state.strip()
    if len(state) < 60 or len(ex.options) < 2:
        return None
    # If structured as policy + case, ablate facts from case while keeping policy intact
    if "case:" in state.lower():
        m = re.search(r"(?i)\bcase\s*:", state)
        if not m:
            return None
        head = state[: m.end()]
        case_body = state[m.end() :].strip()
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", case_body) if s.strip()]
        if len(sents) < 2:
            return None
        # Keep only 1 non-numeric / background sentence (or a generic context line) so deciding facts are gone
        non_num = [s for s in sents if not re.search(r"\d", s)]
        kept = non_num[:1] if non_num else ["The case was submitted for standard review without supporting measurements or dates."]
        new_state = f"{head} {' '.join(kept)}"
    else:
        lines = [ln.strip() for ln in state.splitlines() if ln.strip()]
        if len(lines) < 3:
            return None
        # Keep policy/header lines, drop fact/bullet lines containing numbers/dates
        kept_lines = [ln for ln in lines[:2]] + [
            "Supporting transaction dates, amounts, and verification details were omitted from the record."
        ]
        new_state = "\n".join(kept_lines)

    k = len(ex.options)
    uniform = [round(1.0 / k, 6)] * k
    return DecisionExample(
        id=f"{ex.id}__unknowable",
        source=f"{ex.source}_unknowable",
        split="train",
        decision_type=ex.decision_type,
        state=new_state,
        question=ex.question,
        options=list(ex.options),
        label_index=0,
        soft_targets=uniform,
        criteria=ex.criteria,
        family="unknowable_calibration",
        group_id=ex.group_id or ex.id,
        metadata={**ex.metadata, "booster": "missing_evidence_uniform"},
    )


def load_kev_jsonl(
    cache_dir: Path,
    rel_path: str,
    split: str,
    suite_name: str,
    rng: random.Random,
    diversify_abstention: bool = False,
    max_chars: int = 8000,
) -> list[DecisionExample]:
    local_path = download_file(
        f"{KEV_SUITES_BASE_URL}/{rel_path}",
        cache_dir / "kev-suites" / rel_path,
    )
    items: list[DecisionExample] = []
    with local_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for ex in parse_kev_row(
                row,
                split=split,
                suite_name=suite_name,
                rng=rng,
                diversify_abstention=diversify_abstention,
            ):
                if len(ex.state) <= max_chars:
                    items.append(ex)
    return items


def stratified_sample(
    items: list[DecisionExample],
    target_n: int,
    rng: random.Random,
) -> list[DecisionExample]:
    if len(items) <= target_n:
        out = list(items)
        rng.shuffle(out)
        return out
    by_src: dict[str, list[DecisionExample]] = {}
    for ex in items:
        by_src.setdefault(ex.source, []).append(ex)
    for lst in by_src.values():
        rng.shuffle(lst)

    selected: list[DecisionExample] = []
    sources = sorted(by_src.keys())
    idx = {s: 0 for s in sources}
    while len(selected) < target_n:
        progressed = False
        for s in sources:
            if idx[s] < len(by_src[s]):
                selected.append(by_src[s][idx[s]])
                idx[s] += 1
                progressed = True
                if len(selected) >= target_n:
                    break
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-size", type=int, default=12000)
    ap.add_argument("--cal-size", type=int, default=600)
    ap.add_argument("--transfer-eval-size", type=int, default=400)
    ap.add_argument("--sym-ratio", type=float, default=0.35, help="Fraction of train items paired with symmetry twins")
    ap.add_argument("--hard-heavy", action="store_true", help="Use all hard-v1 + compositional/documents focus for v2")
    ap.add_argument("--v3-frontier", action="store_true", help="v3 mix: all hard-v1 + all knowledge MCQ + buried needles + missing-evidence calibration twins")
    ap.add_argument("--v4-clean", action="store_true", help="v4 mix: pure clean v2 core + surgical v3 real knowledge MCQ & full compositional/legacy_policy (zero synthetic noise)")
    ap.add_argument("--max-chars", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # 1. STRICTLY EVAL-ONLY DATASETS
    print("Loading JevBench Public 231...")
    jevbench = load_jevbench_public(args.cache_dir)
    print(f"  JevBench Public: {len(jevbench)} items ({Counter(e.source for e in jevbench)})")

    print("Loading Kev Transfer-v9 Test (unseen sources)...")
    transfer_all = load_kev_jsonl(
        args.cache_dir, "v9/transfer-v9/test.jsonl", split="eval", suite_name="transfer_v9", rng=rng
    )
    transfer_eval = stratified_sample(transfer_all, args.transfer_eval_size, rng)
    print(f"  Transfer-v9 Test: {len(transfer_eval)} / {len(transfer_all)} sampled ({Counter(e.source for e in transfer_eval)})")

    # 2. HELD-OUT CALIBRATION SPLIT (never trained on!)
    print("Loading Decision-v8 Calibration split...")
    cal_all = load_kev_jsonl(
        args.cache_dir, "v8/decision-v8/calibration.jsonl", split="calibration", suite_name="decision_v8_cal", rng=rng
    )
    cal_all, cal_drop = filter_contaminated(cal_all, jevbench + transfer_eval)
    cal_items = stratified_sample(cal_all, args.cal_size, rng)
    print(f"  Calibration: {len(cal_items)} items (dropped {cal_drop} eval overlaps)")

    # 3. SYMMETRY EVAL PROBE (paired on JevBench + Transfer-v9)
    sym_pairs = build_symmetry_probe(jevbench + transfer_eval[:100], seed=args.seed, max_pairs=160)
    print(f"  Symmetry probe: {len(sym_pairs)} pairs")

    # 4. CLEAN LEAK-FREE TRAINING CORPUS
    print("Loading training suites (decision-v8, hard-v1, documents-v1, public-pool-v6)...")
    train_dec = load_kev_jsonl(
        args.cache_dir, "v8/decision-v8/train.jsonl", split="train", suite_name="decision_v8", rng=rng, diversify_abstention=True, max_chars=args.max_chars
    )
    train_hard = load_kev_jsonl(
        args.cache_dir, "hard-v1/train.jsonl", split="train", suite_name="hard_v1", rng=rng, diversify_abstention=True, max_chars=args.max_chars
    )
    train_docs = load_kev_jsonl(
        args.cache_dir, "documents-v1/train.jsonl", split="train", suite_name="documents_v1", rng=rng, diversify_abstention=True, max_chars=args.max_chars
    )
    train_pub = load_kev_jsonl(
        args.cache_dir, "public-pool-v6/train.jsonl", split="train", suite_name="public_pool_v6", rng=rng, diversify_abstention=True, max_chars=args.max_chars
    )
    print(f"  Raw counts: dec={len(train_dec)}, hard={len(train_hard)}, docs={len(train_docs)}, pub={len(train_pub)}")

    if args.v4_clean:
        # Pure clean natural data (zero synthetic heuristic distortion):
        # ALL hard-v1 + ALL compositional/legacy_policy + balanced real knowledge MCQ (arc/openbookqa/csqa)
        # + long documents (cfpb) + broad public transfer pool
        pub_knowledge = [e for e in train_pub if e.source in ("arc", "openbookqa", "csqa")]
        pub_other = [e for e in train_pub if e.source not in ("arc", "openbookqa", "csqa")]
        dec_rules = [e for e in train_dec if e.source in ("compositional", "legacy_policy")]
        dec_other = [e for e in train_dec if e.source not in ("compositional", "legacy_policy")]

        combined = (
            list(train_hard)
            + list(dec_rules)
            + stratified_sample(pub_knowledge, 1800, rng)
            + stratified_sample(train_docs, 1800, rng)
            + stratified_sample(dec_other + pub_other, 2400, rng)
        )
    elif args.v3_frontier:
        # 1) ALL hard-v1 (long_policy, multi_hop, judge, ambiguous, probability, tradeoff, temporal_numeric)
        # 2) ALL knowledge MCQ (arc, openbookqa, csqa) + ALL compositional & legacy_policy
        # 3) Clean documents + broad transfer pool
        # 4) Boosters strictly generated from clean train items: Buried-Needle + Missing-Evidence Uniform Calibration
        pub_knowledge = [e for e in train_pub if e.source in ("arc", "openbookqa", "csqa")]
        pub_other = [e for e in train_pub if e.source not in ("arc", "openbookqa", "csqa")]
        dec_rules = [e for e in train_dec if e.source in ("compositional", "legacy_policy")]
        dec_other = [e for e in train_dec if e.source not in ("compositional", "legacy_policy")]

        base_pool = (
            list(train_hard)
            + list(pub_knowledge)
            + list(dec_rules)
            + stratified_sample(train_docs, 2200, rng)
            + stratified_sample(dec_other + pub_other, 2400, rng)
        )
        # Screen base_pool BEFORE creating boosters so zero eval text can ever enter boosters or distractors
        base_pool, base_drop = filter_contaminated(base_pool, jevbench + transfer_all + cal_items)
        print(f"  v3 clean base_pool: {len(base_pool)} (pre-booster dropped {base_drop})")

        # Build distractor text pool strictly from clean train docs/news/encyclopedia
        distractors = [
            e.state[:500]
            for e in base_pool
            if e.source in ("cfpb", "agnews", "dbpedia14", "yelp", "imdb") and len(e.state) >= 120
        ]
        rng.shuffle(distractors)

        # Booster A: Buried-needle decisions (+1,500)
        needle_cands = [
            e for e in base_pool
            if e.source in ("boolq", "mnli", "compositional", "legacy_policy", "hard_long_policy", "hard_multi_hop", "hard_ambiguous")
            and 60 <= len(e.state) <= 1800
        ]
        rng.shuffle(needle_cands)
        buried_items = [make_buried_needle_example(e, distractors, rng) for e in needle_cands[:1500]]

        # Booster B: Missing-evidence calibration twins with uniform soft_targets (+1,500)
        unk_cands = [
            e for e in base_pool
            if e.source in ("compositional", "legacy_policy", "hard_tradeoff", "hard_temporal_numeric", "hard_long_policy", "hard_judge")
            and e.soft_targets is None
        ]
        rng.shuffle(unk_cands)
        unk_items: list[DecisionExample] = []
        for e in unk_cands:
            u = make_missing_evidence_example(e, rng)
            if u is not None:
                unk_items.append(u)
            if len(unk_items) >= 1500:
                break

        print(f"  v3 boosters: buried={len(buried_items)}, missing_evidence_uniform={len(unk_items)}")
        combined = base_pool + buried_items + unk_items
    elif args.hard_heavy:
        # Keep ALL hard-v1 items + rich compositional/knowledge/document mix
        n_hard = len(train_hard)
        rem = max(args.train_size - n_hard, 2000)
        n_dec = int(rem * 0.50)
        n_docs = int(rem * 0.30)
        n_pub = rem - n_dec - n_docs
        combined = (
            stratified_sample(train_dec, n_dec, rng)
            + stratified_sample(train_hard, n_hard, rng)
            + stratified_sample(train_docs, n_docs, rng)
            + stratified_sample(train_pub, n_pub, rng)
        )
    else:
        n_dec = int(args.train_size * 0.35)
        n_hard = int(args.train_size * 0.30)
        n_docs = int(args.train_size * 0.20)
        n_pub = args.train_size - n_dec - n_hard - n_docs
        combined = (
            stratified_sample(train_dec, n_dec, rng)
            + stratified_sample(train_hard, n_hard, rng)
            + stratified_sample(train_docs, n_docs, rng)
            + stratified_sample(train_pub, n_pub, rng)
        )

    # Deduplicate & screen strictly against ALL eval & calibration splits
    seen_fps: set[str] = set()
    deduped: list[DecisionExample] = []
    for ex in combined:
        fp = ex.content_fingerprint() + "::" + ex.question[:60]
        if fp not in seen_fps:
            seen_fps.add(fp)
            deduped.append(ex)

    clean_train, dropped = filter_contaminated(deduped, jevbench + transfer_all + cal_items)
    print(f"  Clean train after dedup & contamination filter: {len(clean_train)} (dropped {dropped})")

    # Build paired training records: some singles, some explicit (orig, twin, perm) pairs for symmetry JS loss!
    rng.shuffle(clean_train)
    train_records: list[dict] = []
    n_sym = 0
    for idx, ex in enumerate(clean_train):
        # Randomly shuffle base option order on choice tasks so letter A isn't biased
        if ex.decision_type == "choice" and rng.random() < 0.5:
            ex, _ = make_permuted_twin(ex, rng, swap_letters=False)
            ex.id = ex.id.replace("__sym", "")

        if rng.random() < args.sym_ratio:
            twin_pair = None
            if ex.decision_type == "noul" and rng.random() < 0.5:
                twin_pair = make_negated_noul_twin(ex)
            if twin_pair is None:
                twin_pair = make_permuted_twin(ex, rng, swap_letters=(idx % 4 == 0))
            twin, perm = twin_pair
            train_records.append({"kind": "pair", "a": ex.to_dict(), "b": twin.to_dict(), "perm": perm})
            n_sym += 1
        else:
            train_records.append({"kind": "single", "a": ex.to_dict()})

    # Write outputs
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "eval_jevbench_231.jsonl", jevbench)
    write_jsonl(args.out_dir / "eval_transfer_v9.jsonl", transfer_eval)
    write_jsonl(args.out_dir / "calibration.jsonl", cal_items)

    with (args.out_dir / "eval_symmetry.jsonl").open("w", encoding="utf-8") as fh:
        for orig, twin, perm in sym_pairs:
            fh.write(json.dumps({"a": orig.to_dict(), "b": twin.to_dict(), "perm": perm}, ensure_ascii=False) + "\n")

    with (args.out_dir / "train_paired.jsonl").open("w", encoding="utf-8") as fh:
        for rec in train_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "eval_jevbench_231": len(jevbench),
        "eval_transfer_v9": len(transfer_eval),
        "eval_symmetry_pairs": len(sym_pairs),
        "calibration": len(cal_items),
        "train_records": len(train_records),
        "train_symmetry_pairs": n_sym,
        "dropped_contaminated": dropped,
        "train_types": dict(Counter(r["a"]["decision_type"] for r in train_records)),
        "train_sources": dict(Counter(r["a"]["source"] for r in train_records).most_common(20)),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nManifest:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
