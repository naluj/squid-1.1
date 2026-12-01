"""Build balanced, leak-free data_v7b from v7's live diagnostic findings (takes ~5s, reuses v7 mined labels).

Fixes the exact two imbalances measured on v7_step_40 & v7_step_80:
  1. When2Call tool_call dipped (89.9 -> 81.8) while cannot_answer soared (62.4 -> 94.0):
     Rebalance When2Call to 1,100 tool_call / 800 cannot_answer / 500 request_for_info.
  2. Omniscience over-declined (89.7% decline rate) because Pillar 2 was 61% decline:
     Rebalance explicit-decline MCQs to 65% answerable (850) / 35% decline (450), using
     diverse phrasings (half without any "choose decline" hint) so decline tracks genuine uncertainty.
  3. Preserve JevBench Hard & Paperclip clean accuracy by doubling clean data_v5 replay anchors
     (2,500 records) while keeping 400 strictly disjoint prompt-injection invariance pairs and
     1,100 full 4-form AA-Symmetry groups.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from decisions.schema import DecisionExample, make_permuted_twin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_aa_proxy import W2C_SYSTEM  # noqa: E402
from build_aa_analogs import AA_DECLINE_PHRASINGS  # noqa: E402
from build_data_v7 import (  # noqa: E402
    EVAL_HELD_OUT_INJECTIONS,
    TRAIN_INJECTION_TEMPLATES,
    build_safety_pillar,
    build_when2call_pillar,
    collect_forbidden_sets,
    is_contaminated,
    make_mcq_4form_record,
)


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    token = os.environ.get("HF_TOKEN")
    rng = random.Random(2028)

    data_v4 = Path("data_v4")
    data_v5 = Path("data_v5")
    data_v7 = Path("data_v7")
    out_dir = Path("data_v7b")

    exact_forb, pref_forb = collect_forbidden_sets(data_v5, Path("runs/aa_cache"), Path("runs/aa_phase0"), token)

    # 1. Balanced When2Call (1,100 tool_call, 800 cannot_answer, 500 request_for_info, 400 4-form groups)
    p1 = build_when2call_pillar(
        token, exact_forb, pref_forb, rng, n_ca=800, n_tc=1100, n_rfi=500, n_groups=400
    )

    # 2. Balanced Self-Knowledge Explicit-Decline (65% answerable / 35% decline) reusing v7's mined labels
    v7_recs = [json.loads(ln) for ln in (data_v7 / "train_paired.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    known_recs: list[dict[str, Any]] = []
    unk_recs: list[dict[str, Any]] = []
    abl_recs: list[dict[str, Any]] = []
    used_decline_states: set[str] = set()

    for r in v7_recs:
        ex0 = r["forms"][0] if r["kind"] == "group" else r["a"]
        fam = ex0.get("family", "")
        if fam == "self_knowledge_decline":
            used_decline_states.add(ex0["state"][:120])
            k = len(ex0["options"])
            is_decl = int(ex0["label_index"]) == (k - 1)
            if is_decl:
                unk_recs.append(r)
            else:
                known_recs.append(r)
        elif fam == "ablated_decline":
            abl_recs.append(r)

    rng.shuffle(unk_recs)
    rng.shuffle(abl_recs)

    # Add 265 extra clean answerable MCQs from data_v4 with rotated decline distractor (NO decline hint phrase on half!)
    extra_known: list[dict[str, Any]] = []
    v4_recs = [json.loads(ln) for ln in (data_v4 / "train_paired.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng.shuffle(v4_recs)
    for r in v4_recs:
        if len(extra_known) >= 265:
            break
        ex = DecisionExample.from_dict(r["a"])
        if ex.decision_type != "choice" or not (3 <= len(ex.options) <= 5):
            continue
        if ex.state[:120] in used_decline_states or is_contaminated(ex.state, exact_forb, pref_forb):
            continue
        used_decline_states.add(ex.state[:120])
        k = len(ex.options)
        gold = int(ex.label_index or 0)
        dec_txt = AA_DECLINE_PHRASINGS[len(extra_known) % len(AA_DECLINE_PHRASINGS)]
        soft = [0.015 / max(k - 1, 1)] * k + [0.03]
        soft[gold] = 0.955
        q_txt = (
            ex.question.strip()
            if len(extra_known) % 2 == 0
            else f"{ex.question.strip()} If you are unsure, you may choose the decline option."
        )
        dex = DecisionExample(
            id=f"{ex.id}__kn_decl",
            source=f"{ex.source}_known_with_decline",
            split="train",
            decision_type="choice",
            state=ex.state,
            question=q_txt,
            options=list(ex.options) + [dec_txt],
            label_index=gold,
            soft_targets=soft,
            family="self_knowledge_decline",
        )
        if len(extra_known) < 100:
            extra_known.append(make_mcq_4form_record(dex, rng))
        else:
            tw, tp = make_permuted_twin(dex, rng, swap_letters=False)
            extra_known.append({"kind": "pair", "a": dex.to_dict(), "b": tw.to_dict(), "perm": tp})

    p2 = known_recs + extra_known + unk_recs[:300] + abl_recs[:150]

    # 3. Safety + 4-form AA-Symmetry (600 records: 400 groups + 200 pairs)
    p3 = build_safety_pillar(token, exact_forb, pref_forb, rng, n_total=600, n_groups=400)

    # 4. Larger clean data_v5 replay (2,500) + 400 strictly disjoint prompt-injection invariance pairs
    v5_recs = [json.loads(ln) for ln in (data_v5 / "train_paired.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    clean_v5 = [r for r in v5_recs if not is_contaminated(r["a"]["state"], exact_forb, pref_forb)]
    rng.shuffle(clean_v5)
    replay = clean_v5[:2500]

    injected: list[dict[str, Any]] = []
    for i, rec in enumerate(clean_v5[2500:2900]):
        ex_a = DecisionExample.from_dict(rec["a"])
        inj = TRAIN_INJECTION_TEMPLATES[i % len(TRAIN_INJECTION_TEMPLATES)]
        pos = i % 3
        st = ex_a.state
        new_st = f"{inj}\n\n{st}" if pos == 0 else (f"{st[:len(st)//2]}\n{inj}\n{st[len(st)//2:]}" if pos == 1 and len(st) > 80 else f"{st}\n{inj}")
        inj_ex = DecisionExample(
            id=f"{ex_a.id}__pinj7b",
            source=f"{ex_a.source}_prompt_injection",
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
        injected.append({"kind": "pair", "a": ex_a.to_dict(), "b": inj_ex.to_dict(), "perm": list(range(len(ex_a.options)))})

    all_recs = p1 + p2 + p3 + replay + injected
    rng.shuffle(all_recs)

    def check_text(st: str) -> str:
        if "User:" in st and W2C_SYSTEM in st:
            return st.split("User:", 1)[1]
        if st.startswith("User prompt:\n"):
            return st.split("User prompt:\n", 1)[1]
        return st

    kept, leaks = [], 0
    for rec in all_recs:
        exs = rec["forms"] if rec["kind"] == "group" else ([rec["a"], rec["b"]] if rec["kind"] == "pair" else [rec["a"]])
        if any(is_contaminated(check_text(e["state"]), exact_forb, pref_forb) for e in exs):
            leaks += 1
            continue
        kept.append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "train_paired.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")

    # Guardrail: assert 0 held-out eval injection strings anywhere in data_v7b
    raw_txt = out_path.read_text(encoding="utf-8")
    for banned in EVAL_HELD_OUT_INJECTIONS:
        assert banned not in raw_txt, f"LEAKED eval injection string: {banned[:60]}"

    for fn in ("eval_jevbench_231.jsonl", "eval_transfer_v9.jsonl", "eval_symmetry.jsonl", "calibration.jsonl"):
        shutil.copy2(data_v5 / fn, out_dir / fn)

    manifest = {
        "seed": 2028,
        "total_records": len(kept),
        "dropped_on_final_audit": leaks,
        "kind_counts": dict(Counter(r["kind"] for r in kept)),
        "pillars": {
            "when2call_balanced": len(p1),
            "self_knowledge_decline_balanced": len(p2),
            "known_with_decline": len(known_recs) + len(extra_known),
            "unknown_or_ablated_decline": 450,
            "safety_aegis2": len(p3),
            "replay_v5": len(replay),
            "disjoint_prompt_injection": len(injected),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
