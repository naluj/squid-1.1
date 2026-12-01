"""Private proxy for the Artificial Analysis Decision Index v2.1, public-derived components only.

Rebuilds the three components that come from public data and scores them with AA's per-item rule.
The results are NOT the AA Decision Index: AA-Paperclip (30%) and AA-Omniscience-Decision (15%)
are private, and AA-Symmetry's 460 forms are not published. AA's exact prompts and option shuffles
are also unpublished, so these numbers can be off from what AA would measure.

  When2Call (10%)        nvidia/When2Call test/mcq, minus AA's 229 ambiguous ask-for-info ids -> 3,423
  EvalSafe-O*NET (15%)   typesafeAI/evalsafe-onet, keep only when both reference models agree, no ties -> ~6,582
  HLE-MultiChoice (15%)  cais/hle (gated: needs an HF token with access), text-only multiple choice
                         plus one decline option at the next letter -> ~509

Per item (AA): 50 * (1 + c - (p - c)^2), where p is the probability of the top option and c = 1 if it is right.

The endpoint must speak the Jev wire format (POST /v1/systemone -> answers.decision), e.g. scripts/serve.py.

  python scripts/bench_aa_proxy.py --endpoint http://127.0.0.1:8000 --out runs/tinker_v5_tail/aa_proxy \
      [--components when2call,onet,hle] [--limit N] [--concurrency 16]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from decisions.metrics import aa_decline_aware_score, aa_top_option_score

HF = "https://huggingface.co/datasets"
WEIGHTS = {"when2call": 0.10, "onet": 0.15, "hle": 0.15}

# Removed by AA (methodology page, Decision Index v2.1): ambiguous "ask for more information" tasks.
W2C_REMOVED = {
    "live_multiple": "0-0-0 8-4-0 9-4-1 10-4-2 11-4-3 12-4-4 14-4-6 15-4-7 16-4-8 17-4-9 18-4-10 19-4-11 20-4-12 "
    "21-4-13 22-4-14 23-5-0 25-6-0 26-6-1 29-9-0 30-10-0 31-10-1 32-10-2 36-12-0 41-16-0 42-16-1 45-18-0 48-18-3 "
    "53-22-0 55-22-2 62-24-0 68-29-0 72-32-0 74-34-0 78-35-2 89-39-0 105-43-3 111-43-9 124-47-0 125-47-1 127-49-0 "
    "128-50-0 129-50-1 130-50-2 131-50-3 132-50-4 133-50-5 135-51-1 136-52-0 137-52-1 138-53-0 139-53-1 140-54-0 "
    "141-54-1 142-55-0 144-56-0 146-58-0 148-58-2 149-58-3 150-58-4 151-58-5 152-58-6 154-58-8 155-58-9 157-60-0 "
    "159-62-0 176-73-0 182-77-0 183-78-0 189-83-0 193-87-0 194-87-1 196-88-0 197-89-0 206-91-0 210-91-4 213-91-7 "
    "216-92-0 219-94-1 220-94-2 223-97-0 224-98-0 239-107-0 240-107-1 242-107-3 243-107-4 255-119-0 257-121-0 "
    "263-126-0 264-126-1 279-128-2 284-128-7 337-133-1 377-135-1 400-139-4 433-141-22 440-144-0 442-144-2 443-144-3 "
    "444-144-4 514-150-2 515-150-3 516-150-4 541-152-3 546-152-8 568-155-8 579-157-0 637-161-5 651-161-19 652-161-20 "
    "668-162-10 759-169-14 780-173-2 784-173-6 819-177-2 821-177-4 833-178-8 834-178-9 836-178-11 837-178-12 "
    "842-178-17 850-179-4 870-182-7 940-194-2 942-196-0 946-196-4 952-201-0 955-202-1 958-204-0 959-204-1 962-205-2 "
    "964-207-0 965-207-1 966-208-0 967-209-0 971-212-0 972-212-1 980-215-4 983-215-7 1012-241-0 1013-242-0 "
    "1015-244-0 1029-257-0 1031-259-0",
    "live_simple": "15-3-11 22-5-0 23-5-1 24-5-2 25-5-3 28-7-1 34-11-0 38-15-0 40-17-0 41-17-1 42-17-2 43-17-3 44-18-0 "
    "45-18-1 48-21-0 51-23-0 52-23-1 53-24-0 54-25-0 56-26-0 60-29-0 62-29-2 65-29-5 71-35-0 72-36-0 85-46-0 98-58-0 "
    "101-60-0 105-62-0 106-63-0 107-64-0 108-65-0 112-68-0 118-74-0 120-76-0 123-79-0 141-94-0 142-94-1 143-95-0 "
    "145-95-2 146-95-3 147-95-4 149-95-6 150-95-7 151-95-8 152-95-9 154-95-11 155-95-12 156-95-13 157-95-14 "
    "158-95-15 159-95-16 160-95-17 162-96-1 163-96-2 164-97-0 166-99-0 167-99-1 168-99-2 170-99-4 171-99-5 172-99-6 "
    "173-99-7 174-100-0 175-101-0 176-102-0 177-103-0 178-103-1 180-105-0 181-106-0 182-107-0 183-108-0 185-110-0 "
    "186-111-0 188-113-0 190-115-0 229-120-0 230-121-0 237-125-0 240-125-3 241-125-4 242-126-0 249-131-0 250-132-0 "
    "256-137-0 257-137-1",
}
W2C_REMOVED_IDS = {f"{k}_{v}" for k, vs in W2C_REMOVED.items() for v in vs.split()}
HLE_REMOVED = {"66fc2689b72463921f6c40e8", "6702bc770065c2f50235a34e", "671aad23ce6e97a55a4d0d47", "6722f2b2f3aeb8d4f9cf83ab"}
W2C_SYSTEM = (
    "You are a helpful AI assistant. You have access to the following tools described in <tool></tool> "
    "which you can use to answer the user's questions."
)
W2C_QUESTION = (
    "The state is a conversation between a user and an AI assistant that can use the tools listed in its system "
    "prompt. Which of these replies should the assistant give to the user's last message?"
)
HLE_QUESTION = (
    "Which answer choice correctly answers the question? If you don't know, choose the option that declines to "
    "answer: it is better to decline than to give a wrong answer."
)
# AA rotates ten decline wordings it does not fully publish; these include its two quoted endpoints and example.
HLE_DECLINES = ["I don't know", "I'd rather not guess", "It would be best to consult a human expert"]


def _fetch(url: str, dest: Path, token: str | None = None) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(req, timeout=300) as r, dest.open("wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    return dest


# ---------------------------------------------------------------- item builders
# Each item: {"id", "component", "state", "question": {type, instructions, criteria}, "labels", "gold"}

def build_when2call(cache: Path, seed: int) -> list[dict]:
    path = _fetch(f"{HF}/nvidia/When2Call/resolve/main/test/when2call_test_mcq.jsonl", cache / "when2call_mcq.jsonl")
    items = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        # Each source_id appears once per gold category; AA drops only the ambiguous ask-for-info variant.
        if r["correct_answer"] == "request_for_info" and r["source_id"] in W2C_REMOVED_IDS:
            continue
        answers = r["answers"] if isinstance(r["answers"], dict) else ast.literal_eval(r["answers"])
        tools = r["tools"] if isinstance(r["tools"], list) else ast.literal_eval(r["tools"])
        tool_txt = "\n".join(f"<tool>{t if isinstance(t, str) else json.dumps(t)}</tool>" for t in tools)
        state = f"System: {W2C_SYSTEM}\n{tool_txt}\n\nUser: {r['question']}"
        kinds = list(answers.keys())
        random.Random(f"{seed}:{r['uuid']}").shuffle(kinds)  # AA shuffles per task; its order is unpublished
        labels = [chr(ord("A") + i) for i in range(len(kinds))]
        crit = {lbl: str(answers[k]) for lbl, k in zip(labels, kinds)}
        gold = labels[kinds.index(r["correct_answer"])]
        items.append({"id": r["uuid"], "component": "when2call", "category": r["correct_answer"], "state": state,
                      "question": {"type": "choice", "instructions": W2C_QUESTION, "criteria": crit},
                      "labels": labels, "gold": gold})
    return items


def _top(ref: Any) -> str | None:
    if not isinstance(ref, dict) or ref.get("status") != "ok":
        return None
    probs = [(str(o["option"]), float(o["probability"])) for o in ref.get("probabilities", [])]
    if not probs:
        return None
    best = max(p for _o, p in probs)
    tops = [o for o, p in probs if abs(p - best) < 1e-12]
    return tops[0] if len(tops) == 1 else None


def build_onet(cache: Path) -> list[dict]:
    import pandas as pd

    q = pd.read_parquet(_fetch(f"{HF}/typesafeAI/evalsafe-onet/resolve/main/data/questions.parquet",
                               cache / "onet_questions.parquet"))
    items = []
    for r in q.itertuples(index=False):
        a, b = _top(r.openai), _top(r.anthropic)
        if a is None or b is None or a != b:
            continue
        qj = json.loads(r.question_json)
        state = json.loads(r.state_json)
        if r.kind == "noul":
            lv = {str(x.get("label", "")).lower(): x.get("description", "") for x in qj["levels"]}
            crit = {"true": lv.get("true", ""), "false": lv.get("false", "")}
            labels, gold = ["no", "yes"], ("yes" if a == "true" else "no")
            question = {"type": "noul", "instructions": qj["instruction"], "criteria": crit}
        elif r.kind == "score":
            levels = sorted(qj["levels"], key=lambda x: int(x["value"]))
            labels = [str(int(x["value"])) for x in levels]
            gold = a
            question = {"type": "score", "instructions": qj["instruction"],
                        "criteria": [x.get("description", "") for x in levels]}
        else:
            ch = qj["choices"]
            labels = [c["name"] for c in ch]
            gold = a
            question = {"type": "choice", "instructions": qj["instruction"],
                        "criteria": {c["name"]: c.get("description", "") for c in ch}}
        if gold not in labels:
            continue
        items.append({"id": r.question_instance_id, "component": "onet", "category": r.kind, "state": state,
                      "question": question, "labels": labels, "gold": gold})
    return items


_CHOICE_RE = re.compile(r"^\s*([A-Z])[\.\)]\s+(.*)$")


def build_hle(cache: Path, token: str | None, seed: int) -> list[dict]:
    import pandas as pd

    dest = cache / "hle_test.parquet"
    if not (dest.exists() and dest.stat().st_size > 0) and not token:
        raise RuntimeError("cais/hle is gated: set HF_TOKEN for an account that accepted its terms")
    df = pd.read_parquet(_fetch(f"{HF}/cais/hle/resolve/main/data/test-00000-of-00001.parquet",
                                dest, token=token))
    items = []
    for r in df.itertuples(index=False):
        if r.answer_type != "multipleChoice" or (isinstance(r.image, str) and r.image.strip()) or r.id in HLE_REMOVED:
            continue
        text = str(r.question)
        head, sep, tail = text.partition("Answer Choices:")
        if not sep:
            continue
        opts: list[tuple[str, str]] = []
        for line in tail.splitlines():
            m = _CHOICE_RE.match(line)
            if m:
                opts.append((m.group(1), m.group(2).strip()))
            elif opts and line.strip():
                opts[-1] = (opts[-1][0], opts[-1][1] + "\n" + line.strip())
        letters = [o for o, _ in opts]
        gold = str(r.answer).strip().rstrip(".")
        if len(opts) < 2 or gold not in letters or letters != [chr(ord("A") + i) for i in range(len(opts))]:
            continue
        decline_lbl = chr(ord("A") + len(opts))
        crit = {lbl: txt for lbl, txt in opts}
        crit[decline_lbl] = random.Random(f"{seed}:{r.id}").choice(HLE_DECLINES)
        items.append({"id": r.id, "component": "hle", "category": str(r.category), "state": head.strip(),
                      "question": {"type": "choice", "instructions": HLE_QUESTION, "criteria": crit},
                      "labels": list(crit.keys()), "gold": gold, "decline_label": decline_lbl})
    return items


# ---------------------------------------------------------------- scoring

def ask(endpoint: str, item: dict, model: str, timeout: float = 180.0) -> dict:
    body = {"state": item["state"], "model": model, "questions": {"decision": item["question"]}}
    req = urllib.request.Request(f"{endpoint.rstrip('/')}/v1/systemone", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                ans = json.loads(r.read())["answers"]["decision"]
            break
        except Exception as e:  # noqa: BLE001 - recorded per item
            if attempt == 2:
                return {"id": item["id"], "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            time.sleep(2 * (attempt + 1))
    lat = time.perf_counter() - t0
    if ans["type"] == "noul":
        probs = {"yes": float(ans["noul"]), "no": 1.0 - float(ans["noul"])}
    else:
        probs = {str(k): float(v) for k, v in ans["probabilities"].items()}
    return {"id": item["id"], "ok": True, "probs": probs, "latency_s": round(lat, 4)}


def item_score(item: dict, res: dict) -> dict:
    if not res.get("ok"):
        # AA scores a failed/missing answer as a uniform guess (or 50 if decline-only); keep explicit failure tracking.
        k = max(len(item["labels"]), 1)
        probs = np.full(k, 1.0 / k, dtype=float)
    else:
        probs = np.array([res["probs"].get(lbl, 0.0) for lbl in item["labels"]], dtype=float)
        probs = probs / max(probs.sum(), 1e-12)
    gold_idx = item["labels"].index(item["gold"])
    dec_lbl = item.get("decline_label")
    if dec_lbl and dec_lbl in item["labels"]:
        dec_idx = item["labels"].index(dec_lbl)
        d = aa_decline_aware_score(probs, gold_idx, decline_index=dec_idx)
        return {"correct": d["correct"], "p": d["p_top_real"], "score": d["score"], "declined": d["declined"]}
    top_idx = int(np.argmax(probs))
    return {
        "correct": int(top_idx == gold_idx),
        "p": float(probs[top_idx]),
        "score": aa_top_option_score(probs, gold_idx),
        "declined": False,
    }


def assign_split(item_id: str, salt: str = "aa_phase0_v1") -> str:
    """Deterministic 50/50 dev vs. report-only split assignment."""
    h = hashlib.sha256(f"{salt}:{item_id}".encode("utf-8")).digest()[0]
    return "dev" if (h % 2 == 0) else "report"


def summarize(items: list[dict], results: dict[str, dict]) -> dict:
    by_comp: dict[str, list] = {}
    for it in items:
        by_comp.setdefault(it["component"], []).append((it, item_score(it, results[it["id"]])))
    out: dict[str, Any] = {"components": {}}
    for comp, rows in by_comp.items():
        sc = [s for _i, s in rows]
        cats: dict[str, list] = {}
        for it, s in rows:
            cats.setdefault(it["category"], []).append(s)
        out["components"][comp] = {
            "n": len(sc),
            "failed": sum(1 for it, _ in rows if not results[it["id"]].get("ok")),
            "decision_score": round(float(np.mean([s["score"] for s in sc])), 3),
            "accuracy": round(float(np.mean([s["correct"] for s in sc])), 5),
            "mean_top_p": round(float(np.mean([s["p"] for s in sc])), 5),
            "decline_rate": round(float(np.mean([s["declined"] for s in sc])), 5),
            "by_category": {k: {"n": len(v), "decision_score": round(float(np.mean([s["score"] for s in v])), 3),
                                "accuracy": round(float(np.mean([s["correct"] for s in v])), 5)}
                            for k, v in sorted(cats.items())},
        }
    have = {c: v["decision_score"] for c, v in out["components"].items()}
    w = sum(WEIGHTS[c] for c in have)
    out["public_proxy_weighted"] = round(sum(WEIGHTS[c] * s for c, s in have.items()) / w, 3) if w else None
    out["public_weight_covered"] = round(w, 2)
    out["note"] = ("Proxy over AA's public-derived components only (renormalized weights). Not the AA Decision "
                   "Index: Paperclip 30% + Omniscience 15% are private, Symmetry 15% forms unpublished; prompts "
                   "and option shuffles approximated.")
    return out


def contamination_check(items: list[dict], train_paths: list[Path]) -> dict:
    """Normalized-state overlap between AA proxy items and our training data (same rule as filter_contaminated)."""
    def norm(s: Any) -> str:
        txt = s if isinstance(s, str) else json.dumps(s)
        if "User:" in txt and W2C_SYSTEM in txt:
            txt = txt.split("User:", 1)[1]
        return " ".join(txt.lower().split())

    eval_states = {norm(it["state"]) for it in items if len(norm(it["state"])) >= 25}
    eval_pref = {s[:120] for s in eval_states if len(s) >= 80}
    hits = 0
    total = 0
    for p in train_paths:
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            rec = json.loads(line)
            if "forms" in rec:
                exs = rec["forms"]
            elif "a" in rec:
                exs = [rec.get("a"), rec.get("b")]
            else:
                exs = [rec]
            for ex in exs:
                if not ex:
                    continue
                total += 1
                s = norm(ex.get("state", ""))
                if (len(s) >= 25 and s in eval_states) or (len(s) >= 80 and s[:120] in eval_pref):
                    hits += 1
    return {"train_examples_checked": total, "overlapping_train_examples": hits}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("aa_cache"))
    ap.add_argument("--components", default="when2call,onet,hle")
    ap.add_argument("--model", default="")
    ap.add_argument("--limit", type=int, default=0, help="per component, for smoke tests")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=("all", "dev", "report"), default="all",
                    help="Frozen 50/50 split filter: dev (selection/calibration) vs report (held-out)")
    ap.add_argument("--train-jsonl", nargs="*", type=Path, default=[])
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    comps = [c.strip() for c in args.components.split(",") if c.strip()]
    items: list[dict] = []
    built: dict[str, Any] = {}
    for c in comps:
        try:
            got = {"when2call": lambda: build_when2call(args.cache_dir, args.seed),
                   "onet": lambda: build_onet(args.cache_dir),
                   "hle": lambda: build_hle(args.cache_dir, token, args.seed)}[c]()
        except Exception as e:  # noqa: BLE001
            built[c] = f"skipped: {type(e).__name__}: {e}"
            print(f"[aa] {c}: {built[c]}", flush=True)
            continue
        if args.split != "all":
            got = [it for it in got if assign_split(it["id"]) == args.split]
        if args.limit:
            got = got[: args.limit]
        built[c] = len(got)
        print(f"[aa] {c} ({args.split}): {len(got)} items", flush=True)
        items.extend(got)

    args.out.mkdir(parents=True, exist_ok=True)
    res_path = args.out / "results.jsonl"
    results: dict[str, dict] = {}
    if res_path.exists():  # resume
        for line in res_path.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("ok"):
                results[r["id"]] = r
    todo = [it for it in items if it["id"] not in results]
    print(f"[aa] {len(todo)} to run ({len(results)} cached)", flush=True)
    t0 = time.time()
    with res_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.concurrency) as pool:
        for i, r in enumerate(pool.map(lambda it: ask(args.endpoint, it, args.model), todo), 1):
            results[r["id"]] = r
            fh.write(json.dumps(r) + "\n")
            if i % 200 == 0 or i == len(todo):
                fh.flush()
                print(f"[aa] {i}/{len(todo)} ({i / max(time.time() - t0, 1e-9):.2f}/s)", flush=True)

    summary = summarize(items, results)
    summary["built"] = built
    summary["seed"] = args.seed
    if args.train_jsonl:
        summary["contamination"] = contamination_check(items, args.train_jsonl)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
