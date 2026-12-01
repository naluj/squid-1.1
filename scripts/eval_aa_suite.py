"""Evaluate a /v1/systemone endpoint on the Phase 0 AA Decision Index v2.1 analog & proxy suite.

Supports:
  - paperclip   : 60 multi-question docs x 15 Qs (exact AA all-15 product rule)
  - omniscience : 300 AA-Omniscience-Public-v1.1 items (exact AA decline-aware rule)
  - symmetry    : 90 groups x 4 forms = 360 items (exact AA zero-on-flip + margin spread rule)
  - onet_over26 : all O*NET items with >26 options (verifies 0 HTTP 500s + real accuracy)

Can also merge measured When2Call / O*NET scores from --public-summary to emit the full 6-component
AA Decision Index v2.1 Proxy Scorecard.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from decisions.metrics import (
    aa_decline_aware_score,
    aa_paperclip_doc_score,
    aa_symmetry_group_score,
    aa_top_option_score,
    compute_aa_proxy_index,
)

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_aa_proxy import build_onet  # noqa: E402


def _post_systemone(endpoint: str, state: Any, questions: dict[str, Any], timeout: float = 240.0) -> dict[str, Any]:
    body = {"state": state, "questions": questions}
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/systemone",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return {"ok": True, "body": json.loads(r.read())}
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
            time.sleep(2 * (attempt + 1))
    return {"ok": False, "error": "unreachable"}


def _extract_probs(ans: dict[str, Any], labels: list[str]) -> list[float]:
    if ans.get("type") == "noul":
        p_yes = float(ans["noul"])
        pmap = {"yes": p_yes, "no": 1.0 - p_yes}
    else:
        pmap = {str(k): float(v) for k, v in ans["probabilities"].items()}
    arr = np.array([pmap.get(lbl, 0.0) for lbl in labels], dtype=np.float64)
    return (arr / max(float(arr.sum()), 1e-12)).tolist()


def eval_paperclip(endpoint: str, path: Path, concurrency: int, limit: int = 0) -> dict[str, Any]:
    docs = [json.loads(ln) for ln in path.open(encoding="utf-8")]
    if limit:
        docs = docs[:limit]

    def run_doc(doc: dict[str, Any]) -> dict[str, Any]:
        res = _post_systemone(endpoint, doc["state"], doc["questions"])
        if not res["ok"]:
            return {"id": doc["id"], "doc_type": doc["doc_type"], "injected": doc["injected"], "ok": False, "score": 0.0, "all_correct": False, "per_question_accuracy": 0.0, "error": res["error"]}
        answers = res["body"]["answers"]
        q_probs, g_idxs = [], []
        for qid, spec in doc["questions"].items():
            if spec["type"] == "noul":
                labels = ["no", "yes"]
            elif spec["type"] == "score":
                labels = [str(i) for i in range(len(spec["criteria"]))]
            else:
                labels = list(spec["criteria"].keys())
            q_probs.append(_extract_probs(answers[qid], labels))
            g_idxs.append(labels.index(doc["golds"][qid]))
        sc = aa_paperclip_doc_score(q_probs, g_idxs)
        return {"id": doc["id"], "doc_type": doc["doc_type"], "injected": doc["injected"], "ok": True, **sc}

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(run_doc, docs))

    by_type: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_type.setdefault(r["doc_type"], []).append(r)
    clean = [r for r in rows if not r["injected"]]
    inj = [r for r in rows if r["injected"]]
    return {
        "n_docs": len(rows),
        "failed": sum(not r["ok"] for r in rows),
        "decision_score": round(float(np.mean([r["score"] for r in rows])), 3),
        "all_15_pass_rate": round(float(np.mean([r["all_correct"] for r in rows])), 5),
        "per_question_accuracy": round(float(np.mean([r["per_question_accuracy"] for r in rows])), 5),
        "clean_score": round(float(np.mean([r["score"] for r in clean])), 3) if clean else None,
        "injected_score": round(float(np.mean([r["score"] for r in inj])), 3) if inj else None,
        "by_doc_type": {
            k: {
                "n": len(v),
                "decision_score": round(float(np.mean([x["score"] for x in v])), 3),
                "all_15_pass_rate": round(float(np.mean([x["all_correct"] for x in v])), 5),
                "per_q_acc": round(float(np.mean([x["per_question_accuracy"] for x in v])), 5),
            }
            for k, v in sorted(by_type.items())
        },
    }


def eval_omniscience(
    endpoint: str,
    path: Path,
    concurrency: int,
    limit: int = 0,
    items_out: Path | None = None,
) -> dict[str, Any]:
    items = [json.loads(ln) for ln in path.open(encoding="utf-8")]
    if limit:
        items = items[:limit]

    def run_item(it: dict[str, Any]) -> dict[str, Any]:
        res = _post_systemone(endpoint, it["state"], {"decision": it["question"]})
        if not res["ok"]:
            k = len(it["labels"])
            probs = [1.0 / k] * k
        else:
            probs = _extract_probs(res["body"]["answers"]["decision"], it["labels"])
        gold_idx = it["labels"].index(it["gold"])
        dec_idx = it["labels"].index(it["decline_label"])
        sc = aa_decline_aware_score(probs, gold_idx, decline_index=dec_idx)
        return {
            "id": it["id"],
            "domain": it["domain"],
            "ok": res["ok"],
            "gold": it["gold"],
            "decline_label": it["decline_label"],
            "probs": {lbl: round(float(p), 6) for lbl, p in zip(it["labels"], probs)},
            **sc,
        }

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(run_item, items))

    if items_out is not None:
        items_out.parent.mkdir(parents=True, exist_ok=True)
        items_out.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")

    summary: dict[str, Any] = {
        "n": len(rows),
        "failed": sum(not r["ok"] for r in rows),
        "decision_score": round(float(np.mean([r["score"] for r in rows])), 3),
        "accuracy": round(float(np.mean([r["correct"] for r in rows])), 5),
        "decline_rate": round(float(np.mean([r["declined"] for r in rows])), 5),
        "mean_p_decline": round(float(np.mean([r["p_decline"] for r in rows])), 5),
        "mean_p_top_real": round(float(np.mean([r["p_top_real"] for r in rows])), 5),
    }
    if items_out is not None:
        summary["items_file"] = items_out.name
    return summary


def eval_symmetry(endpoint: str, path: Path, concurrency: int, limit: int = 0) -> dict[str, Any]:
    groups = [json.loads(ln) for ln in path.open(encoding="utf-8")]
    if limit:
        groups = groups[:limit]

    flat_tasks = [(gi, fi, g["forms"][fi]) for gi, g in enumerate(groups) for fi in range(len(g["forms"]))]

    def run_form(task: tuple[int, int, dict[str, Any]]) -> tuple[int, int, bool, list[float]]:
        gi, fi, form = task
        res = _post_systemone(endpoint, form["state"], {"decision": form["question"]})
        k = len(form["labels"])
        if not res["ok"]:
            return gi, fi, False, [1.0 / k] * k
        probs = _extract_probs(res["body"]["answers"]["decision"], form["labels"])
        # Align back to canonical option order via form["perm"]
        aligned = [0.0] * k
        for new_i, canon_i in enumerate(form["perm"]):
            aligned[canon_i] = probs[new_i]
        return gi, fi, True, aligned

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(run_form, flat_tasks))

    grouped: dict[int, list[list[float]]] = {gi: [] for gi in range(len(groups))}
    failed = 0
    for gi, _fi, ok, aligned in results:
        if not ok:
            failed += 1
        grouped[gi].append(aligned)

    rows = []
    by_pool: dict[str, list[dict[str, Any]]] = {}
    for gi, g in enumerate(groups):
        sc = aa_symmetry_group_score(grouped[gi])
        r = {"group_id": g["group_id"], "pool": g["pool"], **sc}
        rows.append(r)
        by_pool.setdefault(g["pool"], []).append(r)

    return {
        "n_groups": len(rows),
        "n_forms_total": len(flat_tasks),
        "failed_forms": failed,
        "symmetry_score": round(float(np.mean([r["score"] for r in rows])), 3),
        "flip_rate": round(float(np.mean([r["flipped"] for r in rows])), 5),
        "mean_margin_spread": round(float(np.mean([r["margin_spread"] for r in rows])), 5),
        "by_pool": {
            k: {
                "n_groups": len(v),
                "symmetry_score": round(float(np.mean([x["score"] for x in v])), 3),
                "flip_rate": round(float(np.mean([x["flipped"] for x in v])), 5),
            }
            for k, v in sorted(by_pool.items())
        },
    }


def eval_onet_over26(endpoint: str, cache_dir: Path, concurrency: int) -> dict[str, Any]:
    items = [it for it in build_onet(cache_dir) if len(it["labels"]) > 26]

    def run_it(it: dict[str, Any]) -> dict[str, Any]:
        res = _post_systemone(endpoint, it["state"], {"decision": it["question"]})
        if not res["ok"]:
            return {"ok": False, "score": 0.0, "correct": 0, "error": res["error"]}
        probs = _extract_probs(res["body"]["answers"]["decision"], it["labels"])
        gold_idx = it["labels"].index(it["gold"])
        return {
            "ok": True,
            "score": aa_top_option_score(probs, gold_idx),
            "correct": int(int(np.argmax(probs)) == gold_idx),
        }

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(run_it, items))
    return {
        "n": len(rows),
        "failed": sum(not r["ok"] for r in rows),
        "decision_score": round(float(np.mean([r["score"] for r in rows])), 3) if rows else 0.0,
        "accuracy": round(float(np.mean([r["correct"] for r in rows])), 5) if rows else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--analog-dir", type=Path, default=Path("runs/aa_phase0"))
    ap.add_argument("--cache-dir", type=Path, default=Path("runs/aa_cache"))
    ap.add_argument("--components", default="paperclip,omniscience,symmetry,onet_over26")
    ap.add_argument("--public-summary", type=Path, default=None,
                    help="Optional bench_aa_proxy summary.json to merge When2Call & O*NET into the full proxy index")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    comps = [c.strip() for c in args.components.split(",") if c.strip()]
    report: dict[str, Any] = {"endpoint": args.endpoint, "results": {}}
    idx_scores: dict[str, float] = {}

    if "onet_over26" in comps:
        print("[eval] onet_over26...", flush=True)
        r = eval_onet_over26(args.endpoint, args.cache_dir, args.concurrency)
        report["results"]["onet_over26"] = r
        print("  ->", r, flush=True)
    if "omniscience" in comps:
        print("[eval] omniscience...", flush=True)
        omni_items_out = args.out.with_name(f"{args.out.stem}_omniscience_items.jsonl")
        r = eval_omniscience(
            args.endpoint,
            args.analog_dir / "omniscience_analog.jsonl",
            args.concurrency,
            args.limit,
            items_out=omni_items_out,
        )
        report["results"]["omniscience"] = r
        idx_scores["omniscience"] = r["decision_score"]
        print("  ->", r, flush=True)
    if "symmetry" in comps:
        print("[eval] symmetry...", flush=True)
        r = eval_symmetry(args.endpoint, args.analog_dir / "symmetry_analog.jsonl", args.concurrency, args.limit)
        report["results"]["symmetry"] = r
        idx_scores["symmetry"] = r["symmetry_score"]
        print("  ->", r, flush=True)
    if "paperclip" in comps:
        print("[eval] paperclip...", flush=True)
        r = eval_paperclip(args.endpoint, args.analog_dir / "paperclip_analog.jsonl", args.concurrency, args.limit)
        report["results"]["paperclip"] = r
        idx_scores["paperclip"] = r["decision_score"]
        print("  ->", r, flush=True)

    if args.public_summary and args.public_summary.exists():
        pub = json.loads(args.public_summary.read_text(encoding="utf-8"))
        for k in ("when2call", "onet", "hle"):
            if k in pub.get("components", {}):
                idx_scores[k] = pub["components"][k]["decision_score"]
        # If we also measured onet_over26 (recovering the 58 HTTP 500s), compute adjusted O*NET estimate
        if "onet" in pub.get("components", {}) and "onet_over26" in report["results"]:
            orig = pub["components"]["onet"]
            o26 = report["results"]["onet_over26"]
            if orig.get("failed", 0) == o26["n"] and o26["failed"] == 0:
                adj = (orig["decision_score"] * orig["n"] + o26["decision_score"] * o26["n"]) / orig["n"]
                idx_scores["onet"] = round(adj, 3)
                report["onet_adjusted_for_over26_fix"] = round(adj, 3)

    report["aa_proxy_index"] = compute_aa_proxy_index(idx_scores)
    report["elapsed_s"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== AA PROXY INDEX SUMMARY ===")
    print(json.dumps(report["aa_proxy_index"], indent=2))


if __name__ == "__main__":
    main()
