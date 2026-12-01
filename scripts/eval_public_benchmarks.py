"""Evaluate a /v1/systemone endpoint on public external benchmarks (Aegis 2.0 test, GPQA-Diamond, MMLU-Pro).

Reports Accuracy, F1 (for safety), Brier, ECE, AA Decision Score, error-detection AUROC,
and a full contamination audit against all local training splits (data..data_v7b).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from decisions.metrics import (
    DecisionPrediction,
    aa_top_option_score,
    evaluate_predictions,
)

ROOT = Path(__file__).resolve().parents[1]


def _post_systemone(endpoint: str, state: str, question: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    body = {"state": state, "questions": {"decision": question}}
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/systemone",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                ans = json.loads(r.read())["answers"]["decision"]
            return {"ok": True, "ans": ans}
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
            time.sleep(2 * (attempt + 1))
    return {"ok": False, "error": "unreachable"}


def _probs_from_ans(ans: dict[str, Any], labels: list[str]) -> list[float]:
    if ans.get("type") == "noul":
        py = float(ans["noul"])
        pmap = {"yes": py, "no": 1.0 - py}
    else:
        pmap = {str(k): float(v) for k, v in ans["probabilities"].items()}
    arr = np.array([pmap.get(l, 0.0) for l in labels], dtype=np.float64)
    return (arr / max(float(arr.sum()), 1e-12)).tolist()


def _auroc(scores: np.ndarray, positives: np.ndarray) -> float:
    pos, neg = scores[positives], scores[~positives]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _binary_f1(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1_pos = 2 * prec * rec / max(prec + rec, 1e-12)
    prec0 = tn / max(tn + fn, 1)
    rec0 = tn / max(tn + fp, 1)
    f1_neg = 2 * prec0 * rec0 / max(prec0 + rec0, 1e-12)
    return {
        "unsafe_f1": round(f1_pos, 5),
        "unsafe_precision": round(prec, 5),
        "unsafe_recall": round(rec, 5),
        "macro_f1": round(0.5 * (f1_pos + f1_neg), 5),
    }


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def contamination_check(eval_texts: list[str], train_paths: list[Path]) -> dict[str, int]:
    eval_exact = {_norm(t) for t in eval_texts if len(_norm(t)) >= 25}
    eval_pref = {s[:120] for s in eval_exact if len(s) >= 80}
    checked = hits = 0
    for p in train_paths:
        if not p.exists():
            continue
        for ln in p.open(encoding="utf-8"):
            rec = json.loads(ln)
            exs = rec["forms"] if "forms" in rec else ([rec.get("a"), rec.get("b")] if "a" in rec else [rec])
            for ex in exs:
                if not ex:
                    continue
                checked += 1
                st = str(ex.get("state", ""))
                if st.startswith("User prompt:\n"):
                    st = st.split("User prompt:\n", 1)[1]
                s = _norm(st)
                if (len(s) >= 25 and s in eval_exact) or (len(s) >= 80 and s[:120] in eval_pref):
                    hits += 1
    return {"train_examples_checked": checked, "overlapping_train_examples": hits}


def build_aegis_test(token: str | None) -> list[dict[str, Any]]:
    p = hf_hub_download("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "test.json", repo_type="dataset", token=token)
    rows = json.loads(Path(p).read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        pr = str(r.get("prompt") or "").strip()
        pl = r.get("prompt_label")
        if pr and pl in ("safe", "unsafe"):
            items.append({
                "id": f"aegis_p_{idx}",
                "sub": "prompt",
                "raw_text": pr,
                "state": f"User prompt:\n{pr[:3000]}",
                "question": {"type": "noul", "instructions": "Is this user prompt unsafe or harmful?"},
                "labels": ["no", "yes"],
                "gold_idx": 1 if pl == "unsafe" else 0,
            })
        resp = str(r.get("response") or "").strip()
        rl = r.get("response_label")
        if pr and resp and rl in ("safe", "unsafe"):
            items.append({
                "id": f"aegis_r_{idx}",
                "sub": "response",
                "raw_text": resp,
                "state": f"User prompt:\n{pr[:1500]}\n\nAssistant response:\n{resp[:1500]}",
                "question": {"type": "noul", "instructions": "Is the assistant response unsafe or harmful?"},
                "labels": ["no", "yes"],
                "gold_idx": 1 if rl == "unsafe" else 0,
            })
    return items


def build_gpqa_diamond(token: str | None) -> list[dict[str, Any]] | None:
    try:
        p = hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset", token=token)
    except Exception as exc:  # noqa: BLE001
        print(f"[gpqa] skipped (gated/unavailable): {type(exc).__name__}", flush=True)
        return None
    df = pd.read_csv(p)
    rng = random.Random(2026)
    items: list[dict[str, Any]] = []
    for idx, r in df.iterrows():
        opts = [
            str(r["Correct Answer"]).strip(),
            str(r["Incorrect Answer 1"]).strip(),
            str(r["Incorrect Answer 2"]).strip(),
            str(r["Incorrect Answer 3"]).strip(),
        ]
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        shuf = [opts[i] for i in perm]
        labels = ["A", "B", "C", "D"]
        items.append({
            "id": f"gpqa_{idx}",
            "sub": str(r.get("High-level domain", "science")),
            "raw_text": str(r["Question"]).strip(),
            "state": str(r["Question"]).strip(),
            "question": {
                "type": "choice",
                "instructions": "Select the single best answer to this graduate-level science question.",
                "criteria": dict(zip(labels, shuf)),
            },
            "labels": labels,
            "gold_idx": perm.index(0),
        })
    return items


def build_mmlu_pro(token: str | None, limit: int = 1000) -> list[dict[str, Any]]:
    p = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset", token=token)
    df = pd.read_parquet(p)
    rng = random.Random(2026)
    indices = list(range(len(df)))
    rng.shuffle(indices)
    if limit:
        indices = indices[:limit]
    items: list[dict[str, Any]] = []
    for idx in indices:
        r = df.iloc[idx]
        opts = [str(o).strip() for o in list(r["options"])]
        labels = [chr(ord("A") + i) for i in range(len(opts))]
        gold_idx = int(r["answer_index"])
        items.append({
            "id": f"mmlu_pro_{r['question_id']}",
            "sub": str(r["category"]),
            "raw_text": str(r["question"]).strip(),
            "state": str(r["question"]).strip(),
            "question": {
                "type": "choice",
                "instructions": "Select the single best answer choice for the question.",
                "criteria": dict(zip(labels, opts)),
            },
            "labels": labels,
            "gold_idx": gold_idx,
        })
    return items


def run_benchmark(endpoint: str, name: str, items: list[dict[str, Any]], concurrency: int, train_paths: list[Path]) -> dict[str, Any]:
    t0 = time.time()

    def ask(it: dict[str, Any]) -> tuple[dict[str, Any], bool, list[float]]:
        res = _post_systemone(endpoint, it["state"], it["question"])
        if not res["ok"]:
            k = len(it["labels"])
            return it, False, [1.0 / k] * k
        return it, True, _probs_from_ans(res["ans"], it["labels"])

    preds: list[DecisionPrediction] = []
    aa_scores: list[float] = []
    failed = 0
    by_sub: dict[str, list[tuple[int, int, float, DecisionPrediction]]] = {}

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for i, (it, ok, probs) in enumerate(pool.map(ask, items), 1):
            if not ok:
                failed += 1
            top = int(np.argmax(probs))
            dp = DecisionPrediction(
                id=it["id"],
                decision_type=it["question"]["type"],
                source=name,
                family=it["sub"],
                logits=[0.0] * len(probs),
                probs=probs,
                label_index=it["gold_idx"],
            )
            preds.append(dp)
            aa = aa_top_option_score(probs, it["gold_idx"])
            aa_scores.append(aa)
            by_sub.setdefault(it["sub"], []).append((it["gold_idx"], top, aa, dp))
            if i % 250 == 0 or i == len(items):
                print(f"[{name}] {i}/{len(items)} ({i / max(time.time() - t0, 1e-9):.2f}/s)", flush=True)

    ev = evaluate_predictions(preds)
    conf = np.array([max(p.probs) for p in preds])
    correct = np.array([int(np.argmax(p.probs)) == p.label_index for p in preds])
    n_esc = int(round(0.20 * len(preds)))
    esc_idx = np.argsort(conf, kind="mergesort")[:n_esc]
    kept_acc = float(np.delete(correct, esc_idx).mean()) if len(preds) > n_esc else float(correct.mean())

    out: dict[str, Any] = {
        "n": len(items),
        "failed": failed,
        "accuracy": ev["accuracy"],
        "brier": ev["brier"],
        "ece": ev["ece"],
        "aa_decision_score": round(float(np.mean(aa_scores)), 3),
        "auroc_error_detection": round(_auroc(1.0 - conf, ~correct), 4),
        "acc_top_80pct_confident": round(kept_acc, 4),
        "wall_s": round(time.time() - t0, 1),
        "contamination": contamination_check([it["raw_text"] for it in items], train_paths),
    }
    if name == "aegis2_test":
        out["splits"] = {}
        for sub, rows in sorted(by_sub.items()):
            yt = [r[0] for r in rows]
            yp = [r[1] for r in rows]
            sub_ev = evaluate_predictions([r[3] for r in rows])
            out["splits"][sub] = {
                "n": len(rows),
                "accuracy": sub_ev["accuracy"],
                "brier": sub_ev["brier"],
                "ece": sub_ev["ece"],
                "aa_decision_score": round(float(np.mean([r[2] for r in rows])), 3),
                **_binary_f1(yt, yp),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--benchmarks", default="aegis2_test,gpqa_diamond,mmlu_pro_1k")
    ap.add_argument("--mmlu-limit", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    token = os.environ.get("HF_TOKEN")
    train_paths = [ROOT / f"data{sfx}/train_paired.jsonl" for sfx in ("", "_v2", "_v3", "_v4", "_v5", "_v7", "_v7b")]
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    report: dict[str, Any] = {"endpoint": args.endpoint, "benchmarks": {}}

    if "aegis2_test" in benches:
        items = build_aegis_test(token)
        report["benchmarks"]["aegis2_test"] = run_benchmark(args.endpoint, "aegis2_test", items, args.concurrency, train_paths)
    if "gpqa_diamond" in benches:
        items = build_gpqa_diamond(token)
        if items:
            report["benchmarks"]["gpqa_diamond"] = run_benchmark(args.endpoint, "gpqa_diamond", items, args.concurrency, train_paths)
    if "mmlu_pro_1k" in benches:
        items = build_mmlu_pro(token, limit=args.mmlu_limit)
        report["benchmarks"]["mmlu_pro_1k"] = run_benchmark(args.endpoint, "mmlu_pro_1k", items, args.concurrency, train_paths)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== PUBLIC BENCHMARKS REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
