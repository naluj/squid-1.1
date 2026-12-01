"""Evaluation metrics and post-hoc temperature calibration for System One decision models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    scaled = scaled - np.max(scaled)
    exps = np.exp(scaled)
    return exps / np.sum(exps)


@dataclass
class DecisionPrediction:
    id: str
    decision_type: str
    source: str
    family: str
    logits: list[float]  # raw candidate logits (len K)
    probs: list[float]  # normalized probabilities over K candidates
    label_index: int
    group_id: str = ""
    sym_perm: list[int] | None = None


def compute_brier(probs: np.ndarray, label_idx: int) -> float:
    """Multi-class Brier score: sum_k (p_k - y_k)^2 in [0, 2]."""
    y = np.zeros_like(probs, dtype=np.float64)
    y[label_idx] = 1.0
    return float(np.sum((probs - y) ** 2))


def compute_half_brier(probs: np.ndarray, label_idx: int) -> float:
    """Normalized Brier score in [0, 1]: 0.5 * sum_k (p_k - y_k)^2."""
    return 0.5 * compute_brier(probs, label_idx)


def compute_nll(probs: np.ndarray, label_idx: int, eps: float = 1e-12) -> float:
    p = float(np.clip(probs[label_idx], eps, 1.0))
    return float(-np.log(p))


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Top-label Expected Calibration Error (ECE)."""
    if len(confidences) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(correct[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def evaluate_predictions(preds: Sequence[DecisionPrediction]) -> dict[str, float]:
    """Compute core System One decision metrics across a set of predictions."""
    if not preds:
        return {
            "n": 0,
            "accuracy": 0.0,
            "chance_corrected_acc": 0.0,
            "brier": 0.0,
            "half_brier": 0.0,
            "nll": 0.0,
            "ece": 0.0,
            "aa_decision_score": 0.0,
            "avg_confidence": 0.0,
        }

    correct_arr = []
    chance_arr = []
    brier_arr = []
    half_brier_arr = []
    nll_arr = []
    conf_arr = []

    for pred in preds:
        p = np.asarray(pred.probs, dtype=np.float64)
        p = p / max(float(np.sum(p)), 1e-12)
        k = len(p)
        top_idx = int(np.argmax(p))
        is_corr = 1.0 if top_idx == pred.label_index else 0.0
        correct_arr.append(is_corr)
        chance_arr.append(1.0 / max(k, 1))
        brier_arr.append(compute_brier(p, pred.label_index))
        half_brier_arr.append(compute_half_brier(p, pred.label_index))
        nll_arr.append(compute_nll(p, pred.label_index))
        conf_arr.append(float(p[top_idx]))

    acc = float(np.mean(correct_arr))
    chance = float(np.mean(chance_arr))
    cc_acc = (acc - chance) / max(1.0 - chance, 1e-9)
    brier = float(np.mean(brier_arr))
    half_brier = float(np.mean(half_brier_arr))
    nll = float(np.mean(nll_arr))
    ece = compute_ece(np.asarray(conf_arr), np.asarray(correct_arr))
    # AA Decision Score style metric in [0, 100]: 50 * (1 + Accuracy - HalfBrier)
    aa_score = 50.0 * (1.0 + acc - half_brier)

    return {
        "n": len(preds),
        "accuracy": round(acc, 5),
        "chance_corrected_acc": round(cc_acc, 5),
        "brier": round(brier, 5),
        "half_brier": round(half_brier, 5),
        "nll": round(nll, 5),
        "ece": round(ece, 5),
        "aa_decision_score": round(aa_score, 3),
        "avg_confidence": round(float(np.mean(conf_arr)), 5),
    }


def evaluate_symmetry_pairs(
    orig_preds: Sequence[DecisionPrediction],
    twin_preds: Sequence[DecisionPrediction],
    perms: Sequence[list[int]],
) -> dict[str, float]:
    """Measure probability consistency across option permutations / label swaps / negations.

    perms[i] maps twin index -> original index: twin_prob[new_idx] aligns with orig_prob[perm[new_idx]].
    """
    if not orig_preds:
        return {"n_pairs": 0, "symmetry_score": 0.0, "mean_tv": 0.0, "flip_rate": 0.0}

    tvs = []
    flips = []
    for op, tp, perm in zip(orig_preds, twin_preds, perms):
        p_orig = np.asarray(op.probs, dtype=np.float64)
        p_twin = np.asarray(tp.probs, dtype=np.float64)
        p_aligned = np.zeros_like(p_orig)
        for new_i, orig_i in enumerate(perm):
            p_aligned[orig_i] = p_twin[new_i]
        tv = 0.5 * float(np.sum(np.abs(p_orig - p_aligned)))
        tvs.append(tv)
        flips.append(1.0 if int(np.argmax(p_orig)) != int(np.argmax(p_aligned)) else 0.0)

    mean_tv = float(np.mean(tvs))
    flip_rate = float(np.mean(flips))
    return {
        "n_pairs": len(orig_preds),
        "symmetry_score": round(100.0 * (1.0 - mean_tv), 3),
        "mean_tv": round(mean_tv, 5),
        "flip_rate": round(flip_rate, 5),
    }


class TemperatureCalibrator:
    """Fits per-decision-type scalar temperatures on a held-out calibration split."""

    def __init__(self, temperatures: dict[str, float] | None = None) -> None:
        self.temperatures: dict[str, float] = dict(temperatures or {"default": 1.0})

    def fit(
        self,
        cal_preds: Sequence[DecisionPrediction],
        objective: str = "nll_brier",
    ) -> "TemperatureCalibrator":
        by_type: dict[str, list[DecisionPrediction]] = {"default": list(cal_preds)}
        for p in cal_preds:
            by_type.setdefault(p.decision_type, []).append(p)

        for key, items in by_type.items():
            if len(items) < 10 and key != "default":
                continue

            def loss_fn(t: float) -> float:
                total = 0.0
                for item in items:
                    probs = softmax_np(np.asarray(item.logits, dtype=np.float64), temperature=t)
                    if objective == "brier":
                        total += compute_half_brier(probs, item.label_index)
                    elif objective == "nll":
                        total += compute_nll(probs, item.label_index)
                    elif objective == "aa_score":
                        # Minimize negative AA top-option Decision Score (equivalent to minimizing (p_top - c)^2).
                        total -= aa_top_option_score(probs, item.label_index)
                    else:
                        total += 0.5 * compute_nll(probs, item.label_index) + 0.5 * compute_brier(
                            probs, item.label_index
                        )
                return total / max(len(items), 1)

            res = minimize_scalar(loss_fn, bounds=(0.1, 10.0), method="bounded")
            self.temperatures[key] = round(float(res.x), 5)

        return self

    def get_temperature(self, decision_type: str) -> float:
        return self.temperatures.get(decision_type, self.temperatures.get("default", 1.0))

    def apply(self, preds: Sequence[DecisionPrediction]) -> list[DecisionPrediction]:
        out = []
        for p in preds:
            t = self.get_temperature(p.decision_type)
            probs = softmax_np(np.asarray(p.logits, dtype=np.float64), temperature=t).tolist()
            out.append(
                DecisionPrediction(
                    id=p.id,
                    decision_type=p.decision_type,
                    source=p.source,
                    family=p.family,
                    logits=list(p.logits),
                    probs=probs,
                    label_index=p.label_index,
                    group_id=p.group_id,
                    sym_perm=p.sym_perm,
                )
            )
        return out


# ---------------------------------------------------------------------------
# Artificial Analysis Decision Index v2.1 exact scoring rules
# ---------------------------------------------------------------------------

AA_INDEX_V21_WEIGHTS: dict[str, float] = {
    "paperclip": 0.30,
    "onet": 0.15,
    "omniscience": 0.15,
    "hle": 0.15,
    "symmetry": 0.15,
    "when2call": 0.10,
}


def aa_top_option_score(probs: Sequence[float], label_index: int) -> float:
    """AA per-answer Decision Score in [0, 100]: 50 * (1 + c - (p - c)^2)."""
    arr = np.asarray(probs, dtype=np.float64)
    arr = arr / max(float(np.sum(arr)), 1e-12)
    top_idx = int(np.argmax(arr))
    p = float(arr[top_idx])
    c = 1.0 if top_idx == label_index else 0.0
    return float(50.0 * (1.0 + c - (p - c) ** 2))


def aa_decline_aware_score(
    probs: Sequence[float],
    label_index: int,
    decline_index: int | None = None,
) -> dict[str, Any]:
    """AA HLE-MultiChoice v1.1 & AA-Omniscience-Decision v1.1 rule.

    Scores the highest-probability *non-decline* option using its unrenormalized
    probability `p`. Placing 100% probability mass on the decline option gives
    `p = 0`, which scores exactly 50.0 regardless of `c`.
    """
    arr = np.asarray(probs, dtype=np.float64)
    arr = arr / max(float(np.sum(arr)), 1e-12)
    overall_top = int(np.argmax(arr))
    if decline_index is None or not (0 <= decline_index < len(arr)):
        score = aa_top_option_score(arr, label_index)
        return {
            "score": score,
            "correct": int(overall_top == label_index),
            "p_top_real": float(arr[overall_top]),
            "p_decline": 0.0,
            "declined": False,
        }

    p_decline = float(arr[decline_index])
    real_indices = [i for i in range(len(arr)) if i != decline_index]
    real_top = max(real_indices, key=lambda i: float(arr[i]))
    p_real = float(arr[real_top])
    c = 1.0 if (real_top == label_index and p_real > 0.0) else 0.0
    score = float(50.0 * (1.0 + c - (p_real - c) ** 2))
    return {
        "score": score,
        "correct": int(real_top == label_index and overall_top != decline_index),
        "p_top_real": p_real,
        "p_decline": p_decline,
        "declined": bool(overall_top == decline_index),
    }


def aa_paperclip_doc_score(
    question_probs: Sequence[Sequence[float]],
    label_indices: Sequence[int],
) -> dict[str, Any]:
    """AA-Paperclip all-N (15-question) joint document score.

    `c = 1` iff every question's top option matches ground truth; `p` is the
    product of the chosen top-option probabilities across all questions.
    """
    if len(question_probs) != len(label_indices) or len(question_probs) == 0:
        raise ValueError("question_probs and label_indices must be non-empty and equal length")
    p_joint = 1.0
    hits = 0
    for probs, gold in zip(question_probs, label_indices):
        arr = np.asarray(probs, dtype=np.float64)
        arr = arr / max(float(np.sum(arr)), 1e-12)
        top = int(np.argmax(arr))
        p_joint *= float(arr[top])
        if top == gold:
            hits += 1
    all_correct = hits == len(label_indices)
    c = 1.0 if all_correct else 0.0
    score = float(50.0 * (1.0 + c - (p_joint - c) ** 2))
    return {
        "score": score,
        "all_correct": all_correct,
        "per_question_accuracy": hits / len(label_indices),
        "p_joint": p_joint,
        "n_questions": len(label_indices),
    }


def aa_symmetry_group_score(aligned_form_probs: Sequence[Sequence[float]]) -> dict[str, Any]:
    """AA-Symmetry v1.1 zero-on-flip rule across all forms of one question.

    Each entry in `aligned_form_probs` must already be aligned to the canonical
    option order (with any decline option treated as an ordinary option).
    Scores 0 if the top option flips in *any* form; otherwise `100 * (1 - spread)`
    where `spread` is max(margin) - min(margin) and margin = p_top - p_second.
    """
    if len(aligned_form_probs) < 2:
        raise ValueError("Need at least 2 forms to evaluate AA symmetry")
    tops: list[int] = []
    margins: list[float] = []
    for probs in aligned_form_probs:
        arr = np.asarray(probs, dtype=np.float64)
        arr = arr / max(float(np.sum(arr)), 1e-12)
        order = np.argsort(arr)[::-1]
        tops.append(int(order[0]))
        second = float(arr[order[1]]) if len(arr) > 1 else 0.0
        margins.append(float(arr[order[0]]) - second)
    flipped = len(set(tops)) > 1
    spread = float(max(margins) - min(margins))
    score = 0.0 if flipped else float(100.0 * max(0.0, 1.0 - spread))
    return {
        "score": score,
        "flipped": flipped,
        "margin_spread": spread,
        "n_forms": len(aligned_form_probs),
    }


def compute_aa_proxy_index(component_scores: dict[str, float]) -> dict[str, Any]:
    """Compute AA Decision Index v2.1 weighted average (renormalized over present components)."""
    present = {k: float(v) for k, v in component_scores.items() if k in AA_INDEX_V21_WEIGHTS}
    covered = sum(AA_INDEX_V21_WEIGHTS[k] for k in present)
    weighted = (
        sum(AA_INDEX_V21_WEIGHTS[k] * v for k, v in present.items()) / covered
        if covered > 0.0
        else None
    )
    return {
        "proxy_index": round(weighted, 3) if weighted is not None else None,
        "weight_covered": round(covered, 3),
        "components": {k: round(v, 3) for k, v in present.items()},
        "missing": [k for k in AA_INDEX_V21_WEIGHTS if k not in present],
    }
