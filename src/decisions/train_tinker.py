"""Tinker-based System One decision evaluator & calibrated LoRA trainer for Inkling-2-Mini.

Uses 2D candidate-token target tensors on thinkingmachines/Inkling-2-Mini:peft:65536:free ($0.00/token):
- Batched exact candidate-logprob evaluation via TrainingClient.forward() (zero top-K truncation!)
- Custom differentiable loss via TrainingClient.forward_backward_custom():
    Candidate-Normalized Cross-Entropy + Proper Brier Score + Vocab-Mass Anchor + Symmetry JS Loss
- Per-decision-type post-hoc Temperature Calibration fitted strictly on held-out calibration.jsonl
- Saves best LoRA checkpoints on Tinker (and optionally downloads archive locally).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv

from decisions.datasets import read_jsonl
from decisions.loss import ordinal_cdf_loss, symmetry_group_loss, symmetry_js_loss
from decisions.metrics import (
    DecisionPrediction,
    TemperatureCalibrator,
    evaluate_predictions,
    evaluate_symmetry_pairs,
    softmax_np,
)
from decisions.schema import (
    EXTENDED_OPTION_LABELS,
    OPTION_LETTERS,
    SYSTEM_DECISION_INSTRUCTION,
    DecisionExample,
    format_decision_user_prompt,
)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
ASSISTANT_OPEN_TOKENS = (200001, 200004)  # <|message_model|><|content_text|>


def build_inkling_prompt_tokens(
    renderer: Any,
    ex: DecisionExample,
    max_seq_len: int | None = 32768,
    model_name: str = "",
    tokenizer: Any | None = None,
) -> list[int]:
    from tinker_cookbook.renderers import Message

    user_text = f"{SYSTEM_DECISION_INSTRUCTION}\n\n{format_decision_user_prompt(ex)}"
    is_inkling = (not model_name) or ("inkling" in model_name.lower())
    if is_inkling:
        prompt = renderer.build_generation_prompt([Message(role="user", content=user_text)], effort=0.0)
        ids = list(prompt.to_ints()) + list(ASSISTANT_OPEN_TOKENS)
    else:
        prompt = renderer.build_generation_prompt([Message(role="user", content=user_text)])
        ids = list(prompt.to_ints())
        tok = tokenizer or getattr(renderer, "tokenizer", None)
        if tok is not None:
            tail = tok.decode(ids[-8:])
            if "<think>" in tail and "</think>" not in tail:
                ids = ids + list(tok.encode("</think>\n\n", add_special_tokens=False))
    if max_seq_len is not None and len(ids) > max_seq_len:
        # Middle-out truncation: preserve both the leading system/guide context and the trailing question/options.
        head_keep = max_seq_len // 2
        tail_keep = max_seq_len - head_keep
        ids = ids[:head_keep] + ids[-tail_keep:]
    return ids


def target_distribution(ex: DecisionExample) -> list[float]:
    """Normalized soft targets, or one-hot on label_index."""
    k = len(ex.letters())
    if ex.soft_targets is not None:
        s = sum(ex.soft_targets)
        return [p / s for p in ex.soft_targets]
    y = [0.0] * k
    y[int(ex.label_index or 0)] = 1.0
    return y


def make_candidate_2d_datum(
    renderer: Any,
    option_token_map: dict[str, int],
    ex: DecisionExample,
    max_seq_len: int = 8192,
    model_name: str = "",
    tokenizer: Any | None = None,
) -> tuple[Any, list[float]]:
    """Build a 2D (N, K) Tinker Datum querying exact full-vocab logprobs for all K option tokens at pos -1."""
    from tinker import types

    prompt_ids = build_inkling_prompt_tokens(
        renderer, ex, max_seq_len=max_seq_len, model_name=model_name, tokenizer=tokenizer
    )
    opt_ids = [option_token_map[ltr] for ltr in ex.letters()]
    k = len(opt_ids)
    n = len(prompt_ids)
    y = target_distribution(ex)

    # Zero-pad positions 0..n-2; place all K option token IDs at position n-1
    t_mat = torch.zeros((n, k), dtype=torch.int64)
    t_mat[-1] = torch.tensor(opt_ids, dtype=torch.int64)
    w_mat = torch.zeros((n, k), dtype=torch.float32)
    w_mat[-1] = torch.tensor(y, dtype=torch.float32)

    datum = types.Datum(
        model_input=types.ModelInput.from_ints(prompt_ids),
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_torch(t_mat),
            "weights": types.TensorData.from_torch(w_mat),
        },
    )
    return datum, y


def compute_batch_custom_decision_loss(
    logprobs_list: list[torch.Tensor],
    batch_plan: list[dict[str, Any]],
    brier_weight: float = 1.0,
    sym_weight: float = 0.5,
    anchor_weight: float = 0.05,
    ordinal_weight: float = 0.0,
    margin_spread_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure PyTorch custom loss operating on Tinker's per-datum (N_i, K_i) logprobs tensors."""
    rec_losses: list[torch.Tensor] = []
    ce_vals, brier_vals, sym_vals, anchor_vals, mass_vals, acc_vals, ord_vals = [], [], [], [], [], [], []

    def single_loss(lps_2d: torch.Tensor, y_list: list[float], dtype: str = "choice") -> tuple[torch.Tensor, torch.Tensor]:
        cand_lps = lps_2d[-1].float()  # (K,) exact full-vocab log-probabilities
        y = torch.tensor(y_list, dtype=torch.float32, device=cand_lps.device)
        cand_log_probs = F.log_softmax(cand_lps, dim=-1)
        cand_probs = torch.exp(cand_log_probs)

        ce = -(y * cand_log_probs).sum()
        brier = ((cand_probs - y) ** 2).sum()
        # Since cand_lps are full-vocab logprobs, logsumexp(cand_lps) = log(sum P_vocab(opt_k)) <= 0
        anchor = (-torch.logsumexp(cand_lps, dim=-1)).clamp_min(0.0)
        total = ce + brier_weight * brier + anchor_weight * anchor
        if ordinal_weight > 0.0 and dtype == "score" and cand_lps.numel() >= 3:
            ord_l = ordinal_cdf_loss(cand_lps, y)
            total = total + ordinal_weight * ord_l
            ord_vals.append(float(ord_l.detach().item()))

        ce_vals.append(float(ce.detach().item()))
        brier_vals.append(float(brier.detach().item()))
        anchor_vals.append(float(anchor.detach().item()))
        mass_vals.append(float(torch.exp(-anchor.detach()).item()))
        acc_vals.append(1.0 if int(torch.argmax(cand_probs).item()) == int(torch.argmax(y).item()) else 0.0)
        return total, cand_lps

    for item in batch_plan:
        dt = item.get("dtype", "choice")
        if item["kind"] == "group":
            form_losses = []
            cand_list = []
            for idx_f, y_f in zip(item["idxs"], item["ys"]):
                lf, cand_f = single_loss(logprobs_list[idx_f], y_f, dtype=dt)
                form_losses.append(lf)
                cand_list.append(cand_f)
            sym = symmetry_group_loss(cand_list, item["perms"], margin_spread_weight=margin_spread_weight)
            sym_vals.append(float(sym.detach().item()))
            rec_losses.append(torch.stack(form_losses).mean() + sym_weight * sym)
        elif item["kind"] == "pair":
            la, cand_a = single_loss(logprobs_list[item["idx_a"]], item["y_a"], dtype=dt)
            lb, cand_b = single_loss(logprobs_list[item["idx_b"]], item["y_b"], dtype=dt)
            sym = symmetry_js_loss(cand_a, cand_b, item["perm"])
            sym_vals.append(float(sym.detach().item()))
            rec_losses.append(0.5 * (la + lb) + sym_weight * sym)
        else:
            la, _ = single_loss(logprobs_list[item["idx_a"]], item["y_a"], dtype=dt)
            rec_losses.append(la)

    loss = torch.stack(rec_losses).mean()
    metrics = {
        "decision_loss": float(loss.detach().item()),
        "ce": float(np.mean(ce_vals)) if ce_vals else 0.0,
        "brier": float(np.mean(brier_vals)) if brier_vals else 0.0,
        "sym_js": float(np.mean(sym_vals)) if sym_vals else 0.0,
        "ord_cdf": float(np.mean(ord_vals)) if ord_vals else 0.0,
        "anchor": float(np.mean(anchor_vals)) if anchor_vals else 0.0,
        "valid_mass": float(np.mean(mass_vals)) if mass_vals else 0.0,
        "batch_acc": float(np.mean(acc_vals)) if acc_vals else 0.0,
    }
    return loss, metrics


async def _retry_async(fn: Any, label: str, max_attempts: int = 5, base_delay: float = 4.0) -> Any:
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if attempt >= max_attempts or "poisoned" in msg or "unknown user error" in msg:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            print(
                f"  [retry] {label} attempt {attempt}/{max_attempts} failed ({type(exc).__name__}: {exc}); "
                f"sleeping {delay:.0f}s...",
                flush=True,
            )
            await asyncio.sleep(delay)


async def eval_examples_via_forward(
    tc: Any,
    renderer: Any,
    option_token_map: dict[str, int],
    examples: list[DecisionExample],
    batch_size: int = 48,
    max_seq_len: int = 8192,
    desc: str = "eval",
    pipeline_depth: int = 3,
    model_name: str = "",
    tokenizer: Any | None = None,
) -> tuple[list[DecisionPrediction], float]:
    """Evaluate examples with exact full-vocab option logprobs via pipelined TrainingClient.forward()."""
    batches: list[tuple[list[DecisionExample], list[Any]]] = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        datums = [
            make_candidate_2d_datum(
                renderer, option_token_map, ex, max_seq_len, model_name=model_name, tokenizer=tokenizer
            )[0]
            for ex in chunk
        ]
        batches.append((chunk, datums))

    preds: list[DecisionPrediction] = []
    batch_ms_per_item: list[float] = []
    done = 0

    # Pipeline batches in windows of pipeline_depth so Tinker overlaps network & compute
    for w_start in range(0, len(batches), pipeline_depth):
        window = batches[w_start : w_start + pipeline_depth]
        t0 = time.perf_counter()
        async def _run_win() -> list[Any]:
            futs = [tc.forward(datums, "cross_entropy") for _, datums in window]
            return [await f for f in futs]

        results = await _retry_async(_run_win, f"{desc}/win_{w_start}")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_win = sum(len(chunk) for chunk, _ in window)
        batch_ms_per_item.append(dt_ms / max(n_win, 1))

        for (chunk, _), fwd in zip(window, results):
            for ex, out in zip(chunk, fwd.loss_fn_outputs):
                arr = out["logprobs"].to_torch()
                cand_lps = arr[-1].float().numpy()
                probs = softmax_np(cand_lps, temperature=1.0)
                preds.append(
                    DecisionPrediction(
                        id=ex.id,
                        decision_type=ex.decision_type,
                        source=ex.source,
                        family=ex.family,
                        logits=cand_lps.tolist(),
                        probs=probs.tolist(),
                        label_index=int(ex.label_index or 0),
                        group_id=ex.group_id,
                    )
                )
            done += len(chunk)
        print(f"  [{desc}] {done}/{len(examples)} ({dt_ms/max(n_win,1):.0f} ms/item pipelined)", flush=True)

    return preds, float(np.median(batch_ms_per_item)) if batch_ms_per_item else 0.0


async def run_full_eval(
    tc: Any,
    renderer: Any,
    option_token_map: dict[str, int],
    jevbench: list[DecisionExample],
    transfer: list[DecisionExample],
    cal_items: list[DecisionExample],
    sym_pairs: list[dict[str, Any]],
    tag: str,
    eval_batch_size: int = 32,
    max_seq_len: int = 8192,
    cal_objective: str = "nll_brier",
    model_name: str = "",
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    print(f"\n=== Tinker Full Eval: {tag} ===", flush=True)
    cal_preds, cal_ms = await eval_examples_via_forward(
        tc, renderer, option_token_map, cal_items, eval_batch_size, max_seq_len, f"{tag}/cal",
        model_name=model_name, tokenizer=tokenizer,
    )
    calibrator = TemperatureCalibrator().fit(cal_preds, objective=cal_objective)

    jb_preds, jb_ms = await eval_examples_via_forward(
        tc, renderer, option_token_map, jevbench, eval_batch_size, max_seq_len, f"{tag}/jevbench",
        model_name=model_name, tokenizer=tokenizer,
    )
    tr_preds, tr_ms = await eval_examples_via_forward(
        tc, renderer, option_token_map, transfer, eval_batch_size, max_seq_len, f"{tag}/transfer",
        model_name=model_name, tokenizer=tokenizer,
    )

    sym_a = [DecisionExample.from_dict(p["a"]) for p in sym_pairs]
    sym_b = [DecisionExample.from_dict(p["b"]) for p in sym_pairs]
    sym_perms = [p["perm"] for p in sym_pairs]
    sa_preds, _ = await eval_examples_via_forward(
        tc, renderer, option_token_map, sym_a, eval_batch_size, max_seq_len, f"{tag}/sym_a",
        model_name=model_name, tokenizer=tokenizer,
    )
    sb_preds, _ = await eval_examples_via_forward(
        tc, renderer, option_token_map, sym_b, eval_batch_size, max_seq_len, f"{tag}/sym_b",
        model_name=model_name, tokenizer=tokenizer,
    )

    return build_eval_result(
        tag, calibrator, jb_preds, tr_preds, sa_preds, sb_preds, sym_perms,
        ms_per_item={"jevbench": jb_ms, "transfer": tr_ms, "calibration": cal_ms},
    )


def build_eval_result(
    tag: str,
    calibrator: TemperatureCalibrator,
    jb_preds: list[DecisionPrediction],
    tr_preds: list[DecisionPrediction],
    sa_preds: list[DecisionPrediction],
    sb_preds: list[DecisionPrediction],
    sym_perms: list[list[int]],
    ms_per_item: dict[str, float],
) -> dict[str, Any]:
    """Scorecard row (raw + calibrated legacy composite) shared by the Tinker and HF trainers."""

    def summarize(p_jb, p_tr, p_sa, p_sb):
        jb_all = evaluate_predictions(p_jb)
        jb_by_tier = {
            t: evaluate_predictions([p for p in p_jb if p.source == t])
            for t in ("jevbench_original", "jevbench_easy", "jevbench_hard")
        }
        tr_all = evaluate_predictions(p_tr)
        tr_by_source = {}
        for src in sorted({p.source for p in p_tr}):
            sub = [p for p in p_tr if p.source == src]
            ev_s = evaluate_predictions(sub)
            tr_by_source[src] = {"n": ev_s["n"], "acc": ev_s["accuracy"], "brier": ev_s["brier"]}
        sym_res = evaluate_symmetry_pairs(p_sa, p_sb, sym_perms)
        comp = (
            0.40 * jb_all["aa_decision_score"]
            + 0.35 * tr_all["aa_decision_score"]
            + 0.25 * sym_res["symmetry_score"]
        )
        return {
            "composite": round(comp, 3),
            "jevbench_231": jb_all,
            "jevbench_by_tier": jb_by_tier,
            "transfer_v9": tr_all,
            "transfer_by_source": tr_by_source,
            "symmetry": sym_res,
        }

    return {
        "tag": tag,
        "temperatures": calibrator.temperatures,
        "batched_ms_per_item": {k: round(v, 1) for k, v in ms_per_item.items()},
        "raw": summarize(jb_preds, tr_preds, sa_preds, sb_preds),
        "calibrated": summarize(
            calibrator.apply(jb_preds),
            calibrator.apply(tr_preds),
            calibrator.apply(sa_preds),
            calibrator.apply(sb_preds),
        ),
    }


def format_scorecard_row(row: dict[str, Any]) -> str:
    c = row["calibrated"]
    r = row["raw"]
    jb = c["jevbench_231"]
    jbh = c["jevbench_by_tier"]["jevbench_hard"]
    tr = c["transfer_v9"]
    sy = c["symmetry"]
    return (
        f"{row['tag']:12s} | Comp {c['composite']:6.2f} (raw {r['composite']:6.2f}) | "
        f"JB231 {jb['accuracy']*100:5.2f}% (Hard {jbh['accuracy']*100:5.2f}%, Brier {jb['brier']:.4f}, AA {jb['aa_decision_score']:.2f}) | "
        f"TrV9 {tr['accuracy']*100:5.2f}% (Brier {tr['brier']:.4f}, AA {tr['aa_decision_score']:.2f}) | "
        f"Sym {sy['symmetry_score']:5.2f} (flip {sy['flip_rate']*100:4.1f}%) | T={row['temperatures']}"
    )


async def run_main(args: argparse.Namespace) -> None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    import tinker
    from tinker import types
    from tinker_cookbook import hyperparam_utils, model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    if ":free" not in args.model_name and not args.allow_paid:
        raise SystemExit(
            f"Refusing to run paid model {args.model_name!r} without --allow-paid. "
            f"Use {DEFAULT_MODEL!r} for $0.00/token free tier."
        )

    tokenizer = get_tokenizer(args.model_name)
    renderer = get_renderer(model_info.get_recommended_renderer_name(args.model_name), tokenizer)
    option_token_map = {ch: int(tokenizer.encode(ch, add_special_tokens=False)[0]) for ch in EXTENDED_OPTION_LABELS}

    jevbench = read_jsonl(args.data_dir / "eval_jevbench_231.jsonl")
    transfer = read_jsonl(args.data_dir / "eval_transfer_v9.jsonl")
    cal_items = read_jsonl(args.data_dir / "calibration.jsonl")
    sym_pairs = [
        json.loads(l)
        for l in (args.data_dir / "eval_symmetry.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    train_records = [
        json.loads(l)
        for l in (args.data_dir / "train_paired.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sc = tinker.ServiceClient()
    if args.resume_from:
        if args.resume_optimizer:
            print(f"Resuming Tinker TrainingClient (with optimizer) from {args.resume_from}...", flush=True)
            tc = await sc.create_training_client_from_state_with_optimizer(args.resume_from)
        else:
            print(f"Resuming Tinker TrainingClient from {args.resume_from}...", flush=True)
            tc = await sc.create_training_client_from_state(args.resume_from)
    else:
        print(f"Creating Tinker LoRA training client on {args.model_name} (rank={args.lora_r})...", flush=True)
        tc = await sc.create_lora_training_client(base_model=args.model_name, rank=args.lora_r)

    history: list[dict[str, Any]] = []
    best_composite = -1.0
    best_checkpoint_info: dict[str, Any] = {}
    if args.start_step > 0:
        sc_path = args.out_dir / "scorecard.json"
        if sc_path.exists():
            history = json.loads(sc_path.read_text(encoding="utf-8"))
        bc_path = args.out_dir / "best_checkpoint.json"
        if bc_path.exists():
            best_checkpoint_info = json.loads(bc_path.read_text(encoding="utf-8"))
            best_composite = float(best_checkpoint_info.get("composite", -1.0))

    if not args.skip_zero_shot:
        zs = await run_full_eval(
            tc, renderer, option_token_map, jevbench, transfer, cal_items, sym_pairs,
            tag="zero_shot", eval_batch_size=args.eval_batch_size, max_seq_len=args.max_seq_len,
            model_name=args.model_name, tokenizer=tokenizer,
        )
        history.append(zs)
        best_composite = zs["calibrated"]["composite"]
        (args.out_dir / "scorecard.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print("SUMMARY:", format_scorecard_row(zs), flush=True)

    if args.eval_only:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "args.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2),
        encoding="utf-8",
    )
    base_lr = args.lr if args.lr is not None else float(hyperparam_utils.get_lr("thinkingmachines/Inkling-2-Mini")) * 0.45
    print(
        f"\nStarting Tinker training: max_steps={args.max_steps}, batch_size={args.batch_size}, "
        f"lr={base_lr:.2e}, brier_w={args.brier_weight}, sym_w={args.sym_weight}, "
        f"margin_w={args.margin_spread_weight}, ord_w={args.ordinal_weight}, anchor_w={args.anchor_weight}",
        flush=True,
    )

    rng = random.Random(args.seed)
    order = list(range(len(train_records)))
    rng.shuffle(order)
    cursor = 0
    for _ in range(args.start_step):
        for _ in range(args.batch_size):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            cursor += 1
    t_start = time.time()

    for step in range(args.start_step + 1, args.max_steps + 1):
        st0 = time.time()
        datums: list[Any] = []
        batch_plan: list[dict[str, Any]] = []

        for _ in range(args.batch_size):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            rec = train_records[order[cursor]]
            cursor += 1
            if rec["kind"] == "group":
                idxs: list[int] = []
                ys: list[list[float]] = []
                dt_g = "choice"
                for ex_dict in rec["forms"]:
                    ex_f = DecisionExample.from_dict(ex_dict)
                    dt_g = ex_f.decision_type
                    d_f, y_f = make_candidate_2d_datum(
                        renderer, option_token_map, ex_f, args.max_seq_len,
                        model_name=args.model_name, tokenizer=tokenizer,
                    )
                    idxs.append(len(datums))
                    datums.append(d_f)
                    ys.append(y_f)
                batch_plan.append({"kind": "group", "dtype": dt_g, "idxs": idxs, "ys": ys, "perms": rec["perms"]})
            elif rec["kind"] == "pair":
                ex_a = DecisionExample.from_dict(rec["a"])
                d_a, y_a = make_candidate_2d_datum(
                    renderer, option_token_map, ex_a, args.max_seq_len,
                    model_name=args.model_name, tokenizer=tokenizer,
                )
                idx_a = len(datums)
                datums.append(d_a)
                ex_b = DecisionExample.from_dict(rec["b"])
                d_b, y_b = make_candidate_2d_datum(
                    renderer, option_token_map, ex_b, args.max_seq_len,
                    model_name=args.model_name, tokenizer=tokenizer,
                )
                idx_b = len(datums)
                datums.append(d_b)
                batch_plan.append(
                    {"kind": "pair", "dtype": ex_a.decision_type, "idx_a": idx_a, "y_a": y_a, "idx_b": idx_b, "y_b": y_b, "perm": rec["perm"]}
                )
            else:
                ex_a = DecisionExample.from_dict(rec["a"])
                d_a, y_a = make_candidate_2d_datum(
                    renderer, option_token_map, ex_a, args.max_seq_len,
                    model_name=args.model_name, tokenizer=tokenizer,
                )
                idx_a = len(datums)
                datums.append(d_a)
                batch_plan.append({"kind": "single", "dtype": ex_a.decision_type, "idx_a": idx_a, "y_a": y_a})

        if step <= args.warmup_steps:
            lr_now = base_lr * (step / max(args.warmup_steps, 1))
        else:
            prog = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
            lr_now = base_lr * max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

        def loss_fn(_data: Any, logprobs_list: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
            return compute_batch_custom_decision_loss(
                logprobs_list,
                batch_plan,
                brier_weight=args.brier_weight,
                sym_weight=args.sym_weight,
                anchor_weight=args.anchor_weight,
                ordinal_weight=args.ordinal_weight,
                margin_spread_weight=args.margin_spread_weight,
            )

        fb_res = await _retry_async(
            lambda: tc.forward_backward_custom(datums, loss_fn),
            f"step_{step}/forward_backward",
        )
        await _retry_async(
            lambda: tc.optim_step(types.AdamParams(learning_rate=lr_now, weight_decay=args.weight_decay)),
            f"step_{step}/optim_step",
        )

        m = fb_res.metrics
        if step % 5 == 0 or step == 1:
            elapsed_m = (time.time() - t_start) / 60.0
            print(
                f"step {step:4d}/{args.max_steps} | lr={lr_now:.2e} | "
                f"loss={m.get('decision_loss', 0):.4f} ce={m.get('ce', 0):.4f} "
                f"brier={m.get('brier', 0):.4f} sym={m.get('sym_js', 0):.4f} "
                f"mass={m.get('valid_mass', 0):.3f} acc={m.get('batch_acc', 0)*100:5.1f}% | "
                f"{time.time()-st0:.1f}s/step ({elapsed_m:.1f}m)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            ev = await run_full_eval(
                tc, renderer, option_token_map, jevbench, transfer, cal_items, sym_pairs,
                tag=f"step_{step}", eval_batch_size=args.eval_batch_size, max_seq_len=args.max_seq_len,
                cal_objective=args.cal_objective, model_name=args.model_name, tokenizer=tokenizer,
            )
            history.append(ev)
            (args.out_dir / "scorecard.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            summary_line = format_scorecard_row(ev)
            print("SUMMARY:", summary_line, flush=True)
            if args.progress_file:
                with args.progress_file.open("a", encoding="utf-8") as pfh:
                    pfh.write(f"[{args.run_name}] {summary_line}\n")

            comp = ev["calibrated"]["composite"]
            should_save = (comp > best_composite) or args.save_every_eval
            if should_save:
                is_new_best = comp > best_composite
                if is_new_best:
                    best_composite = comp
                ckpt_name = f"inkling2_decision_{args.run_name}_step_{step}"
                sampler_res = await _retry_async(
                    lambda: tc.save_weights_for_sampler(name=ckpt_name),
                    f"step_{step}/save_sampler",
                )
                sampler_path = getattr(sampler_res, "path", str(sampler_res))

                external_path: str | None = None
                try:
                    ext_res = await _retry_async(
                        lambda: tc.save_weights_external(name=ckpt_name),
                        f"step_{step}/save_external",
                    )
                    external_path = getattr(ext_res, "path", str(ext_res))
                except Exception as exc:
                    print(f"  [warn] save_weights_external failed: {exc}", flush=True)

                state_path: str | None = None
                if not args.no_save_state:
                    try:
                        state_res = await _retry_async(
                            lambda: tc.save_state(name=ckpt_name, overwrite=True),
                            f"step_{step}/save_state",
                        )
                        state_path = getattr(state_res, "path", str(state_res))
                    except Exception as exc:
                        print(f"  [warn] save_state failed: {exc}", flush=True)
                elif args.save_rolling_state:
                    rolling_name = f"inkling2_decision_{args.run_name}_latest"
                    try:
                        state_res = await _retry_async(
                            lambda: tc.save_state(name=rolling_name, overwrite=True),
                            f"step_{step}/save_rolling_state",
                        )
                        state_path = getattr(state_res, "path", str(state_res))
                        (args.out_dir / "latest_state.json").write_text(
                            json.dumps({"step": step, "state_path": state_path, "composite": comp}, indent=2),
                            encoding="utf-8",
                        )
                    except Exception as exc:
                        print(f"  [warn] save_rolling_state failed: {exc}", flush=True)

                ckpt_info = {
                    "step": step,
                    "composite": comp,
                    "tinker_checkpoint": sampler_path,
                    "tinker_external_weights": external_path,
                    "tinker_state_checkpoint": state_path,
                    "temperatures": ev["temperatures"],
                    "model_name": args.model_name,
                    "effort": 0.0,
                    "jevbench_231_acc": ev["calibrated"]["jevbench_231"]["accuracy"],
                    "jevbench_hard_acc": ev["calibrated"]["jevbench_by_tier"]["jevbench_hard"]["accuracy"],
                    "transfer_v9_acc": ev["calibrated"]["transfer_v9"]["accuracy"],
                    "symmetry_score": ev["calibrated"]["symmetry"]["symmetry_score"],
                }
                (args.out_dir / f"checkpoint_step_{step}.json").write_text(
                    json.dumps(ckpt_info, indent=2), encoding="utf-8"
                )
                if is_new_best or not best_checkpoint_info:
                    best_checkpoint_info = ckpt_info
                    (args.out_dir / "best_checkpoint.json").write_text(
                        json.dumps(best_checkpoint_info, indent=2), encoding="utf-8"
                    )
                label = "NEW BEST" if is_new_best else "EVAL CKPT"
                print(
                    f"  >>> SAVED {label} (comp={comp:.3f}):\n"
                    f"      sampler : {sampler_path}\n"
                    f"      external: {external_path}\n"
                    f"      state   : {state_path}",
                    flush=True,
                )
                if args.progress_file:
                    with args.progress_file.open("a", encoding="utf-8") as pfh:
                        pfh.write(
                            f"    >>> {label} ({args.run_name}, comp={comp:.3f}): "
                            f"sampler={sampler_path} | external={external_path} | state={state_path}\n"
                        )
            elif args.save_state_every_eval and not args.no_save_state:
                ckpt_name = f"inkling2_decision_{args.run_name}_step_{step}"
                try:
                    state_res = await tc.save_state(name=ckpt_name, overwrite=True)
                    state_path = getattr(state_res, "path", str(state_res))
                    print(f"  >>> SAVED RESUME STATE: {state_path}", flush=True)
                except Exception as exc:
                    print(f"  [warn] save_state failed: {exc}", flush=True)

    print("\n=== FINAL SCORECARD TABLE ===", flush=True)
    for row in history:
        print(" ", format_scorecard_row(row), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/tinker_v1"))
    ap.add_argument("--run-name", type=str, default="v1")
    ap.add_argument("--model-name", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--allow-paid", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=15)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--brier-weight", type=float, default=1.0)
    ap.add_argument("--sym-weight", type=float, default=0.5)
    ap.add_argument("--margin-spread-weight", type=float, default=0.5)
    ap.add_argument("--anchor-weight", type=float, default=0.05)
    ap.add_argument("--ordinal-weight", type=float, default=0.0, help="Ordinal CDF loss weight for `score` decisions")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--skip-zero-shot", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--resume-from", type=str, default=None, help="Tinker weights/ state checkpoint to resume from")
    ap.add_argument("--resume-optimizer", action="store_true", help="Also restore Adam optimizer state on resume")
    ap.add_argument("--start-step", type=int, default=0, help="Completed step count when resuming mid-schedule")
    ap.add_argument("--save-state-every-eval", action="store_true", help="Save resumable Tinker state at every eval")
    ap.add_argument("--save-every-eval", action="store_true", help="Save sampler+external+state checkpoints at every eval step")
    ap.add_argument("--cal-objective", choices=("nll_brier", "aa_score", "brier", "nll"), default="nll_brier")
    ap.add_argument("--no-save-state", action="store_true", help="Skip saving resumable weights/ state checkpoints")
    ap.add_argument("--save-rolling-state", action="store_true", help="Overwrite a single rolling latest weights/ state for crash recovery")
    ap.add_argument("--progress-file", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    asyncio.run(run_main(args))


if __name__ == "__main__":
    main()
