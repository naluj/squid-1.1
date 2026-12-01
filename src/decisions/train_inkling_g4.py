"""Unsloth / PyTorch System One decision trainer & evaluator for thinkingmachines/Inkling-2-Mini.

Designed for 1x NVIDIA RTX PRO 6000 Blackwell (96GB, Colab G4) or A100 80GB.
Runs:
  1. Zero-shot baseline on JevBench Public 231, Kev Transfer-v9 (400), Symmetry Probe (160),
     and Calibration split (600) — both raw and temperature-calibrated.
  2. Calibrated LoRA training with single-position Candidate CE + Brier + Vocab Anchor +
     Symmetry JS Consistency loss (effort=0.0, zero-CoT single forward pass).
  3. Periodic evaluation, post-hoc per-type temperature calibration, and saving the best LoRA
     adapter + calibration.json + full scorecard.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from decisions.datasets import read_jsonl
from decisions.loss import candidate_decision_loss, symmetry_js_loss
from decisions.metrics import (
    DecisionPrediction,
    TemperatureCalibrator,
    evaluate_predictions,
    evaluate_symmetry_pairs,
    softmax_np,
)
from decisions.schema import (
    OPTION_LETTERS,
    SYSTEM_DECISION_INSTRUCTION,
    DecisionExample,
    format_decision_user_prompt,
    render_inkling_effort0_prompt_text,
)


def _text_tokenizer(tokenizer: Any) -> Any:
    """Unwrap VLM processor to its underlying text tokenizer if needed."""
    return getattr(tokenizer, "tokenizer", tokenizer)


def resolve_option_token_ids(tokenizer: Any) -> dict[str, int]:
    """Map each single uppercase option letter A..Z to its exact token ID."""
    tok = _text_tokenizer(tokenizer)
    mapping: dict[str, int] = {}
    for ch in OPTION_LETTERS:
        ids = tok.encode(ch, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected single token for {ch!r}, got {ids}")
        mapping[ch] = int(ids[0])
    return mapping


def encode_decision_prompt(
    tokenizer: Any,
    ex: DecisionExample,
    max_seq_len: int = 3584,
    use_chat_template: bool = True,
) -> list[int]:
    """Tokenize a DecisionExample at reasoning_effort='none' (effort=0.0) up to the answer token."""
    tok = _text_tokenizer(tokenizer)
    user_text = f"{SYSTEM_DECISION_INSTRUCTION}\n\n{format_decision_user_prompt(ex)}"
    ids: list[int] | None = None
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                reasoning_effort="none",
                tokenize=False,
                add_generation_prompt=True,
            )
            if rendered.endswith("<|message_model|>"):
                rendered = rendered + "<|content_text|>"
            ids = tok.encode(rendered, add_special_tokens=False)
        except TypeError:
            ids = None

    if ids is None:
        raw_text = render_inkling_effort0_prompt_text(ex)
        ids = tok.encode(raw_text, add_special_tokens=False)

    if len(ids) > max_seq_len:
        keep_head = 24
        keep_tail = max_seq_len - keep_head
        ids = ids[:keep_head] + ids[-keep_tail:]
    return ids


def forward_last_logits(model: Any, input_ids: torch.Tensor) -> torch.Tensor:
    """Run a single forward pass and return final-position logits of shape (V,)."""
    try:
        out = model(input_ids=input_ids, logits_to_keep=1, use_cache=False)
    except TypeError:
        out = model(input_ids=input_ids, use_cache=False)
    return out.logits[0, -1, :]


@torch.no_grad()
def score_examples(
    model: Any,
    tokenizer: Any,
    option_token_map: dict[str, int],
    examples: list[DecisionExample],
    max_seq_len: int = 3584,
    use_chat_template: bool = True,
    desc: str = "eval",
) -> tuple[list[DecisionPrediction], float]:
    """Score a list of DecisionExamples with single forward passes and measure latency."""
    model.eval()
    device = next(model.parameters()).device
    preds: list[DecisionPrediction] = []
    latencies: list[float] = []

    for i, ex in enumerate(examples):
        ids = encode_decision_prompt(tokenizer, ex, max_seq_len=max_seq_len, use_chat_template=use_chat_template)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        last_logits = forward_last_logits(model, input_ids)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        opt_ids = [option_token_map[ltr] for ltr in ex.letters()]
        cand_logits = last_logits.float()[opt_ids].cpu().numpy()
        probs = softmax_np(cand_logits, temperature=1.0)
        preds.append(
            DecisionPrediction(
                id=ex.id,
                decision_type=ex.decision_type,
                source=ex.source,
                family=ex.family,
                logits=cand_logits.tolist(),
                probs=probs.tolist(),
                label_index=int(ex.label_index or 0),
                group_id=ex.group_id,
            )
        )
        if (i + 1) % 100 == 0 or (i + 1) == len(examples):
            print(f"  [{desc}] {i + 1}/{len(examples)} (median {np.median(latencies):.1f} ms)")

    return preds, float(np.median(latencies)) if latencies else 0.0


def run_full_eval(
    model: Any,
    tokenizer: Any,
    option_token_map: dict[str, int],
    jevbench: list[DecisionExample],
    transfer: list[DecisionExample],
    cal_items: list[DecisionExample],
    sym_pairs: list[dict[str, Any]],
    max_seq_len: int = 3584,
    use_chat_template: bool = True,
    tag: str = "eval",
) -> dict[str, Any]:
    """Run all eval suites (raw + temperature-calibrated on held-out calibration split)."""
    print(f"\n=== Running Full Eval: {tag} ===")
    cal_preds, cal_ms = score_examples(
        model, tokenizer, option_token_map, cal_items, max_seq_len, use_chat_template, f"{tag}/cal"
    )
    calibrator = TemperatureCalibrator().fit(cal_preds, objective="nll_brier")

    jb_preds, jb_ms = score_examples(
        model, tokenizer, option_token_map, jevbench, max_seq_len, use_chat_template, f"{tag}/jevbench"
    )
    tr_preds, tr_ms = score_examples(
        model, tokenizer, option_token_map, transfer, max_seq_len, use_chat_template, f"{tag}/transfer"
    )

    sym_a_ex = [DecisionExample.from_dict(p["a"]) for p in sym_pairs]
    sym_b_ex = [DecisionExample.from_dict(p["b"]) for p in sym_pairs]
    sym_perms = [p["perm"] for p in sym_pairs]
    sym_a_preds, _ = score_examples(
        model, tokenizer, option_token_map, sym_a_ex, max_seq_len, use_chat_template, f"{tag}/sym_a"
    )
    sym_b_preds, _ = score_examples(
        model, tokenizer, option_token_map, sym_b_ex, max_seq_len, use_chat_template, f"{tag}/sym_b"
    )

    def summarize(preds_jb, preds_tr, preds_sa, preds_sb):
        jb_all = evaluate_predictions(preds_jb)
        jb_by_tier = {}
        for tier in ("jevbench_original", "jevbench_easy", "jevbench_hard"):
            sub = [p for p in preds_jb if p.source == tier]
            jb_by_tier[tier] = evaluate_predictions(sub)
        tr_all = evaluate_predictions(preds_tr)
        sym_res = evaluate_symmetry_pairs(preds_sa, preds_sb, sym_perms)
        # Composite score combining JevBench AA Decision Score (40%), Transfer AA Decision Score (35%), Symmetry (25%)
        composite = (
            0.40 * jb_all["aa_decision_score"]
            + 0.35 * tr_all["aa_decision_score"]
            + 0.25 * sym_res["symmetry_score"]
        )
        return {
            "composite": round(composite, 3),
            "jevbench_231": jb_all,
            "jevbench_by_tier": jb_by_tier,
            "transfer_v9": tr_all,
            "symmetry": sym_res,
        }

    raw_summary = summarize(jb_preds, tr_preds, sym_a_preds, sym_b_preds)
    cal_summary = summarize(
        calibrator.apply(jb_preds),
        calibrator.apply(tr_preds),
        calibrator.apply(sym_a_preds),
        calibrator.apply(sym_b_preds),
    )

    result = {
        "tag": tag,
        "temperatures": calibrator.temperatures,
        "median_latency_ms": {
            "jevbench": round(jb_ms, 2),
            "transfer": round(tr_ms, 2),
            "calibration": round(cal_ms, 2),
        },
        "raw": raw_summary,
        "calibrated": cal_summary,
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, default="unsloth/Inkling-2-Mini")
    ap.add_argument("--load-in-4bit", action="store_true", default=True)
    ap.add_argument("--bf16-lora", action="store_true", help="Use 16-bit LoRA instead of 4-bit QLoRA (needs 96GB GPU)")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=3584)
    ap.add_argument("--max-steps", type=int, default=450)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--brier-weight", type=float, default=1.0)
    ap.add_argument("--sym-weight", type=float, default=0.5)
    ap.add_argument("--anchor-weight", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--skip-zero-shot", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load datasets first (fail fast before loading 26B model)
    jevbench = read_jsonl(args.data_dir / "eval_jevbench_231.jsonl")
    transfer = read_jsonl(args.data_dir / "eval_transfer_v9.jsonl")
    cal_items = read_jsonl(args.data_dir / "calibration.jsonl")
    with (args.data_dir / "eval_symmetry.jsonl").open("r", encoding="utf-8") as fh:
        sym_pairs = [json.loads(l) for l in fh if l.strip()]
    with (args.data_dir / "train_paired.jsonl").open("r", encoding="utf-8") as fh:
        train_records = [json.loads(l) for l in fh if l.strip()]
    print(
        f"Loaded datasets: train={len(train_records)}, cal={len(cal_items)}, "
        f"jevbench={len(jevbench)}, transfer={len(transfer)}, sym_pairs={len(sym_pairs)}"
    )

    from unsloth import FastModel

    load_4bit = not args.bf16_lora
    print(f"Loading {args.model_name} (load_in_4bit={load_4bit}, max_seq_len={args.max_seq_len})...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_len,
        load_in_4bit=load_4bit,
        full_finetuning=False,
    )

    option_token_map = resolve_option_token_ids(tokenizer)
    print(f"Verified 26 single-token option IDs: A={option_token_map['A']}, Z={option_token_map['Z']}")

    # Inspect rendered prompt tokens for sanity
    sample_ids = encode_decision_prompt(tokenizer, jevbench[0], max_seq_len=args.max_seq_len)
    print(f"Sample prompt len={len(sample_ids)}, tail={_text_tokenizer(tokenizer).decode(sample_ids[-15:])!r}")

    history: list[dict[str, Any]] = []
    best_composite = -1.0

    # 1. Zero-shot baseline BEFORE attaching LoRA (or with zero-init LoRA)
    if not args.skip_zero_shot:
        zs = run_full_eval(
            model, tokenizer, option_token_map, jevbench, transfer, cal_items, sym_pairs,
            max_seq_len=args.max_seq_len, tag="zero_shot"
        )
        history.append(zs)
        best_composite = zs["calibrated"]["composite"]
        (args.out_dir / "scorecard.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # 2. Attach Unsloth LoRA (attention + routed MoE experts, vision frozen)
    print(f"Attaching LoRA r={args.lora_r}, alpha={args.lora_alpha}...")
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        print("Using bitsandbytes AdamW8bit optimizer.")
    except Exception:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        print("Using torch AdamW optimizer.")

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(args.warmup_steps, 1))
        progress = float(step - args.warmup_steps) / float(max(args.max_steps - args.warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    device = next(model.parameters()).device
    rec_order = list(range(len(train_records)))
    random.shuffle(rec_order)
    rec_cursor = 0

    def next_record() -> dict[str, Any]:
        nonlocal rec_cursor
        if rec_cursor >= len(rec_order):
            random.shuffle(rec_order)
            rec_cursor = 0
        rec = train_records[rec_order[rec_cursor]]
        rec_cursor += 1
        return rec

    print(
        f"\nStarting training: max_steps={args.max_steps}, grad_accum={args.grad_accum}, "
        f"lr={args.lr}, brier_w={args.brier_weight}, sym_w={args.sym_weight}"
    )
    t_train_start = time.time()
    running = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "sym": 0.0, "mass": 0.0, "n": 0}

    for step in range(1, args.max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_t0 = time.time()

        for _ in range(args.grad_accum):
            rec = next_record()
            ex_a = DecisionExample.from_dict(rec["a"])
            ids_a = encode_decision_prompt(tokenizer, ex_a, max_seq_len=args.max_seq_len)
            opt_ids_a = [option_token_map[ltr] for ltr in ex_a.letters()]
            logits_a = forward_last_logits(model, torch.tensor([ids_a], dtype=torch.long, device=device))
            loss_a, m_a = candidate_decision_loss(
                logits_a,
                opt_ids_a,
                target_index=ex_a.label_index,
                soft_targets=ex_a.soft_targets,
                brier_weight=args.brier_weight,
                vocab_anchor_weight=args.anchor_weight,
            )

            if rec["kind"] == "pair":
                # Backward pass A first (keeps peak VRAM = 1 example), then pull B toward detached A
                (0.5 * loss_a / args.grad_accum).backward()
                cand_a_det = logits_a.detach().float()[opt_ids_a]

                ex_b = DecisionExample.from_dict(rec["b"])
                ids_b = encode_decision_prompt(tokenizer, ex_b, max_seq_len=args.max_seq_len)
                opt_ids_b = [option_token_map[ltr] for ltr in ex_b.letters()]
                logits_b = forward_last_logits(model, torch.tensor([ids_b], dtype=torch.long, device=device))
                loss_b, m_b = candidate_decision_loss(
                    logits_b,
                    opt_ids_b,
                    target_index=ex_b.label_index,
                    soft_targets=ex_b.soft_targets,
                    brier_weight=args.brier_weight,
                    vocab_anchor_weight=args.anchor_weight,
                )
                cand_b = logits_b.float()[opt_ids_b]
                sym_l = symmetry_js_loss(cand_a_det, cand_b, rec["perm"])
                ((0.5 * loss_b + args.sym_weight * sym_l) / args.grad_accum).backward()

                running["loss"] += 0.5 * (m_a["loss"] + m_b["loss"]) + args.sym_weight * float(sym_l.detach().item())
                running["ce"] += 0.5 * (m_a["ce"] + m_b["ce"])
                running["brier"] += 0.5 * (m_a["brier"] + m_b["brier"])
                running["sym"] += float(sym_l.detach().item())
                running["mass"] += 0.5 * (m_a["valid_mass"] + m_b["valid_mass"])
            else:
                (loss_a / args.grad_accum).backward()
                running["loss"] += m_a["loss"]
                running["ce"] += m_a["ce"]
                running["brier"] += m_a["brier"]
                running["mass"] += m_a["valid_mass"]

            running["n"] += 1

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        scheduler.step()

        if step % 10 == 0 or step == 1:
            n = max(running["n"], 1)
            dt = time.time() - step_t0
            elapsed_m = (time.time() - t_train_start) / 60.0
            print(
                f"step {step:4d}/{args.max_steps} | lr={scheduler.get_last_lr()[0]:.2e} | "
                f"loss={running['loss']/n:.4f} ce={running['ce']/n:.4f} brier={running['brier']/n:.4f} "
                f"sym={running['sym']/n:.4f} mass={running['mass']/n:.3f} | {dt:.1f}s/step ({elapsed_m:.1f}m)"
            )
            running = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "sym": 0.0, "mass": 0.0, "n": 0}

        if step % args.eval_every == 0 or step == args.max_steps:
            ev = run_full_eval(
                model, tokenizer, option_token_map, jevbench, transfer, cal_items, sym_pairs,
                max_seq_len=args.max_seq_len, tag=f"step_{step}"
            )
            history.append(ev)
            (args.out_dir / "scorecard.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

            comp = ev["calibrated"]["composite"]
            if comp > best_composite:
                best_composite = comp
                best_dir = args.out_dir / "best_lora"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_dir))
                tokenizer.save_pretrained(str(best_dir))
                (best_dir / "calibration.json").write_text(
                    json.dumps(
                        {
                            "step": step,
                            "composite": comp,
                            "temperatures": ev["temperatures"],
                            "model_name": args.model_name,
                            "effort": 0.0,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(f"  >>> Saved NEW BEST LoRA checkpoint at step {step} (composite={comp:.3f}) -> {best_dir}")

    print(f"\nTraining complete! Best calibrated composite: {best_composite:.3f}")


if __name__ == "__main__":
    main()
