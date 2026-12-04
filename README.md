# Squid 1.1 (`squid-1.1`)

![squid-1.1 Overall Decision Index](assets/overall_decision_index.png)

An open-weights, calibrated **System One decision model** (`v10_r64`, step 600) post-trained from scratch as a rank-64 LoRA adapter on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0, 26.4B total / 3.4B active looped-MoE).

- **Hugging Face weights (`v10_r64` step 600, Apache 2.0 PEFT LoRA):** [`naluj/squid-1.1`](https://huggingface.co/naluj/squid-1.1)
- **GitHub repo:** [`naluj/squid-1.1`](https://github.com/naluj/squid-1.1)
- **Previous release (`squid-1`, rank-16):** [`naluj/squid-1`](https://huggingface.co/naluj/squid-1) · [`naluj/squid`](https://github.com/naluj/squid)

Given a structured or free-text state, a question, and candidate options, Squid outputs calibrated probabilities over the valid options in a **single forward pass at `effort=0.0`** (no chain-of-thought tokens at inference time). It supports `choice`, `noul` (true/false), and `score` (ordered scale) decisions via a drop-in `/v1/systemone` API.

## What's New in `squid-1.1`

1. **From-scratch rank-64 LoRA training (`src/decisions/loss.py`, `src/decisions/train_tinker.py`):**
   - Adds squared Earth Mover's Distance (**ordinal CDF loss**, `ordinal_cdf_loss`, weight `0.30`) for ordered `score` rubrics, stronger 4-form AA-Symmetry loss (`sym_weight=1.0`, `margin_spread_weight=0.75`), and rolling checkpoint recovery (`--save-rolling-state`).
   - Trained from scratch for 600 steps (`batch_size=24`, `lr=4.5e-5` cosine, `max_seq_len=12288`) on `data_v10i` (**23,004** records / **47,024** datums, **0** eval overlaps, **0** held-out eval injection strings).
2. **Surgical `When2Call` routing (`scripts/build_data_v10.py`):**
   - 5,404 training records prioritizing natural `(tool_call vs request_for_info)` preference pairs plus schema-aware optional-parameter `request_for_info` distractors, lifting `When2Call` (`report`) from `88.12 →` **`94.59`** (`+6.47`).
3. **Self-knowledge abstention & decline-enabled 4-form symmetry:**
   - 2,630 mined self-knowledge records (1,500 known-stable anchors, 450 `both_wrong` declines, 580 decline-enabled borderline 4-form symmetry groups, 100 evidence-ablated declines), lifting the Omniscience analog from `76.76 →` **`86.52`** (`+9.76`, accuracy `32.7% → 67.7%` at **98.1%** answer precision).
4. **Long-document rubrics & document-native prompt-injection hardening:**
   - 8 synthetic Paperclip rubric domains + real long-doc legal/finance/reading tasks + 800 document-native clean-vs-injected invariance pairs using strictly training-only attack templates, lifting Paperclip analog from `73.78 →` **`86.53`** (`+12.75`) and cutting the unseen-injection drop to **`-1.02`** (`86.70` clean vs `85.68` injected).

---

## Benchmarks

### Same-Scale Local Proxy Comparison vs. Frontier Decision Models

All 6 models (`d1.3-ultra`, `squid-1.1`, `Jev 1.14`, `Gemini Dec 1`, `squid-1`, and `GPT-6 Luna`) were evaluated on the exact same held-out `report` splits (`EvalSafe-O*NET`, `When2Call`, `HLE-MultiChoice v1.1`) and local dev analogs (`AA-Paperclip`, `AA-Omniscience`, `AA-Symmetry`) with **0 failures**:

![AA-Paperclip comparison](assets/aa_paperclip.png)

![AA-Omniscience comparison](assets/aa_omniscience.png)

![When2Call comparison](assets/when2call.png)

### 1. Public-derived AA Decision Index v2.1 proxies (`scripts/bench_aa_proxy.py`)

Evaluated across **all 3 public-derived AA Decision Index v2.1 components (40% of total index weight)** on our frozen untouched held-out `report` splits (`EvalSafe-O*NET-AA`, `When2Call`, `HLE-MultiChoice v1.1`), **0 failed, 0 / 47,024 train–eval overlaps**, with 2-pass option-order symmetry averaging:

| Component (AA Weight) | `squid-1` (`v7b` s40) | **`squid-1.1` (`v10` s600)** | Delta | Breakdown (`squid-1.1`) |
| :--- | :---: | :---: | :---: | :--- |
| **EvalSafe-O\*NET-AA** (`15%`) | **87.57** | 87.06 *(n=3,272)* | -0.51 | `noul` **93.45**, `choice` **83.43** (+1.77), `score` 76.80 |
| **When2Call** (`10%`) | 88.12 | **94.59** *(n=1,775)* | **+6.47** | `cannot_answer` **96.31**, `request_for_info` **97.55**, `tool_call` **90.83** |
| **HLE-MultiChoice v1.1** (`15%`) | **47.75** *(n=509)* | 45.99 *(rep, n=265)* / 46.52 *(509)* | -1.23 *(509)* | `69.4%` decline (`71.5%` on 509), **0 / 47,024** overlaps |
| **3-Component Weighted Proxy (`40%`)** | 72.77 | **73.54** *(73.74 w/ 509 HLE)* | **+0.77** *(+0.96)* | O\*NET + When2Call + HLE-MultiChoice v1.1 |

*(Caveat: AA's exact prompts, option shuffles, and private 60% — Paperclip 30%, Omniscience 15%, and Symmetry 15% forms — are unpublished, so local proxy scores are not official Artificial Analysis leaderboard scores.)*

### 2. Zero-CoT external public benchmarks (`scripts/eval_public_benchmarks.py`)

Single-forward-pass (`effort=0.0`, zero chain-of-thought tokens) decision accuracy, probability calibration, and selective-escalation performance of **`squid-1.1` (`v10_r64` step 600)** (**0 failed, 0 train–eval overlaps**):

| Benchmark | `n` | Accuracy | Calibration (Brier / ECE) | Error-Detect AUROC | Top-80% Confident Acc | Train Overlaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPQA-Diamond** *(PhD science, 4-opt, 2-pass)* | 198 | 45.45% | 0.6136 / **0.0687** | **0.7559** | 50.00% | **0** |
| **MMLU-Pro 1k** *(10-opt, 2-pass)* | 1,000 | **62.90%** | **0.5009 / 0.0759** | **0.8109** | **70.63%** | **0** |
| **Kev `decision-v7/test`** *(11-task NLU, 1-pass)* | 1,324 | 80.82% | 0.2617 / 0.0410 *(0.0244 raw)* | 0.8327 | 88.39% | **0** |

### 3. Private AA v2.1 dev analogs & unseen prompt-injection ablations (`scripts/eval_aa_suite.py`)

Measured with exact AA v2.1 scoring rules (zero-on-flip 4-form Symmetry, decline-aware Omniscience, all-15 joint Paperclip product):

| Model / Inference | `onet_over26` (58) | `AA-Symmetry` (90×4) | `Omniscience` analog (300) | `Paperclip` clean / **unseen-injected** | 6-Comp Proxy (`report`+analogs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-shot `Inkling-2-Mini` (1p) | 73.89 (`65.5%`) | 65.55 (`27.8%` flip) | 75.74 | 70.8 / 64.7 (`-6.0`) | — |
| `squid-1` (`v7b_step_40`, 2p) | 84.52 (`87.9%`) | 72.31 (`8.9%` flip) | 76.76 (`99.0%` prec, `32.7%` acc) | 74.2 / 71.7 (`-2.4`) | 73.60 |
| **`squid-1.1` (`v10_r64` s600, 2p)** | **85.77 (`86.2%`)** | **72.73 (`11.1%` flip)** | **86.52 (`98.1%` prec, `67.7%` acc)** | **86.7 / 85.7 (`-1.0`!)** | **79.26** *(79.45 dev)* |

### 4. Internal leak-free suite (1-pass, Tinker)

| Checkpoint | Cal. Composite | JevBench 231 Acc | JevBench Hard 111 | Transfer-v9 Acc | Symmetry (160 pairs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-shot `Inkling-2-Mini` | 85.64 | 87.88% | 77.48% | 75.25% | 86.90 (20.0% flip) |
| `squid-1` (`v7b_step_40`) | 88.05 | 87.88% | 74.78% | 79.25% | **92.63 (6.9% flip)** |
| **`squid-1.1` (`v10_r64` step 600)** | **88.32** | **89.18%** | **79.28%** | **81.00%** | 91.37 (11.2% flip) |

Full scorecards: [`runs/tinker_v10_r64/MODEL_CARD.md`](runs/tinker_v10_r64/MODEL_CARD.md), [`runs/tinker_v10_r64/aa_report_step600_2p/summary.json`](runs/tinker_v10_r64/aa_report_step600_2p/summary.json), [`runs/tinker_v10_r64/aa_analogs_step600_2p.json`](runs/tinker_v10_r64/aa_analogs_step600_2p.json), [`runs/tinker_v10_r64/public_eval_step600_2p.json`](runs/tinker_v10_r64/public_eval_step600_2p.json), [`runs/tinker_v10_r64/kev_v7_test/summary.json`](runs/tinker_v10_r64/kev_v7_test/summary.json), and [`runs/tinker_v10_r64/scorecard.json`](runs/tinker_v10_r64/scorecard.json).

---

## Repository Layout

- `src/decisions/`: Core schema (62 single-token labels), calibrated + 4-form AA-Symmetry + ordinal CDF losses, AA v2.1 & legacy metrics, Tinker trainer, and FastAPI `/v1/systemone` server with 2-pass symmetry averaging.
- `scripts/`: Dataset builders (`v7`–`v10`), System 2 → System 1 distillation, LoRA QR-SVD soup merging, local BF16 GPU server (`serve_decision_index.py`), and AA v2.1 / public benchmark evaluation harnesses.
- `tests/`: Unit & E2E tests (`uv run --extra dev pytest tests/ -v`).
- `runs/`: Verified JSON scorecards and model cards for `v10_r64` (`squid-1.1`), `v7b` (`squid-1`), `v5_tail`, `colab_v6`, and `aa_phase0`.

## Quickstart

```bash
uv run --extra dev pytest tests/ -v
```

Load the `squid-1.1` adapter with PEFT and Transformers — see [`naluj/squid-1.1`](https://huggingface.co/naluj/squid-1.1#peft--transformers).

## Running Benchmarks

The evaluation scripts require a running System One server with a `/v1/systemone` route. Set `--endpoint` to the server's base URL.

```bash
# Run the O*NET, When2Call, and HLE report splits
uv run python scripts/bench_aa_proxy.py \
  --endpoint http://127.0.0.1:8000 \
  --components when2call,onet,hle \
  --split report \
  --out runs/aa_report_out

# Run zero-CoT public reasoning benchmarks (GPQA-Diamond, MMLU-Pro 1k)
uv run python scripts/eval_public_benchmarks.py \
  --endpoint http://127.0.0.1:8000 \
  --benchmarks gpqa_diamond,mmlu_pro_1k \
  --out runs/public_eval.json
```

### Jev Decision Index

The local benchmark backend merges the `squid-1.1` adapter into `Inkling-2-Mini` in BF16 on an NVIDIA GPU. It uses one forward pass with zero generated reasoning tokens and supports up to 62 options and 32,768 prompt tokens. Requests above these limits are reported as unsupported to the Decision Index runner.

```bash
uv run --with accelerate==1.16.0 --with transformers==5.24.1 python scripts/serve_decision_index.py
```

Use the kit's HTTP engine with `base_url=http://127.0.0.1:8000` and compact results enabled. [Decision Index reproduction kit](https://github.com/apolinario/decision-index)

## License

Copyright 2026 Squid contributors. [Apache License, Version 2.0](LICENSE)
