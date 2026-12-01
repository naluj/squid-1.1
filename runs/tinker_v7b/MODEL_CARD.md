---
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: adapter
library_name: peft
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
datasets:
  - nvidia/When2Call
  - nvidia/Aegis-AI-Content-Safety-Dataset-2.0
tags:
  - inkling-2-mini
  - inkling2_loop
  - moe
  - lora
  - peft
  - tinker
  - distillation
  - decision-model
  - calibration
  - classification
  - system-one
model-index:
  - name: squid-1
    results:
      - task:
          type: multiple-choice
          name: System One decisions (AA proxy, held-out report split)
        dataset:
          name: EvalSafe-O*NET-AA (held-out report split, n=3,272)
          type: evalsafe-onet-aa-report
        metrics:
          - type: aa_decision_score
            value: 87.57
          - type: accuracy
            value: 85.76
      - task:
          type: multiple-choice
          name: Tool-calling routing (AA proxy, held-out report split)
        dataset:
          name: When2Call (held-out report split, n=1,775)
          type: when2call-report
        metrics:
          - type: aa_decision_score
            value: 88.12
          - type: accuracy
            value: 85.97
      - task:
          type: multiple-choice
          name: Unknown-abstention decision making (AA proxy)
        dataset:
          name: HLE-MultiChoice v1.1 (cais/hle, n=509)
          type: hle-multichoice-v1.1
        metrics:
          - type: aa_decision_score
            value: 47.75
      - task:
          type: multiple-choice
          name: Zero-CoT graduate science reasoning
        dataset:
          name: GPQA-Diamond (n=198)
          type: gpqa-diamond
        metrics:
          - type: accuracy
            value: 50.00
          - type: ece
            value: 0.072
      - task:
          type: multiple-choice
          name: Zero-CoT 10-option reasoning
        dataset:
          name: MMLU-Pro 1k (n=1,000)
          type: mmlu-pro-1k
        metrics:
          - type: accuracy
            value: 62.20
          - type: auroc_error_detection
            value: 0.8017
      - task:
          type: multiple-choice
          name: Calibrated NLU decisions (11 tasks)
        dataset:
          name: Kev decision-v7/test (n=1,324)
          type: kev-decision-v7-test
        metrics:
          - type: accuracy
            value: 82.63
          - type: ece
            value: 0.0254
          - type: auroc_error_detection
            value: 0.834
      - task:
          type: multiple-choice
          name: System One decisions
        dataset:
          name: JevBench (231 public tasks)
          type: jevbench-231
        metrics:
          - type: accuracy
            value: 87.88
          - type: brier
            value: 0.1714
---

# Squid (`squid-1`)

![squid-1 benchmark scorecard](assets/benchmark_scorecard.png)

An open-weights, calibrated **System One decision model** built as a rank-16 LoRA adapter for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0, 26.4B total / 3.4B active looped-MoE) for **~\$5.26 total training spend**.

- **Code, evals, and full training pipeline:** [github.com/naluj/squid](https://github.com/naluj/squid)
- **Checkpoint:** `v7b_step_40` (Apache 2.0 PEFT `adapter_model.safetensors`, ~742 MB)

Given a state, a question, and candidate options (up to 62 single-token ASCII labels `A–Z`, `a–z`, `0–9`), Squid outputs calibrated probabilities over the valid options in a **single forward pass at `effort=0.0`** (no chain-of-thought tokens at inference time). It handles `choice`, `noul` (true/false with abstention), and `score` (ordered scale) decisions.

## Benchmarks (`v7b_step_40`)

### Held-out public AA Decision Index v2.1 proxies (40% of index weight, 2-pass symmetry averaging)

Measured across all 3 public-derived AA components on our frozen untouched held-out `report` splits (`EvalSafe-O*NET-AA`, `When2Call`) and the full public MCQ split (`HLE-MultiChoice v1.1`), **5,556 items, 0 failures, 0 overlaps across 121,088 training examples** in `data` v1–v7b:

| Component (AA Weight) | `v5_tail` (1-pass) | **`squid-1` (`v7b_step_40`, 2-pass)** | Delta | Breakdown |
| :--- | :---: | :---: | :---: | :--- |
| **EvalSafe-O\*NET-AA** (`15%`, `n=3,272`) | 86.01 *(58 failed)* | **87.57** *(0 failed)* | **+1.56** | `noul` 93.79, `choice` 81.66 (+5.84), `score` 78.63 (+1.49) |
| **When2Call** (`10%`, `n=1,775`) | 79.86 | **88.12** *(0 failed)* | **+8.26** | `cannot_answer` 85.10 (+22.70), `request_for_info` 95.49 (+4.13), `tool_call` 86.09 |
| **HLE-MultiChoice v1.1** (`15%`, `n=509`) | - | **47.75** *(0 failed)* | - | `60.9%` decline rate, `mean_top_p = 0.275` |
| **2-Component Weighted Proxy (`25%`)** | 83.55 | **87.79** | **+4.24** | O\*NET + When2Call |
| **3-Component Weighted Proxy (`40%`)** | - | **72.77** | - | O\*NET + When2Call + HLE-MultiChoice v1.1 |

### Zero-CoT external public benchmarks (0 train-eval overlaps)

Single-forward-pass (`effort=0.0`, zero chain-of-thought tokens) decision accuracy, calibration, and selective-escalation performance:

| Benchmark | `n` | Accuracy | Calibration (Brier / ECE) | Error-Detect AUROC | Top-80% Confident Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPQA-Diamond** *(4-opt, 2-pass)* | 198 | **50.00%** | 0.6079 / 0.0720 | 0.7353 | **55.06%** |
| **MMLU-Pro 1k** *(10-opt, 2-pass)* | 1,000 | **62.20%** | 0.5136 / 0.0881 | **0.8017** | **70.13%** |
| **Kev `decision-v7/test`** *(11-task NLU, 1-pass)* | 1,324 | **82.63%** | **0.2457 / 0.0254** | **0.8340** | **89.71%** |

*(On `decision-v7/test`, escalating the lowest-confidence 20% tail catches 52.6% of all errors, lifting kept accuracy to 89.71% and oracle-escalated accuracy to 91.77%.)*

### Private AA v2.1 dev analogs & legacy leak-free suite

![squid-1 post-training impact and calibration](assets/post_training_impact.png)

- **AA-Symmetry analog (90 × 4 forms, zero-on-flip rule):** `72.31` (`8.9%` flip; **`0%` safety flip** on Aegis 2.0, `3.3%` flip on When2Call), up from `63.63` (`17.8%` flip) on `v5_tail` 1-pass.
- **Omniscience analog (`AA-Omniscience-Public-v1.1`, 300 items, decline-aware):** `76.76` with **99.0% answer precision** (`98/99` answered items correct, `67%` decline rate).
- **Unseen prompt-injection resistance (100% held-out templates):** Paperclip clean-vs-injected drop cut **>4×** (`-10.5 → -2.4`, `71.74` injected score).
- **Internal leak-free suite (Tinker 1-pass):** Calibrated composite **88.05**, JevBench 231 **87.88%** (Hard 74.78%, Brier 0.1714), Transfer-v9 **79.25%**, Symmetry (160 pairs) **92.63**.

## Calibration

Turn the option-label logits into calibrated probabilities via per-type temperature softmax `p = softmax(logits / T)` (fitted strictly on held-out `calibration.jsonl` with AA's top-option `aa_score` objective):

| Decision Type | `T` |
| :--- | :---: |
| `choice` | `1.08474` |
| `score` | `1.11195` |
| `noul` | `0.93600` |
| `default` | `1.06966` |

For best symmetry and Brier calibration, run **2-pass parallel option-order averaging** (score original option order and reversed option order in parallel, then average aligned probabilities: `0.5 * (p_orig + p_rev[::-1])`).

## Usage (PEFT / Transformers)

```python
import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from peft import PeftModel

base_id = "thinkingmachines/Inkling-2-Mini"
adapter_id = "naluj/squid-1"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForMultimodalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)
model.eval()
```

See [github.com/naluj/squid](https://github.com/naluj/squid) for the exact `tml_v0` effort-0 prompt renderer, 2-pass symmetry FastAPI server (`scripts/serve.py`), and evaluation scripts.

> **Note:** `adapter_config.json` lists `base_model_name_or_path` as the Tinker model string (`thinkingmachines/Inkling-2-Mini:peft:65536:free`). Outside Tinker, load `thinkingmachines/Inkling-2-Mini` directly and attach this adapter.

## Training Summary

1. **v1–v4:** Supervised decision fine-tuning on `Inkling-2-Mini` with `CE + Brier + Symmetry-JS + Vocab-Mass Anchor`.
2. **v5 & v5_tail:** System 2 → System 1 active hard-example distillation from `Inkling-2-Small` (`effort=0.5`, `K=4`, ~\$5.26 total spend) + low-LR polish.
3. **v7b (`squid-1`, this checkpoint):** Resumed from `v5_tail_step_50` on `data_v7b` (7,202 leak-free records: balanced `When2Call` train routing, `$0`-mined self-knowledge explicit-decline MCQs, `Aegis 2.0` 4-form safety invariance, `2,500` clean `v5` replay anchors, and 400 clean-vs-injected prompt-injection invariance pairs using 18 disjoint training-only templates) trained with our **4-form AA-Symmetry group loss** (`JS + margin-spread penalty`, `lr=2.0e-5`, `sym_w=0.75`, `brier_w=1.35`, `step_40`).

## Limitations

- Tuned for single-token decision prompting at `effort=0.0`; free-form generation or non-zero thinking effort is untested.
- Local AA proxy/analog scores are not official Artificial Analysis leaderboard scores (`AA-Paperclip`, `AA-Omniscience-Decision`, and `AA-Symmetry` forms are private/unpublished).
