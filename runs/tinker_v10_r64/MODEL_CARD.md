---
license: apache-2.0
library_name: peft
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: adapter
pipeline_tag: text-classification
language:
  - en
datasets:
  - nvidia/When2Call
  - nvidia/Aegis-AI-Content-Safety-Dataset-2.0
tags:
  - decision-model
  - classification
  - calibration
  - routing
  - guardrails
  - lora
  - peft
  - moe
---

# squid-1.1

![squid-1.1 Overall Decision Index](../../assets/overall_decision_index.png)

`squid-1.1` (`v10_r64`, step 600) is an open-weights, calibrated **System One decision model** post-trained from scratch as a rank-64 LoRA adapter on [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B total / 3.4B active looped-MoE).
Given a state, a question, and candidate options, it returns calibrated probabilities over every valid option in a **single forward pass at `effort=0.0`**, without generating chain-of-thought tokens.

Compared to [`squid-1`](https://huggingface.co/naluj/squid-1) (`v7b_step_40`, rank-16), `squid-1.1` delivers major gains on tool routing, factual self-knowledge, long-document rubric extraction, and unseen prompt-injection robustness:

- **73.54** weighted average across all 3 public-derived AA Decision Index v2.1 components on the held-out `report` split (**73.74** with full 509-item HLE; **79.26** full 6-component local proxy, **+5.66** over `squid-1`; 0 train–eval overlaps).
- **When2Call (`report`)**: **94.59** (**+6.47** over `squid-1`), with `request_for_info` **97.55**, `cannot_answer` **96.31**, and `tool_call` **90.83**.
- **Omniscience analog (`n=300`)**: **86.52** (**+9.76** over `squid-1`) — accuracy more than doubled (`32.7% → 67.7%`) while maintaining **98.1%** answer precision (`203/207`).
- **Paperclip analog & unseen prompt injections**: **86.53** (**+12.75** over `squid-1`, `85.0%` all-15 pass rate) with the clean-vs-injected drop cut to **-1.02** (`86.70` clean vs `85.68` on 100% held-out injection templates).

## Model Details

| Model | Parameters | Description |
|---|---|---|
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 26.4B (3.4B active) | Looped-MoE base model (Apache 2.0) |
| **[`squid-1.1`](https://huggingface.co/naluj/squid-1.1)** | 26.4B (3.4B active) | Rank-64 LoRA adapter for calibrated single-pass decisions |

- **Inputs**: text states (structured or free-form) and up to 62 options via single-token ASCII labels (`A–Z`, `a–z`, `0–9`)
- **Adapter**: PEFT LoRA (`r=64`, all linear layers)
- **Inference**: single forward pass at `effort=0.0`; optional 2-pass parallel option-order averaging for stronger symmetry and calibration
- **Max sequence length**: up to 32,768–65,536 tokens (middle-out truncation in serving preserves both state prefix and question/options)

## How to Use

### Request format (`/v1/systemone`)

The [serving wrapper](https://github.com/naluj/squid-1.1) exposes a drop-in `/v1/systemone` API. A request carries one `state` and any number of `questions`:

```python
questions = {
    "refund": {
        "type": "noul",
        "instructions": "Is the customer asking for a refund?",
    },
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {
            "billing": "Charges, refunds, invoices",
            "technical": "App or site faults",
            "fraud": "Suspected unauthorised use",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this?",
        "criteria": ["Can wait", "Today", "Blocking the customer now"],
    },
}
request = {
    "state": "I was charged twice this month, please refund one of them.",
    "questions": questions,
}
```

| `type` | `criteria` | answer fields |
|---|---|---|
| `noul`: yes or no | optional | `noul`: `P(yes)` |
| `choice`: one of named options | `{name: description}` or `options` | `choice`, `probabilities` |
| `score`: ordered levels | list of levels, lowest first | `score`, `probabilities` |

### PEFT / Transformers

```python
import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from peft import PeftModel

base_id = "thinkingmachines/Inkling-2-Mini"
adapter_id = "naluj/squid-1.1"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForMultimodalLM.from_pretrained(
    base_id,
    dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, adapter_id).eval()
```

See [github.com/naluj/squid-1.1](https://github.com/naluj/squid-1.1) for the exact `effort=0.0` prompt renderer, FastAPI server (`scripts/serve.py` and `scripts/serve_decision_index.py`), and benchmark harnesses.

### Calibration

Convert valid option-token logits to calibrated probabilities via per-type temperature scaling `p = softmax(logits / T)` (fit on a held-out 640-item calibration split; also stored in `calibration_checkpoint.json`):

| Decision type | `choice` | `score` | `noul` | `default` |
|---|---:|---:|---:|---:|
| Temperature `T` | `0.88894` | `0.81411` | `1.01255` | `0.88375` |

For best symmetry and Brier calibration, score the original and reversed option orders in parallel and average aligned probabilities: `0.5 * (p_orig + p_rev[::-1])`.

## Performance

### Same-Scale Local Proxy Comparison vs. Frontier Decision Models

All 6 models (`d1.3-ultra`, `squid-1.1`, `Jev 1.14`, `Gemini Dec 1`, `squid-1`, and `GPT-6 Luna`) were evaluated on the exact same held-out `report` splits (`EvalSafe-O*NET`, `When2Call`, `HLE-MultiChoice v1.1`) and local dev analogs (`AA-Paperclip`, `AA-Omniscience`, `AA-Symmetry`) with **0 failures**:

![AA-Paperclip comparison](../../assets/aa_paperclip.png)

![AA-Omniscience comparison](../../assets/aa_omniscience.png)

![When2Call comparison](../../assets/when2call.png)

### AA Decision Index v2.1 — Public-Component Proxy

Evaluated locally across all 3 public-derived index components (40% of total index weight, **0 failures**, **0 / 47,024 train–eval overlaps**) with 2-pass symmetry averaging on the frozen held-out `report` split (`n=5,312`):

| Benchmark (Index Weight) | `squid-1` (`v7b` s40) | **`squid-1.1` (`v10` s600)** | Delta | Breakdown (`squid-1.1`) |
|---|---:|---:|---:|---|
| EvalSafe-O\*NET-AA (15%) | **87.57** | 87.06 | -0.51 | `n=3,272` · `noul` 93.45, `choice` **83.43**, `score` 76.80 |
| When2Call (10%) | 88.12 | **94.59** | **+6.47** | `n=1,775` · `request_for_info` **97.55**, `cannot_answer` **96.31**, `tool_call` **90.83** |
| HLE-MultiChoice v1.1 (15%) | **47.75** *(n=509)* | 45.99 *(report, n=265)* / 46.52 *(full, n=509)* | -1.23 *(509)* | `69.4%` decline (`71.5%` on 509) |
| **3-Component Weighted Proxy (40%)** | 72.77 | **73.54** *(73.74 w/ 509 HLE)* | **+0.77** *(+0.96)* | **Local proxy — not an official AA leaderboard score** |

### Zero-CoT Public Benchmarks

Single-forward-pass (`effort=0.0`, zero generated tokens) accuracy, calibration, and selective-escalation metrics on untouched public benchmarks (**0 train–eval overlaps**):

| Benchmark | `n` | Accuracy | Brier | ECE | Error AUROC | Top-80% Acc |
|---|---:|---:|---:|---:|---:|---:|
| GPQA-Diamond (2-pass) | 198 | 45.5% | 0.6136 | 0.0687 | 0.756 | 50.0% |
| MMLU-Pro 1k (2-pass) | 1,000 | **62.9%** | **0.5009** | **0.0759** | **0.811** | **70.6%** |
| Kev `decision-v7/test` (1-pass) | 1,324 | 80.8% | 0.2617 *(0.2602 raw)* | 0.0410 *(0.0244 raw)* | 0.833 | 88.4% |

### Private AA Analogs, Symmetry & Internal Suite

| Suite | Base (`Inkling-2-Mini`) | `squid-1` (`v7b` s40) | **`squid-1.1` (`v10` s600)** | Notes |
|---|---:|---:|---:|---|
| Paperclip analog (60 docs × 15q) | 70.8 / 64.7 | 73.78 (-2.4 inj) | **86.53 (-1.0 inj)** | `85.0%` all-15 pass · `86.70` clean / `85.68` unseen-injected |
| Omniscience analog (`n=300`) | 75.74 | 76.76 | **86.52** | `67.7%` acc, `31.0%` decline, `98.1%` precision (203/207) |
| AA-Symmetry analog (90 × 4 forms) | 65.55 (27.8% flip) | 72.31 (8.9% flip) | **72.73** (11.1% flip) | `3.3%` flip on Aegis 2.0 safety |
| O\*NET `>26` options (`n=58`) | 73.89 (65.5%) | 84.52 (87.9%) | **85.77** (86.2%) | 0 failures |
| JevBench 231 (1-pass) | 87.9% (Hard 77.5%) | 87.9% (Hard 74.8%) | **89.2% (Hard 79.3%)** | `0.1619` Brier, `90.54` AA |
| Transfer-v9 unseen (1-pass) | 75.3% | 79.3% | **81.0%** | `88.32` overall internal composite |

## Training

- **Data (`data_v10i`)**: 23,004 paired/grouped records (47,024 datums, **0** leaks across all eval splits and **0** held-out eval injection strings) spanning:
  - Surgical `When2Call` routing (`5,404` records prioritizing natural `tool_call` vs `request_for_info` pairs + schema-aware optional-parameter distractors)
  - Self-knowledge abstention & decline-enabled borderline 4-form symmetry groups (`2,630` records mined via zero-shot `Inkling-2-Mini` consistency)
  - 8-domain synthetic Paperclip long-doc rubrics + real long-doc reading/legal/finance tasks + 800 document-native clean-vs-injected invariance pairs using strictly training-only injection templates
  - `Aegis 2.0` 4-form safety invariance (`1,200` records), clean `score`/`noul` calibration anchors (`600`), multi-option `choice` (`500`, up to 20 options), and non-eval STEM MCQ replay (`500`).
- **Objective**: Candidate-normalized cross-entropy + proper Brier score (`1.0`) + 4-form AA-Symmetry loss (`1.0`, margin-spread weight `0.75`) + ordinal CDF loss for `score` decisions (`0.30`) + vocabulary-mass anchor (`0.05`), followed by held-out per-type temperature calibration.
- **Recipe**: From-scratch rank-64 LoRA trained for 600 steps (`batch_size=24`, `lr=4.5e-5` cosine, `max_seq_len=12288`) on Tinker free tier (`thinkingmachines/Inkling-2-Mini:peft:65536:free`).

## Limitations

- Tuned specifically for single-token decision prompting at `effort=0.0`; free-form text generation and non-zero reasoning effort are untested.
- Compared to `squid-1`, zero-CoT accuracy is slightly lower on GPQA-Diamond (`50.0% → 45.5%`), HLE-MultiChoice (`47.75 → 46.52`), and `decision-v7/test` (`82.6% → 80.8%`), trading a small amount of raw zero-CoT science/NLU accuracy for much stronger tool routing, abstention precision, and long-doc/prompt-injection robustness.
- Local AA proxy and analog numbers are independent evaluations with approximated prompts, not official Artificial Analysis leaderboard scores (`AA-Paperclip`, `AA-Omniscience-Decision`, and `AA-Symmetry` forms are private).

## License

`squid-1.1` is fine-tuned from [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and released under the [Apache License 2.0](LICENSE).

## Attribution

Base model: `Inkling-2-Mini` by Thinking Machines, licensed under the Apache License 2.0. This adapter modifies the base model via LoRA fine-tuning and is not affiliated with or endorsed by Thinking Machines or Artificial Analysis.
