---
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
  - lora
  - peft
  - tinker
  - decision-model
  - calibration
  - classification
model-index:
  - name: inkling2-decision-v5-tail-step-50
    results:
      - task:
          type: multiple-choice
          name: System One decisions
        dataset:
          name: JevBench (231 public tasks)
          type: jevbench-231
        metrics:
          - type: accuracy
            value: 88.31
          - type: brier
            value: 0.1634
      - task:
          type: multiple-choice
          name: System One decisions (held-out transfer)
        dataset:
          name: Transfer-v9 (400 items)
          type: transfer-v9
        metrics:
          - type: accuracy
            value: 79.75
          - type: brier
            value: 0.2615
---

# Inkling-2-Mini Decision: v5_tail step 50

A rank-16 LoRA adapter for [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) that turns it into a calibrated **System One decision model**. You give it a state, a question and a set of lettered options. It answers in a **single forward pass**: the next token after the prompt is the chosen option letter. Calibrated probabilities come from the softmax over the option-letter logits.

It handles three decision types:

| Type     | What it does                                              |
|----------|-----------------------------------------------------------|
| `choice` | Pick the single best option from a list                   |
| `noul`   | Judge a statement or condition true or false, with an abstain option for "unknowable" |
| `score`  | Rate on an ordered scale                                  |

This is the best overall checkpoint from the project's v5 phase (calibrated composite **88.52**).

## Adapter details

| Field             | Value                                   |
|-------------------|-----------------------------------------|
| Base model        | `thinkingmachines/Inkling-2-Mini` (Apache 2.0) |
| Method            | LoRA, `r=16`, `lora_alpha=32`, dropout 0, `target_modules=all-linear` |
| Format            | PEFT (`adapter_model.safetensors`, ~742 MB) |
| Trained on        | Tinker (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) |
| Inference effort  | `effort=0.0` (no thinking tokens)       |

> **Note:** `adapter_config.json` lists `base_model_name_or_path` as the Tinker model name (`thinkingmachines/Inkling-2-Mini:peft:65536:free`). When you load the adapter outside Tinker, load the base model from `thinkingmachines/Inkling-2-Mini` yourself and attach the adapter to it, as shown below.

## Prompt format

The model was trained and evaluated on this exact prompt, using the Inkling `tml_v0` chat format at effort 0:

```
<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>You are a calibrated System One decision model. Evaluate the provided state and question carefully, then output ONLY the single option letter corresponding to the best answer. Do not explain.

State:
{state}

Question ({decision_type}): {question}

Criteria:            <- optional
- {key}: {value}

Options:
A: {option 1}
B: {option 2}
...

{type instruction} Output ONLY one letter from [A, B, ...].<|end_message|><|message_model|><|content_text|>
```

`{type instruction}` is one of:
- `choice`: `Select the single best option.`
- `noul`: `Evaluate whether the statement/condition is true or false.`
- `score`: `Rate on the ordered scale below.`

Leave out the `State:` block when there is no state, and the `Criteria:` block when there are no criteria.

## Calibration

Turn the option-letter logits into probabilities with a per-type temperature softmax, `p = softmax(logits / T)`. The temperatures were fitted on a held-out 600-item calibration split that was never trained on:

| Type      | T       |
|-----------|---------|
| `choice`  | 0.93371 |
| `score`   | 0.90763 |
| `noul`    | 0.88480 |
| default   | 0.91268 |

## Usage

### With PEFT / Transformers

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "thinkingmachines/Inkling-2-Mini"
adapter_id = "naluj/inkling2-decision-v5-tail-step-50"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)  # private repo: pass token=... or log in first

prompt = ...  # rendered exactly as in "Prompt format" above
letters = ["A", "B", "C"]
letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in letters]

ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.no_grad():
    logits = model(**ids).logits[0, -1, letter_ids].float()
probs = torch.softmax(logits / 0.93371, dim=-1)  # T for "choice"
print(dict(zip(letters, probs.tolist())))
```

Each option letter (`A` to `Z`) is a single token in Inkling-2-Mini's vocabulary.

### On Tinker

The same weights are stored on Tinker:

- sampler: `tinker://d40cad65-d387-5ae5-bdd3-bd26877cecdc:train:0/sampler_weights/inkling2_decision_v5_tail_step_50`
- state: `tinker://d40cad65-d387-5ae5-bdd3-bd26877cecdc:train:0/weights/inkling2_decision_v5_tail_step_50`

## Training

The adapter was built in several stages, all on Tinker:

1. **v1 to v4:** supervised fine-tuning on decision data with a combined loss: cross-entropy, Brier score, a symmetry Jensen-Shannon term between option-order-permuted twins, and a small vocabulary-anchor term.
2. **v5 (System 2 to System 1 distillation):** 2,250 hard examples were mined from the v4 data with the v4 step-100 model (65.6% of them were wrong at that point). The larger `Inkling-2-Small` (effort 0.5, K=4) then labeled them as a teacher, together with oracle-verified "unknowable" and "buried-needle" twins. The resulting `data_v5` has 4,935 records: 2,935 distilled items and 2,000 clean v4 replay anchors, with 2,220 symmetry pairs. Training resumed from v4 step 100 at lr 2.5e-5 (cosine over 150 steps), batch 32.
3. **v5_tail (this checkpoint):** a low-LR polish resumed from v5 step 100. It ran 50 steps at lr 8e-6, batch 32, with loss = CE + 1.35·Brier + 0.55·Symmetry-JS + 0.05·Anchor.

## Evaluation

All eval splits were screened against the training data for overlaps and are identical across runs. Each answer comes from one forward pass at effort 0. The numbers below are after calibration.

| Benchmark                       | n   | Accuracy | Brier  | ECE    | AA Decision Score |
|---------------------------------|-----|----------|--------|--------|-------------------|
| JevBench 231 (all)              | 231 | 88.31%   | 0.1634 | 0.0436 | 90.07             |
| JevBench Original tier          | 72  | 100.0%   |        |        |                   |
| JevBench Easy tier              | 48  | 100.0%   |        |        |                   |
| JevBench Hard tier              | 111 | 75.68%   |        |        |                   |
| Transfer-v9 (held-out transfer) | 400 | 79.75%   | 0.2615 | 0.0160 | 83.34             |

**Option-order symmetry** (160 permuted pairs): symmetry score 93.31, mean total variation 0.067. In 5.0% of pairs the top answer changes when the option order is shuffled.

Transfer-v9 subsets with high accuracy: composition_holdout 100%, contrastive 100%, unknowable_control 97.0%, sciq 97.0%, paws 93.9%, qnli 90.9%. The weakest subset is mmlu_pro at 57.6%.

Progression across this project (calibrated composite):

| Checkpoint          | Composite | JevBench 231 | Transfer-v9 | Symmetry (flip rate) |
|---------------------|-----------|--------------|-------------|----------------------|
| Zero-shot base      | 85.64     | 87.88%       | 75.25%      | 86.90 (20.0%)        |
| v2 step 90          | 88.63     | 89.18%       | 82.00%      | 91.66 (7.5%)         |
| v5 step 100         | 88.26     | 89.18%       | 78.50%      | 92.73 (4.4%)         |
| **v5_tail step 50** | **88.52** | 88.31%       | 79.75%      | **93.31 (5.0%)**     |

The v2 step-90 checkpoint has a slightly higher composite, but it was never saved in an exportable format. This one is the best checkpoint that has been exported.

## Limitations

- The adapter is tuned for one prompt format and a single-letter output. Free-form generation, other prompt formats or non-zero thinking effort are untested and will likely be worse.
- The calibration temperatures above only hold for this prompt format and effort 0.
- Accuracy drops on knowledge-heavy, hard multiple-choice questions (mmlu_pro 57.6%, JevBench Hard 75.7%).
- JevBench, Transfer-v9 and the symmetry set are this project's own eval suites. The scores are not directly comparable to published leaderboards.
