"""Serve the public Squid weights locally for Decision Index evaluation."""

import argparse
import json
import re
from pathlib import Path
from threading import Lock

import torch
from safetensors import safe_open

BASE = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
ADAPTER = "naluj/squid-1.1"
ADAPTER_REVISION = "e35382eefd48ca98b55c9faa3d5830966ffd95a5"
MAX_PROMPT_TOKENS = 32768
ATTENTION_WEIGHTS = {
    "wq_du": "q_proj.linear",
    "wk_dv": "k_proj.linear",
    "wv_dv": "v_proj.linear",
    "wo_ud": "o_proj.linear",
    "wr_du": "relative_position_bias.linear",
    "gate_attn": "o_proj.gate_proj",
}


def target_slice(name, parameters):
    if name == "language_model.lm_head":
        return parameters["lm_head.weight"], True
    match = re.fullmatch(r"language_model\.layers\.(\d+)\.(attn|mlp\.experts)\.(\w+)", name)
    if match is None:
        raise ValueError(f"Unsupported adapter tensor {name}")
    layer, group, tensor = match.groups()
    prefix = f"model.language_model.layers.{layer}."
    if group == "attn":
        return parameters[f"{prefix}self_attn.{ATTENTION_WEIGHTS[tensor]}.weight"], False
    if tensor == "w2":
        return parameters[f"{prefix}mlp.experts.down_proj"], False
    # The Transformers loader puts the gate and up experts in adjacent slices.
    gate, up = parameters[f"{prefix}mlp.experts.gate_up_proj"].chunk(2, dim=1)
    return {"w1": gate, "w3": up}[tensor], False


def adapter_plan(shapes, parameters, rank):
    a_suffix = ".lora_A.weight"
    b_suffix = ".lora_B.weight"
    plan = []
    remaining = set(shapes)
    for a_key in sorted(shapes):
        if not a_key.endswith(a_suffix):
            continue
        prefix = a_key.removesuffix(a_suffix)
        b_key = prefix + b_suffix
        target, unpad_vocab = target_slice(prefix, parameters)
        a, b = shapes[a_key], shapes[b_key]
        dimensions_ok = (
            len(a) == len(b) == len(target.shape)
            and a[-2:] == (rank, target.shape[-1])
            and b[-1] == rank
            and (b[-2] >= target.shape[-2] if unpad_vocab else b[-2] == target.shape[-2])
            and torch.broadcast_shapes(a[:-2], b[:-2]) == target.shape[:-2]
        )
        if not dimensions_ok:
            raise ValueError(f"Incompatible shapes for {prefix}: {a} and {b} → {tuple(target.shape)}")
        plan.append((a_key, b_key, target))
        remaining.difference_update((a_key, b_key))
    if remaining or not plan:
        raise ValueError(f"Unexpected or missing adapter tensors: {sorted(remaining)}")
    return plan


@torch.no_grad()
def merge_adapter(model, adapter_path, adapter_config):
    parameters = dict(model.named_parameters())
    rank = int(adapter_config["r"])
    scale = float(adapter_config["lora_alpha"]) / rank
    with safe_open(adapter_path, framework="pt", device="cpu") as adapter:
        shapes = {key: tuple(adapter.get_slice(key).get_shape()) for key in adapter.keys()}
        plan = adapter_plan(shapes, parameters, rank)
        for a_key, b_key, target in plan:
            a = adapter.get_tensor(a_key).to(device=target.device, dtype=torch.float32)
            b = adapter.get_tensor(b_key).to(device=target.device, dtype=torch.float32)
            if target.ndim == 2:
                for start in range(0, target.shape[0], 4096):
                    end = min(start + 4096, target.shape[0])
                    target[start:end].add_(b[start:end] @ a, alpha=scale)
            else:
                for start in range(0, target.shape[0], 8):
                    end = min(start + 8, target.shape[0])
                    a_block = a if a.shape[0] == 1 else a[start:end]
                    b_block = b if b.shape[0] == 1 else b[start:end]
                    target[start:end].add_(b_block @ a_block, alpha=scale)
    return len(plan)



def load_app():
    from fastapi import HTTPException
    from huggingface_hub import hf_hub_download
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from transformers import AutoModelForMultimodalLM

    from decisions.metrics import TemperatureCalibrator
    from decisions.schema import EXTENDED_OPTION_LABELS
    from decisions.server import create_app
    from decisions.train_tinker import DEFAULT_MODEL, build_inkling_prompt_tokens

    if not torch.cuda.is_available():
        raise RuntimeError("The Decision Index backend requires an NVIDIA CUDA GPU.")

    weight_path = hf_hub_download(ADAPTER, "adapter_model.safetensors", revision=ADAPTER_REVISION)
    config_path = hf_hub_download(ADAPTER, "adapter_config.json", revision=ADAPTER_REVISION)
    calibration_path = hf_hub_download(
        ADAPTER, "calibration_checkpoint.json", revision=ADAPTER_REVISION
    )
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))

    model = AutoModelForMultimodalLM.from_pretrained(
        BASE,
        revision=BASE_REVISION,
        token=False,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model.eval()
    merge_adapter(model, weight_path, config)

    tokenizer = get_tokenizer(DEFAULT_MODEL)
    renderer = get_renderer(model_info.get_recommended_renderer_name(DEFAULT_MODEL), tokenizer)
    option_ids = {}
    for label in EXTENDED_OPTION_LABELS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Option label {label!r} is not a single token.")
        option_ids[label] = ids[0]

    inference_lock = Lock()

    @torch.inference_mode()
    def scorer(example):
        ids = build_inkling_prompt_tokens(renderer, example, max_seq_len=None)
        if len(ids) > MAX_PROMPT_TOKENS:
            raise HTTPException(
                status_code=422,
                detail=f"The maximum context length is {MAX_PROMPT_TOKENS} prompt tokens.",
            )
        example.metadata["prompt_tokens"] = len(ids)
        with inference_lock:
            input_ids = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            values, keys = torch.topk(logits, 20)
            scores = dict(zip(keys.tolist(), values.tolist()))
            floor = values[-1].item() - 2.0
        return [scores.get(option_ids[label], floor) for label in example.letters()]

    return create_app(
        scorer,
        TemperatureCalibrator(calibration["temperatures"]),
        model_id="squid-1.1",
        reject_excess_options=True,
    )


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(load_app(), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
