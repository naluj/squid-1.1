"""Evaluate the saved Inkling-2-Mini adapters on pretokenized legacy prompts."""
import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForMultimodalLM
from decisions.metrics import (
    DecisionPrediction, TemperatureCalibrator, evaluate_predictions, evaluate_symmetry_pairs, softmax_np,
)

MODEL = "thinkingmachines/Inkling-2-Mini"
REV = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
ATTENTION = {
    "wq_du": "q_proj.linear", "wk_dv": "k_proj.linear", "wv_dv": "v_proj.linear",
    "wo_ud": "o_proj.linear", "wr_du": "relative_position_bias.linear", "gate_attn": "o_proj.gate_proj",
}


def apply_adapter(model, directory):
    cfg = json.loads((directory / "adapter_config.json").read_text())
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32 and not cfg["use_rslora"] and not cfg["rank_pattern"]
    scale = cfg["lora_alpha"] / cfg["r"]
    with safe_open(directory / "adapter_model.safetensors", framework="pt") as state:
        used = set()
        def add(target, name, unpad=False):
            ak, bk = [f"{name}.lora_{x}.weight" for x in ("A", "B")]
            a = state.get_tensor(ak).to(target.device)
            b = state.get_tensor(bk).to(target.device)
            if unpad:
                assert b.shape[0] == model.config.text_config.vocab_size
                b = b[:target.shape[0]]
            assert a.shape[-2] == b.shape[-1] == cfg["r"]
            assert target.shape[-2:] == (b.shape[-2], a.shape[-1])
            assert target.dtype == torch.bfloat16
            if a.ndim == 3:
                assert {a.size(0), b.size(0)} == {1, target.size(0)}
                a, b = a.expand(target.size(0), -1, -1), b.expand(target.size(0), -1, -1)
                for i in range(0, target.size(0), 4):
                    sl = slice(i, i + 4)
                    target[sl].copy_(target[sl].float().baddbmm_(b[sl].float(), a[sl].float(), alpha=scale))
            else:
                for i in range(0, b.size(0), 4096):
                    sl = slice(i, i + 4096)
                    target[sl].copy_(target[sl].float().addmm_(b[sl].float(), a.float(), alpha=scale))
            used.update([ak, bk])
        for i, layer in enumerate(model.model.language_model.layers):
            prefix = f"language_model.layers.{i}"
            for exported, hf in ATTENTION.items():
                add(layer.self_attn.get_submodule(hf).weight, f"{prefix}.attn.{exported}")
            experts = layer.mlp.experts
            def expert_weight(key):
                value = getattr(experts, key)
                if value.device.type != "meta":
                    return value
                # Accelerate offloads these two expert tensors to persistent CPU storage.
                store = experts._hf_hook.weights_map
                value = store[key]
                if value.device.type != "cpu" or store[key].data_ptr() != value.data_ptr():
                    raise RuntimeError(f"Expected mutable CPU storage for layer {i} {key}")
                return value
            gate, up = expert_weight("gate_up_proj").chunk(2, dim=1)
            for name, weight in [("w1", gate), ("w3", up), ("w2", expert_weight("down_proj"))]:
                add(weight, f"{prefix}.mlp.experts.{name}")
        add(model.lm_head.weight, "language_model.lm_head", unpad=True)
        assert used == set(state.keys()) and len(used) == 434


def infer(model, batch):
    lens = [len(ex["ids"]) for ex in batch]
    ids = torch.zeros((len(batch), max(lens)), dtype=torch.long, device="cuda")
    for i, ex in enumerate(batch):
        ids[i, :lens[i]] = torch.tensor(ex["ids"], device="cuda")
    ends = torch.tensor(lens, device="cuda") - 1
    mask = torch.arange(ids.shape[1], device="cuda")[None, :] <= ends[:, None]
    # Compute the output head only at each example's last real token.
    hidden = model.model.language_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(batch), device="cuda"), ends]
    logits = model.logit_softcap(model.lm_head(last).float())
    scores = [logits[i, ex["options"]].cpu().tolist() for i, ex in enumerate(batch)]
    if not all(np.isfinite(x).all() for x in scores):
        raise ValueError("Nonfinite option logits")
    return scores


def summarize(preds, perms):
    j, h, t = (evaluate_predictions(p) for p in (preds["jb"], [p for p in preds["jb"] if p.source == "jevbench_hard"], preds["tr"]))
    s = evaluate_symmetry_pairs(preds["a"], preds["b"], perms)
    return dict(composite=round(.4*j["aa_decision_score"] + .35*t["aa_decision_score"] + .25*s["symmetry_score"], 3),
                jevbench_231=j, jevbench_hard=h, transfer_v9=t, symmetry=s)


@torch.inference_mode()
def run(name, root, out, batch_size):
    folder = root / name
    with (folder / "adapter_model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == json.loads((root / "checksums.json").read_text())[name]
    with gzip.open(root / "prompts.json.gz", "rt") as f:
        dataset = json.load(f)
    cfg = AutoConfig.from_pretrained(MODEL, revision=REV)
    # The built-in Inkling checkpoint mappings unpack the original NVFP4/MXFP8 experts to BF16.
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    vram = torch.cuda.get_device_properties(0).total_memory
    device_map = {"": 0}
    if vram < 68 * 2**30:
        import psutil
        # Keep the repeatedly visited middle layers on the GPU where possible.
        expert_bytes = 3 * 128 * 1152 * 2304 * 2
        cpu_layers = max(0, int(np.ceil((57 * 2**30 - vram) / expert_bytes)))
        if cpu_layers > 24 or psutil.virtual_memory().available < cpu_layers * expert_bytes + 7 * 2**30:
            raise RuntimeError("Insufficient combined GPU and host memory for this BF16 run.")
        for i in [*range(6), *range(18, 24), *range(6, 18)][:cpu_layers]:
            device_map[f"model.language_model.layers.{i}.mlp.experts"] = "cpu"
        print("Offloading expert weights for", cpu_layers, "layers", flush=True)
    model, loading = AutoModelForMultimodalLM.from_pretrained(MODEL, revision=REV, config=cfg,
        dtype=torch.bfloat16, device_map=device_map, experts_implementation="grouped_mm",
        output_loading_info=True)
    for field in ("missing_keys", "mismatched_keys", "error_msgs"):
        if loading.get(field):
            raise RuntimeError(f"Base load {field}: {str(loading[field])[:600]}")
    model.eval()
    smoke = dataset["splits"]["jb"][:3]
    base = infer(model, smoke)
    apply_adapter(model, folder)
    tuned = infer(model, smoke)
    change = max(max(abs(np.asarray(a)-np.asarray(b))) for a,b in zip(base, tuned))
    assert change > .001, "Adapter did not affect smoke-test logits"
    print(name, "434 tensors applied, max probe logit change", change, flush=True)
    # Sorting by length reduces padding. Indices restore the original symmetry pairing order.
    records = {}
    for split, examples in dataset["splits"].items():
        order = sorted(range(len(examples)), key=lambda i: len(examples[i]["ids"]))
        preds = [None] * len(examples)
        for start in range(0, len(order), batch_size):
            idx = order[start:start+batch_size]
            batch = [examples[i] for i in idx]
            for i, ex, lp in zip(idx, batch, infer(model, batch)):
                fields = {k:ex[k] for k in ("id","decision_type","source","family","group_id","label_index")}
                preds[i] = DecisionPrediction(**fields, logits=lp, probs=softmax_np(lp).tolist())
            if start % (batch_size*5) == 0:
                print(name, split, min(start+len(idx),len(order)), "/", len(order), flush=True)
        records[split] = preds
    cal = TemperatureCalibrator().fit(records["cal"], objective="nll_brier")
    report = dict(checkpoint=name, sha256=digest, base_model=MODEL, revision=REV, gpu=torch.cuda.get_device_name(),
        dtype="bfloat16", probe_change=change, temperatures=cal.temperatures, raw=summarize(records,dataset["perms"]),
        calibrated=summarize({k:cal.apply(v) for k,v in records.items()},dataset["perms"]))
    result = out / (name + ".json")
    tmp = result.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(result)
    print(name, "composite", report["calibrated"]["composite"], flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("input"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--models", nargs="+", default=["v6_merged","v5_tail_step_50"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.models:
        run(name, args.input, args.out, args.batch_size)
        gc.collect()
        torch.cuda.empty_cache()
