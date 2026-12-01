"""Exact rotation-invariant QR-SVD Rank-16 LoRA merger + Tinker $0.00 legacy benchmark evaluator.

Supports Inkling-2-Mini's exact PEFT tensor layout:
  - 2D attention/linear pairs: lora_A [r, d_in], lora_B [d_out, r]
  - 3D shared-A / per-expert-B (w1, w3): lora_A [1, r, d_in], lora_B [E, d_out, r]
  - 3D per-expert-A / shared-B (w2): lora_A [E, r, d_in], lora_B [1, d_out, r]
  - 3D per-expert-A / per-expert-B: lora_A [E, r, d_in], lora_B [E, d_out, r]

For every pair, computes the exact optimal Rank-r SVD of DeltaW = sum_i w_i * B_i @ A_i
via thin QR + tiny (M*r)x(M*r) SVD (zero full dense matrix materialization).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any

import httpx
import torch
from dotenv import load_dotenv
from safetensors.torch import load_file, save_file

from decisions.datasets import read_jsonl
from decisions.schema import OPTION_LETTERS
from decisions.train_tinker import DEFAULT_MODEL, format_scorecard_row, run_full_eval


SOURCE_CHECKPOINTS: dict[str, str] = {
    "v3_step_30": "tinker://8140dd76-b5b5-59f8-b5e3-33ad58e6b1b8:train:0/external_weights/inkling2_decision_v3_step_30",
    "v4_step_20": "tinker://44957c95-34d2-595d-a937-d73b8595f5d0:train:0/external_weights/inkling2_decision_v4_step_20",
    "v5_step_100": "tinker://5cab1dd7-7c69-5108-8db4-133e9fcfe748:train:0/external_weights/inkling2_decision_v5_step_100",
    "v5_tail_step_50": "tinker://d40cad65-d387-5ae5-bdd3-bd26877cecdc:train:0/external_weights/inkling2_decision_v5_tail_step_50",
}

DEFAULT_SOUPS: dict[str, dict[str, float]] = {
    "soup_trio": {"v3_step_30": 0.25, "v4_step_20": 0.25, "v5_tail_step_50": 0.50},
    "soup_quad": {"v3_step_30": 0.20, "v4_step_20": 0.15, "v5_step_100": 0.25, "v5_tail_step_50": 0.40},
    "soup_same_traj": {"v4_step_20": 0.20, "v5_step_100": 0.35, "v5_tail_step_50": 0.45},
    "soup_hard_boost": {"v3_step_30": 0.35, "v4_step_20": 0.25, "v5_tail_step_50": 0.40},
}


def qr_svd_merge_2d(
    A_list: list[torch.Tensor],
    B_list: list[torch.Tensor],
    weights: list[float],
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact rank-r SVD of DeltaW = sum_i w_i * B_i @ A_i without forming full (d_out x d_in).

    Args:
        A_list: list of tensors of shape (r, d_in)
        B_list: list of tensors of shape (d_out, r)
        weights: scalar merge weights (need not be positive, usually sum to 1)
        rank: target rank r

    Returns:
        (A_new [r, d_in], B_new [d_out, r], retained_energy_ratio in [0, 1])
    """
    B_cat = torch.cat([w * B.float() for B, w in zip(B_list, weights)], dim=1)  # (d_out, M*r)
    A_cat = torch.cat([A.float() for A in A_list], dim=0)  # (M*r, d_in)

    # Thin QR on both tall matrices
    Q_B, R_B = torch.linalg.qr(B_cat, mode="reduced")  # Q_B: (d_out, k), R_B: (k, M*r)
    Q_A, R_A = torch.linalg.qr(A_cat.T, mode="reduced")  # Q_A: (d_in, k), R_A: (k, M*r)

    # Small core matrix C = R_B @ R_A^T has exact same singular values as B_cat @ A_cat
    core = R_B @ R_A.T
    U, S, Vh = torch.linalg.svd(core, full_matrices=False)

    total_sq = float((S ** 2).sum().item())
    k_keep = min(rank, S.shape[0])
    S_keep = S[:k_keep]
    kept_sq = float((S_keep ** 2).sum().item())
    energy = (kept_sq / total_sq) if total_sq > 1e-12 else 1.0

    sqrt_S = torch.sqrt(S_keep.clamp_min(0.0))
    B_new = (Q_B @ U[:, :k_keep]) * sqrt_S.unsqueeze(0)  # (d_out, k_keep)
    A_new = sqrt_S.unsqueeze(1) * (Vh[:k_keep, :] @ Q_A.T)  # (k_keep, d_in)

    if k_keep < rank:
        pad_b = torch.zeros((B_new.shape[0], rank - k_keep), dtype=B_new.dtype)
        pad_a = torch.zeros((rank - k_keep, A_new.shape[1]), dtype=A_new.dtype)
        B_new = torch.cat([B_new, pad_b], dim=1)
        A_new = torch.cat([A_new, pad_a], dim=0)

    return A_new.to(A_list[0].dtype), B_new.to(B_list[0].dtype), energy


def merge_lora_state_dicts(
    state_dicts: list[dict[str, torch.Tensor]],
    weights: list[float],
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Merge multiple LoRA state_dicts via exact QR-SVD on every (lora_A, lora_B) pair."""
    keys = list(state_dicts[0].keys())
    a_keys = [k for k in keys if ".lora_A." in k]
    merged: dict[str, torch.Tensor] = {}
    energies: list[float] = []

    paired_keys: set[str] = set()
    for ak in a_keys:
        bk = ak.replace(".lora_A.", ".lora_B.")
        if bk not in state_dicts[0]:
            raise KeyError(f"Missing matching B key {bk} for {ak}")
        paired_keys.add(ak)
        paired_keys.add(bk)

        A0 = state_dicts[0][ak]
        B0 = state_dicts[0][bk]
        A_list = [sd[ak] for sd in state_dicts]
        B_list = [sd[bk] for sd in state_dicts]

        if A0.ndim == 2 and B0.ndim == 2:
            rank = A0.shape[0]
            A_new, B_new, e = qr_svd_merge_2d(A_list, B_list, weights, rank)
            merged[ak] = A_new.contiguous()
            merged[bk] = B_new.contiguous()
            energies.append(e)
        elif A0.ndim == 3 and B0.ndim == 3:
            eA, rank, d_in = A0.shape
            eB, d_out, rankB = B0.shape
            assert rank == rankB, f"Rank mismatch for {ak}: {A0.shape} vs {B0.shape}"
            if eA == 1 and eB > 1:
                # Shared A [1, r, d_in], per-expert B [E, d_out, r] -> stack B vertically [E*d_out, r]
                A_2d = [t.squeeze(0) for t in A_list]
                B_2d = [t.reshape(eB * d_out, rank) for t in B_list]
                A_new, B_new, e = qr_svd_merge_2d(A_2d, B_2d, weights, rank)
                merged[ak] = A_new.unsqueeze(0).contiguous()
                merged[bk] = B_new.reshape(eB, d_out, rank).contiguous()
                energies.append(e)
            elif eA > 1 and eB == 1:
                # Per-expert A [E, r, d_in], shared B [1, d_out, r] -> concat A horizontally [r, E*d_in]
                A_2d = [t.permute(1, 0, 2).reshape(rank, eA * d_in) for t in A_list]
                B_2d = [t.squeeze(0) for t in B_list]
                A_new, B_new, e = qr_svd_merge_2d(A_2d, B_2d, weights, rank)
                merged[ak] = A_new.reshape(rank, eA, d_in).permute(1, 0, 2).contiguous()
                merged[bk] = B_new.unsqueeze(0).contiguous()
                energies.append(e)
            elif eA == eB:
                # Independent per-expert merge
                A_out = torch.empty_like(A0)
                B_out = torch.empty_like(B0)
                for ex_i in range(eA):
                    ai, bi, e = qr_svd_merge_2d(
                        [t[ex_i] for t in A_list], [t[ex_i] for t in B_list], weights, rank
                    )
                    A_out[ex_i] = ai
                    B_out[ex_i] = bi
                    energies.append(e)
                merged[ak] = A_out.contiguous()
                merged[bk] = B_out.contiguous()
            else:
                raise ValueError(f"Unsupported 3D shapes for {ak}: {A0.shape} vs {B0.shape}")
        else:
            raise ValueError(f"Unsupported ndims for {ak}: {A0.shape} vs {B0.shape}")

    # Any unpaired tensors (if ever present): weighted linear sum
    for k in keys:
        if k not in paired_keys:
            acc = sum(w * sd[k].float() for sd, w in zip(state_dicts, weights))
            merged[k] = acc.to(state_dicts[0][k].dtype).contiguous()

    stats = {
        "n_pairs": len(a_keys),
        "mean_retained_energy": round(sum(energies) / max(len(energies), 1), 5),
        "min_retained_energy": round(min(energies) if energies else 1.0, 5),
    }
    return merged, stats


async def download_source_checkpoints(work_dir: Path, names: list[str]) -> dict[str, Path]:
    import tinker

    rc = tinker.RestClient()
    paths: dict[str, Path] = {}
    for name in names:
        tinker_path = SOURCE_CHECKPOINTS[name]
        ckpt_dir = work_dir / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        st_path = ckpt_dir / "adapter_model.safetensors"
        cfg_path = ckpt_dir / "adapter_config.json"
        if st_path.exists() and cfg_path.exists() and st_path.stat().st_size > 100_000_000:
            print(f"[cache] {name} already downloaded ({st_path.stat().st_size / 1e6:.1f} MB)", flush=True)
            paths[name] = ckpt_dir
            continue

        urls = await rc.get_external_weights_urls(tinker_path)
        for fname in ("adapter_config.json", "adapter_model.safetensors"):
            dest = ckpt_dir / fname
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            t0 = time.perf_counter()
            with httpx.stream("GET", urls.urls[fname], follow_redirects=True, timeout=300) as r:
                r.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in r.iter_bytes(chunk_size=1 << 20):
                        fh.write(chunk)
            tmp.replace(dest)
            print(f"[download] {name}/{fname} ({dest.stat().st_size / 1e6:.1f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)
        paths[name] = ckpt_dir
    return paths


async def upload_external_lora(
    adapter_dir: Path,
    base_model: str,
    rank: int = 16,
) -> str:
    import tinker
    from tinker import types

    rc = tinker.RestClient()
    start = await rc.external_weights_upload_start(
        base_model=base_model,
        lora_config=types.LoraConfig(rank=rank, train_attn=True, train_mlp=True, train_unembed=True),
    )
    t0 = time.perf_counter()
    for fname, upload_url in start.urls.items():
        local_file = adapter_dir / fname
        if not local_file.exists():
            raise FileNotFoundError(f"Expected {local_file} for upload")
        upload_url.upload(local_file)
    fin = await rc.external_weights_upload_finish(start.upload_id)
    print(f"[upload] Registered merged external_weights in {time.perf_counter()-t0:.1f}s -> {fin.tinker_path}", flush=True)
    return fin.tinker_path


async def run_main(args: argparse.Namespace) -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    if ":free" not in args.model_name:
        raise SystemExit(f"Expected :free model ($0.00), got {args.model_name}")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download all required source external_weights
    needed = sorted({k for recipe in DEFAULT_SOUPS.values() for k in recipe.keys()})
    src_dirs = await download_source_checkpoints(args.work_dir, needed)

    print("Loading source LoRA safetensors into RAM...", flush=True)
    loaded_sds = {name: load_file(str(d / "adapter_model.safetensors")) for name, d in src_dirs.items()}
    sample_cfg = (src_dirs[needed[0]] / "adapter_config.json").read_text(encoding="utf-8")

    # 2. Load legacy eval splits (byte-identical across v1-v5)
    jevbench = read_jsonl(args.data_dir / "eval_jevbench_231.jsonl")
    transfer = read_jsonl(args.data_dir / "eval_transfer_v9.jsonl")
    cal_items = read_jsonl(args.data_dir / "calibration.jsonl")
    sym_pairs = [
        json.loads(l)
        for l in (args.data_dir / "eval_symmetry.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    tokenizer = get_tokenizer(args.model_name)
    renderer = get_renderer(model_info.get_recommended_renderer_name(args.model_name), tokenizer)
    option_token_map = {ch: int(tokenizer.encode(ch, add_special_tokens=False)[0]) for ch in OPTION_LETTERS}

    sc = tinker.ServiceClient()
    rc = tinker.RestClient()
    tc = await sc.create_lora_training_client(base_model=args.model_name, rank=16)

    results: list[dict[str, Any]] = []
    uploaded_temp_paths: list[str] = []
    best_comp = -1.0
    best_name = ""
    best_ev: dict[str, Any] = {}
    best_dir: Path | None = None

    for soup_name, recipe in DEFAULT_SOUPS.items():
        print(f"\n=== Merging {soup_name}: {recipe} ===", flush=True)
        t0 = time.perf_counter()
        names = list(recipe.keys())
        weights = [recipe[n] for n in names]
        merged_sd, m_stats = merge_lora_state_dicts([loaded_sds[n] for n in names], weights)
        print(f"  QR-SVD merge done in {time.perf_counter()-t0:.1f}s | {m_stats}", flush=True)

        soup_dir = args.work_dir / soup_name
        soup_dir.mkdir(parents=True, exist_ok=True)
        (soup_dir / "adapter_config.json").write_text(sample_cfg, encoding="utf-8")
        save_file(merged_sd, str(soup_dir / "adapter_model.safetensors"))
        del merged_sd

        ext_path = await upload_external_lora(soup_dir, base_model=args.model_name, rank=16)
        uploaded_temp_paths.append(ext_path)

        await tc.load_state(ext_path)
        ev = await run_full_eval(
            tc, renderer, option_token_map, jevbench, transfer, cal_items, sym_pairs,
            tag=soup_name, eval_batch_size=48, max_seq_len=4096,
        )
        ev["recipe"] = recipe
        ev["merge_stats"] = m_stats
        ev["uploaded_external_path"] = ext_path
        results.append(ev)
        (args.out_dir / "scorecard.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        summary = format_scorecard_row(ev)
        print("SUMMARY:", summary, flush=True)
        if args.progress_file:
            with args.progress_file.open("a", encoding="utf-8") as fh:
                fh.write(f"[soup] {summary} | recipe={recipe}\n")

        comp = ev["calibrated"]["composite"]
        if comp > best_comp:
            best_comp = comp
            best_name = soup_name
            best_ev = ev
            best_dir = soup_dir

    # 3. Persist the #1 winning soup permanently on Tinker in ALL 3 formats!
    assert best_dir is not None
    print(f"\n=== Persisting WINNER: {best_name} (comp={best_comp:.3f}) in ALL 3 Tinker formats ===", flush=True)
    await tc.load_state(best_ev["uploaded_external_path"])
    ckpt_name = f"inkling2_decision_{best_name}"
    s_res = await tc.save_weights_for_sampler(name=ckpt_name)
    e_res = await tc.save_weights_external(name=ckpt_name)
    w_res = await tc.save_state(name=ckpt_name, overwrite=True)

    best_info = {
        "soup_name": best_name,
        "recipe": best_ev["recipe"],
        "merge_stats": best_ev["merge_stats"],
        "composite": best_comp,
        "raw_composite": best_ev["raw"]["composite"],
        "tinker_checkpoint": s_res.path,
        "tinker_external_weights": e_res.path,
        "tinker_state_checkpoint": w_res.path,
        "temperatures": best_ev["temperatures"],
        "model_name": args.model_name,
        "effort": 0.0,
        "jevbench_231_acc": best_ev["calibrated"]["jevbench_231"]["accuracy"],
        "jevbench_hard_acc": best_ev["calibrated"]["jevbench_by_tier"]["jevbench_hard"]["accuracy"],
        "jevbench_brier": best_ev["calibrated"]["jevbench_231"]["brier"],
        "jevbench_aa": best_ev["calibrated"]["jevbench_231"]["aa_decision_score"],
        "transfer_v9_acc": best_ev["calibrated"]["transfer_v9"]["accuracy"],
        "transfer_v9_brier": best_ev["calibrated"]["transfer_v9"]["brier"],
        "symmetry_score": best_ev["calibrated"]["symmetry"]["symmetry_score"],
        "symmetry_flip_rate": best_ev["calibrated"]["symmetry"]["flip_rate"],
    }
    (args.out_dir / "best_checkpoint.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
    print(json.dumps(best_info, indent=2), flush=True)

    # Clean up temporary intermediate uploaded checkpoints on Tinker
    for p in uploaded_temp_paths:
        try:
            await rc.delete_checkpoint_from_tinker_path(p)
        except Exception as exc:
            print(f"  [warn] cleanup {p}: {exc}", flush=True)

    print("\n=== FINAL SOUP SCORECARD ===", flush=True)
    for row in results:
        print(" ", format_scorecard_row(row), flush=True)

    if args.cleanup_work_dir:
        shutil.rmtree(args.work_dir, ignore_errors=True)
        print(f"Cleaned temporary merge directory {args.work_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data_v4"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/soup_v6"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/lora_soup_work"))
    ap.add_argument("--model-name", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--progress-file", type=Path, default=Path("progress.txt"))
    ap.add_argument("--cleanup-work-dir", action="store_true", default=True)
    args = ap.parse_args()
    asyncio.run(run_main(args))


if __name__ == "__main__":
    main()
