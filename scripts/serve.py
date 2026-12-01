"""Launch a drop-in Jev / System One compatible HTTP server backed by Tinker or local Unsloth LoRA."""
from __future__ import annotations

import argparse
import uvicorn

from decisions.server import load_local_unsloth_app, load_tinker_app


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve Inkling-2-Mini System One decision model")
    ap.add_argument("--backend", choices=("tinker", "local"), default="tinker")
    ap.add_argument("--checkpoint-json", type=str, default=None,
                    help="Path to best_checkpoint.json (omit for zero-shot base model)")
    ap.add_argument("--base-model", type=str, default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--lora-dir", type=str, default=None)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--symmetry-passes", type=int, default=1, choices=(1, 2),
                    help="1 = single forward pass; 2 = average aligned probabilities with reversed option order")
    ap.add_argument("--decline-bias", type=float, default=None,
                    help="Optional logit bias applied to explicit decline/abstain options")
    ap.add_argument("--model-alias", type=str, default=None,
                    help="Name reported in responses instead of the checkpoint path")
    args = ap.parse_args()

    if args.backend == "local":
        if not args.lora_dir:
            raise SystemExit("--lora-dir is required for --backend local")
        app = load_local_unsloth_app(args.lora_dir)
    else:
        app = load_tinker_app(
            checkpoint_json_path=args.checkpoint_json,
            base_model=args.base_model,
            max_seq_len=args.max_seq_len,
            model_alias=args.model_alias,
            symmetry_passes=args.symmetry_passes,
            decline_bias=args.decline_bias,
        )

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
