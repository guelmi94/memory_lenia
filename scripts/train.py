#!/usr/bin/env python3
"""Train one of the six Memory Lenia configurations.

Usage:
    python scripts/train.py --run mass_loss_pool
    python scripts/train.py --run l2_loss_pool_cue_off --iters 500
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lenia.config import Hyperparams, RUN_CONFIGS  # noqa: E402
from memory_lenia.training import train_run  # noqa: E402
from memory_lenia.io_utils import save_run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Train one Memory Lenia configuration.")
    parser.add_argument("--run", required=True, choices=sorted(RUN_CONFIGS),
                         help="Which of the six configs to train.")
    parser.add_argument("--iters", type=int, default=None,
                         help="Override OPT_ITERS (default: 350, as in the notebook).")
    parser.add_argument("--out-root", type=str, default="MEMORY_LENIA",
                         help="Output root directory (default: MEMORY_LENIA).")
    parser.add_argument("--quiet", action="store_true",
                         help="Suppress per-snapshot progress prints.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    hp = Hyperparams()
    if args.iters is not None:
        hp = dataclasses.replace(hp, OPT_ITERS=args.iters)

    cfg = RUN_CONFIGS[args.run]
    print(f"training '{cfg.name}' (loss={cfg.loss_type}, pool={cfg.use_pool}, cue_off={cfg.cue_off})")

    result = train_run(cfg, hp, device, verbose=not args.quiet)
    save_run(result, out_root=args.out_root)


if __name__ == "__main__":
    main()
