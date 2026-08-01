#!/usr/bin/env python3
"""Grid of the creature channel across every saved snapshot of a run.

Usage:
    python scripts/infer_epoch_grid.py --run mass_loss_pool
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lenia.config import Hyperparams  # noqa: E402
from memory_lenia.lenia import LeniaSystem  # noqa: E402
from memory_lenia.scenarios import build_scenarios  # noqa: E402
from memory_lenia.io_utils import load_all_epochs  # noqa: E402
from memory_lenia.inference import epoch_grid  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Plot the creature channel at every saved snapshot.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--t-final", type=int, default=80)
    parser.add_argument("--out-root", type=str, default="MEMORY_LENIA")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system = LeniaSystem(Hyperparams().SIZE, device)
    scen = build_scenarios(system)

    epochs = load_all_epochs(args.run, out_root=args.out_root)
    out_path = Path(args.out_root) / args.run / "epoch_grid.png"
    epoch_grid(system, scen, epochs, args.t_final, out_path)


if __name__ == "__main__":
    main()
