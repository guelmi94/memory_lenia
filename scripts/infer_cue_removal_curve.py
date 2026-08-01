#!/usr/bin/env python3
"""Final mass vs. how long the cue was present before being removed.

Usage:
    python scripts/infer_cue_removal_curve.py --run mass_loss_pool --mode last
"""
import argparse
from pathlib import Path

from _common import load_frozen, parse_mode


def main():
    parser = argparse.ArgumentParser(description="Plot final mass vs. cue-removal timing.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--mode", default="last")
    parser.add_argument("--t-end", type=int, default=500)
    parser.add_argument("--cue-off-max", type=int, default=300)
    parser.add_argument("--cue-off-step", type=int, default=10)
    parser.add_argument("--out-root", type=str, default="MEMORY_LENIA")
    args = parser.parse_args()

    from memory_lenia.inference import plot_mass_vs_cue_removal  # noqa: E402

    system, scen, p11, p01, p21, rec = load_frozen(args.run, parse_mode(args.mode), out_root=args.out_root)
    cue_off_values = list(range(0, args.cue_off_max + 1, args.cue_off_step))
    out_path = Path(args.out_root) / args.run / f"mass_vs_cue_removal_ep{rec['epoch']}.png"
    plot_mass_vs_cue_removal(system, scen, p11, p01, p21, cue_off_values, args.t_end, out_path)


if __name__ == "__main__":
    main()
