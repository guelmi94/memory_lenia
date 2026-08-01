#!/usr/bin/env python3
"""Heatmap of final mass over (cue-removal step, cue-reinsertion step), for
four cue-swap experiments.

Usage:
    python scripts/infer_heatmap.py --run mass_loss_pool --mode last
"""
import argparse
from pathlib import Path

from _common import load_frozen, parse_mode


def main():
    parser = argparse.ArgumentParser(description="Plot cue removal/reinsertion heatmaps.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--mode", default="last")
    parser.add_argument("--t-end", type=int, default=300)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--out-root", type=str, default="MEMORY_LENIA")
    args = parser.parse_args()

    from memory_lenia.inference import plot_cue_removal_reinsertion_heatmap  # noqa: E402

    system, scen, p11, p01, p21, rec = load_frozen(args.run, parse_mode(args.mode), out_root=args.out_root)
    values = list(range(0, args.t_end + 1, args.step))
    out_path = Path(args.out_root) / args.run / f"cue_reinsertion_heatmap_ep{rec['epoch']}.png"
    plot_cue_removal_reinsertion_heatmap(system, scen, p11, p01, p21, values, values, args.t_end, out_path)


if __name__ == "__main__":
    main()
