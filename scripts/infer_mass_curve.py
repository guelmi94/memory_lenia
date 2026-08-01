#!/usr/bin/env python3
"""Mass (channel-1 mean) vs. simulation step, for contact and cue2_contact.

Usage:
    python scripts/infer_mass_curve.py --run mass_loss_pool --mode last --t-infer 500
"""
import argparse
from pathlib import Path

from _common import load_frozen, parse_mode


def main():
    parser = argparse.ArgumentParser(description="Plot mass vs. time for a frozen bank.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--mode", default="last")
    parser.add_argument("--t-infer", type=int, default=500)
    parser.add_argument("--out-root", type=str, default="MEMORY_LENIA")
    args = parser.parse_args()

    from memory_lenia.inference import plot_mass_vs_time  # noqa: E402

    system, scen, p11, p01, p21, rec = load_frozen(args.run, parse_mode(args.mode), out_root=args.out_root)
    out_path = Path(args.out_root) / args.run / f"mass_vs_time_ep{rec['epoch']}.png"
    plot_mass_vs_time(system, scen, p11, p01, p21, args.t_infer, out_path, args.run, rec["epoch"])


if __name__ == "__main__":
    main()
