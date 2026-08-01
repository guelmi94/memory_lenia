#!/usr/bin/env python3
"""Roll out all five scenarios with a frozen trained bank and save RGB gifs.

Usage:
    python scripts/infer_gif.py --run mass_loss_no_pool --mode last
    python scripts/infer_gif.py --run l2_loss_pool --mode best --t-final 300
"""
import argparse
from pathlib import Path

from _common import load_frozen, parse_mode


def main():
    parser = argparse.ArgumentParser(description="Save RGB gif rollouts for all five scenarios.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--mode", default="last", help='"last", "best", or an epoch number')
    parser.add_argument("--t-final", type=int, default=300)
    parser.add_argument("--out-root", type=str, default="MEMORY_LENIA")
    args = parser.parse_args()

    from memory_lenia.inference import rollout_all_scenarios_gif  # noqa: E402 (after sys.path insert)

    system, scen, p11, p01, p21, rec = load_frozen(args.run, parse_mode(args.mode), out_root=args.out_root)
    tag = f"{args.run}_ep{rec['epoch']}"
    out_dir = Path(args.out_root) / args.run / "gifs"
    rollout_all_scenarios_gif(system, scen, p11, p01, p21, args.t_final, out_dir, tag)


if __name__ == "__main__":
    main()
