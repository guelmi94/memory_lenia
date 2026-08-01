"""Shared setup for the inference scripts: puts src/ on sys.path and loads
a frozen bank + scenario states for a given run/mode.
"""
import sys
from pathlib import Path
from typing import Union

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lenia.config import Hyperparams  # noqa: E402
from memory_lenia.lenia import LeniaSystem, bank_from_dict_frozen  # noqa: E402
from memory_lenia.scenarios import build_scenarios  # noqa: E402
from memory_lenia.io_utils import load_run  # noqa: E402


def parse_mode(mode_str: str) -> Union[str, int]:
    if mode_str in ("last", "best"):
        return mode_str
    return int(mode_str)


def load_frozen(run_name: str, mode: Union[str, int], out_root: str = "MEMORY_LENIA",
                 size: int = None, device: torch.device = None):
    """Returns (system, scenarios, p11, p01, p21, epoch_record)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = size or Hyperparams().SIZE

    rec = load_run(run_name, mode, out_root=out_root)
    system = LeniaSystem(size, device)
    scen = build_scenarios(system)
    p11 = bank_from_dict_frozen(rec["p11"], device)
    p01 = bank_from_dict_frozen(rec["p01"], device)
    p21 = bank_from_dict_frozen(rec["p21"], device)
    print(f"{run_name} | mode={mode} | epoch={rec['epoch']} | loss={rec['loss']:.4f}")
    return system, scen, p11, p01, p21, rec
