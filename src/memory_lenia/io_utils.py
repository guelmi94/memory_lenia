"""Export/import of MEMORY_LENIA/<run_name>/epochs.json, and the shared
loss-curve plot. Consolidates the six duplicated export cells from the
notebook into one function.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Union

import matplotlib.pyplot as plt

from .lenia import bank_to_lists
from .training import TrainResult


def save_run(result: TrainResult, out_root: Union[str, Path] = "MEMORY_LENIA") -> Path:
    """Writes MEMORY_LENIA/<run_name>/epochs.json (snapshots + losses + bank params)
    and MEMORY_LENIA/<run_name>/loss_curve.png.
    """
    cfg, hp = result.run, result.hp
    root = Path(out_root) / cfg.name
    root.mkdir(parents=True, exist_ok=True)

    n = min(len(result.snap_epochs), len(result.snap_p11), len(result.snap_p01), len(result.snap_p21))
    epochs_payload = []
    for i in range(n):
        it = result.snap_epochs[i]  # 0-based
        rec = {
            "epoch": it + 1,
            "loss": float(result.loss_hist[it]),
            "L_nocue": float(result.loss_nocue_hist[it]),
            "L_cont": float(result.loss_contact_hist[it]),
            "L_far": float(result.loss_far_hist[it]),
            "L_c2c": float(result.loss_cue2_contact_hist[it]),
            "L_c2f": float(result.loss_cue2_far_hist[it]),
            "cont_mass": float(result.cont_mass_snap[i]) if i < len(result.cont_mass_snap) else None,
            "c2c_mass": float(result.c2c_mass_snap[i]) if i < len(result.c2c_mass_snap) else None,
            "p11": bank_to_lists(result.snap_p11[i]),
            "p01": bank_to_lists(result.snap_p01[i]),
            "p21": bank_to_lists(result.snap_p21[i]),
        }
        epochs_payload.append(rec)

    meta = {
        "run": cfg.name,
        "loss_type": cfg.loss_type,
        "use_pool": cfg.use_pool,
        "cue_off": cfg.cue_off,
        "SIZE": hp.SIZE,
        "T_FINAL": hp.T_FINAL,
        "CUE_OFF_AT": hp.CUE_OFF_AT,
        "OPT_ITERS": hp.OPT_ITERS,
        "LR": hp.LR,
        "LR_CUE": hp.LR_CUE,
        "N_11": hp.N_11,
        "N_01": hp.N_01,
        "N_21": hp.N_21,
        "w_contact": cfg.w_contact,
        "w_c2cont": cfg.w_c2cont,
        "CONTACT_TARGET": hp.CONTACT_TARGET,
        "POOL_SIZE": hp.POOL_SIZE,
        "BATCH_C2C": hp.BATCH_C2C,
        "POOL_WARMUP": hp.POOL_WARMUP,
        "RESEED_K": hp.RESEED_K,
        "LOSS_LAST": hp.LOSS_LAST,
        "mean_init": float(result.mean_init),
    }

    out_path = root / "epochs.json"
    with open(out_path, "w") as f:
        json.dump({"meta": meta, "epochs": epochs_payload}, f, indent=2)
    print(f"saved {len(epochs_payload)} snaps -> {out_path}")

    plot_loss_curves(result, root / "loss_curve.png")
    return out_path


def plot_loss_curves(result: TrainResult, out_path: Union[str, Path]) -> None:
    cfg = result.run
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 7))

    ax0.plot(result.loss_hist, "k", lw=2, label="total")
    ax0.set_ylabel("total loss")
    ax0.legend()
    ax0.grid(True, alpha=0.3)

    w_contact_hist = [cfg.w_contact * v for v in result.loss_contact_hist]
    w_c2cont_hist = [cfg.w_c2cont * v for v in result.loss_cue2_contact_hist]

    ax1.plot(result.loss_nocue_hist, label="nocue")
    ax1.plot(w_contact_hist, label=f"{cfg.w_contact:g}x contact", lw=2)
    ax1.plot(result.loss_far_hist, label="far")
    ax1.plot(w_c2cont_hist, label=f"{cfg.w_c2cont:g}x cue2 contact", lw=2)
    ax1.plot(result.loss_cue2_far_hist, label="cue2 far")
    ax1.set_xlabel("iteration")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    fig.suptitle(cfg.name)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"saved loss curves -> {out_path}")


def load_run(run_name: str, mode: Union[Literal["last", "best"], int] = "last",
             out_root: Union[str, Path] = "MEMORY_LENIA") -> dict:
    """Loads one snapshot record (bank params + losses) from
    MEMORY_LENIA/<run_name>/epochs.json.

    mode: "last" (final snapshot), "best" (lowest total loss), or an int epoch number.
    """
    path = Path(out_root) / run_name / "epochs.json"
    epochs = json.loads(path.read_text())["epochs"]
    if mode == "last":
        rec = epochs[-1]
    elif mode == "best":
        rec = min(epochs, key=lambda e: e["loss"])
    else:
        rec = next(e for e in epochs if e["epoch"] == mode)
    return rec


def load_all_epochs(run_name: str, out_root: Union[str, Path] = "MEMORY_LENIA") -> list:
    """Loads the full list of snapshot records from
    MEMORY_LENIA/<run_name>/epochs.json (used e.g. by the epoch grid plot).
    """
    path = Path(out_root) / run_name / "epochs.json"
    return json.loads(path.read_text())["epochs"]
