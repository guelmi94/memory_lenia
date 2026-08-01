"""Inference / analysis utilities (notebook section IV), operating on a
frozen bank loaded from a saved MEMORY_LENIA/<run>/epochs.json.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Union

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch

from .lenia import LeniaSystem, bank_from_dict_frozen
from .scenarios import Scenarios


# --------------------------------------------------------------------------
# a) RGB gif rollout
# --------------------------------------------------------------------------

def rollout_rgb(system: LeniaSystem, S0: torch.Tensor, p11, p01, p21,
                 t_final: int, out_path: Union[str, Path], fps: int = 15) -> float:
    """Rolls out one scenario and saves an RGB gif (channel0->R, channel1->G,
    channel2->B). Returns the creature channel's final mean mass.
    """
    size = system.size
    S = S0.detach().clone()
    frames = []
    with torch.no_grad():
        for t in range(t_final + 1):
            a0 = S[0, 0].clamp(0, 1).cpu().numpy()
            a1 = S[0, 1].clamp(0, 1).cpu().numpy()
            a2 = S[0, 2].clamp(0, 1).cpu().numpy()
            rgb = np.zeros((size, size, 3), dtype=np.float32)
            rgb[..., 0] = a0
            rgb[..., 1] = a1
            rgb[..., 2] = a2
            frames.append((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
            if t < t_final:
                S = system.step(S, p11, p01, p21, training=False)
    imageio.mimsave(out_path, frames, fps=fps, loop=0)
    return S[:, 1:2].mean().item()


def rollout_all_scenarios_gif(system: LeniaSystem, scen: Scenarios, p11, p01, p21,
                               t_final: int, out_dir: Union[str, Path], tag: str) -> dict:
    """Rolls out all five named scenarios and saves one gif each."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    named_states = [
        ("nocue", scen.S_nocue0),
        ("contact", scen.S_contact0),
        ("far", scen.S_far0),
        ("cue2_contact", scen.S_cue2_contact0),
        ("cue2_far", scen.S_cue2_far0),
    ]
    end_masses = {}
    for name, S0 in named_states:
        out_path = out_dir / f"lenia_{tag}_{name}.gif"
        end_masses[name] = rollout_rgb(system, S0, p11, p01, p21, t_final, out_path)
        print(f"{name}: end mass = {end_masses[name]:.4f} -> {out_path}")
    return end_masses


# --------------------------------------------------------------------------
# b) Epoch snapshot grid (creature channel, at each saved snapshot)
# --------------------------------------------------------------------------

def epoch_grid(system: LeniaSystem, scen: Scenarios, epochs: List[dict],
               t_final: int, out_path: Union[str, Path]) -> None:
    """Grid of the creature channel at each snapshot epoch in `epochs`
    (the full list loaded from epochs.json, not just one record).
    """
    n = len(epochs)
    if n == 0:
        print("no snapshots to plot")
        return

    fig, axs = plt.subplots(n, 5, figsize=(15, 2.8 * n))
    if n == 1:
        axs = axs.reshape(1, -1)

    device = system.device
    with torch.no_grad():
        for i, rec in enumerate(epochs):
            p11s = bank_from_dict_frozen(rec["p11"], device)
            p01s = bank_from_dict_frozen(rec["p01"], device)
            p21s = bank_from_dict_frozen(rec["p21"], device)

            states = {
                "nocue": scen.S_nocue0.clone(),
                "contact": scen.S_contact0.clone(),
                "far": scen.S_far0.clone(),
                "cue2 contact": scen.S_cue2_contact0.clone(),
                "cue2 far": scen.S_cue2_far0.clone(),
            }
            for _ in range(t_final):
                for k in states:
                    states[k] = system.step(states[k], p11s, p01s, p21s, training=False)

            title = (
                f"ep {rec['epoch']}\n"
                f"11 R={np.round(rec['p11']['R'], 2)}\n"
                f"01 R={np.round(rec['p01']['R'], 2)}\n"
                f"21 R={np.round(rec['p21']['R'], 2)}"
            )
            for j, (name, S) in enumerate(states.items()):
                axs[i, j].imshow(S[0, 1].cpu().numpy(), cmap="inferno", vmin=0, vmax=1)
                axs[i, j].set_title(title + f"\n{name}", fontsize=7)
                axs[i, j].axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"saved epoch grid -> {out_path}")


# --------------------------------------------------------------------------
# c) Mass vs time
# --------------------------------------------------------------------------

def mass_trajectory(system: LeniaSystem, S0: torch.Tensor, p11, p01, p21, t: int):
    S = S0.clone()
    masses = [S[:, 1:2].mean().item()]
    with torch.no_grad():
        for _ in range(t):
            S = system.step(S, p11, p01, p21, training=False)
            masses.append(S[:, 1:2].mean().item())
    return list(range(t + 1)), masses


def plot_mass_vs_time(system: LeniaSystem, scen: Scenarios, p11, p01, p21,
                       t_infer: int, out_path: Union[str, Path], run_name: str, epoch: int) -> None:
    steps, m_c1 = mass_trajectory(system, scen.S_contact0, p11, p01, p21, t_infer)
    _, m_c2 = mass_trajectory(system, scen.S_cue2_contact0, p11, p01, p21, t_infer)

    plt.figure(figsize=(10, 4))
    plt.plot(steps, m_c1, label="cue1_contact", lw=2)
    plt.plot(steps, m_c2, label="cue2_contact", lw=2)
    plt.axhline(scen.mean_init, color="r", ls="--", alpha=0.7, label="mean_init")
    plt.xlabel("simulation step")
    plt.ylabel("channel-1 mass (mean)")
    plt.xlim(0, t_infer)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title(f"{run_name} ep{epoch} — mass ch1 vs time")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"mean_init={scen.mean_init:.4f} | contact end={m_c1[-1]:.4f} | cue2_contact end={m_c2[-1]:.4f}")
    print(f"saved -> {out_path}")


# --------------------------------------------------------------------------
# d) Mass vs. cue-removal timing
# --------------------------------------------------------------------------

def final_mass(system: LeniaSystem, S0: torch.Tensor, p11, p01, p21, cue_mask: torch.Tensor,
               t_end: int, cue_off_at: int, clear_cue0: bool, clear_cue2: bool) -> float:
    """Light rollout: mean channel-1 mass at step t_end, with cue0/cue2 cleared
    from step cue_off_at onward.
    """
    S = S0.detach().clone()
    with torch.no_grad():
        for t in range(t_end):
            if t >= cue_off_at:
                if clear_cue0:
                    S[:, 0:1] = 0.0
                if clear_cue2:
                    S[:, 2:3] = 0.0
            S = system.step(S, p11, p01, p21, training=False)
    return S[:, 1:2].mean().item()


def plot_mass_vs_cue_removal(system: LeniaSystem, scen: Scenarios, p11, p01, p21,
                              cue_off_values: List[int], t_end: int,
                              out_path: Union[str, Path]) -> None:
    mass_contact, mass_cue2 = [], []
    for k in cue_off_values:
        mass_contact.append(final_mass(system, scen.S_contact0, p11, p01, p21, scen.cue_mask,
                                        t_end, k, clear_cue0=True, clear_cue2=False))
        mass_cue2.append(final_mass(system, scen.S_cue2_contact0, p11, p01, p21, scen.cue_mask,
                                     t_end, k, clear_cue0=False, clear_cue2=True))
        print(f"CUE_OFF_AT={k:4d} | contact={mass_contact[-1]:.4f} | cue2_contact={mass_cue2[-1]:.4f}")

    plt.figure(figsize=(8, 5))
    plt.plot(cue_off_values, mass_contact, color="red", marker="o", ms=3, label="contact (cue 1)")
    plt.plot(cue_off_values, mass_cue2, color="blue", marker="o", ms=3, label="cue2 contact")
    plt.xlabel("CUE_OFF_AT (steps the cue stays on)")
    plt.ylabel(f"mean mass of A at step {t_end}")
    plt.title("Final mass vs. cue presence duration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"saved -> {out_path}")


# --------------------------------------------------------------------------
# e) Heatmap: cue removal vs. cue re-insertion
# --------------------------------------------------------------------------

def final_mass_reintro(system: LeniaSystem, S0: torch.Tensor, p11, p01, p21,
                        ni: int, m: int, t_end: int, clear_ch: int,
                        reinject_ch: int, reinject_src: torch.Tensor) -> float:
    """Removes clear_ch from step ni, forces reinject_ch (seed pattern) from
    step m through t_end.
    """
    if m < ni:
        return float("nan")
    S = S0.detach().clone()
    cue_pat = reinject_src[:, reinject_ch:reinject_ch + 1].detach().clone()
    with torch.no_grad():
        for t in range(t_end):
            if t >= ni:
                S[:, clear_ch:clear_ch + 1] = 0.0
            if t >= m:
                S[:, reinject_ch:reinject_ch + 1] = cue_pat
            S = system.step(S, p11, p01, p21, training=False)
    return S[:, 1:2].mean().item()


def plot_cue_removal_reinsertion_heatmap(system: LeniaSystem, scen: Scenarios, p11, p01, p21,
                                          ni_values: List[int], m_values: List[int], t_end: int,
                                          out_path: Union[str, Path]) -> None:
    experiments = [
        ("1. contact -> off -> cue1", scen.S_contact0, 0, 0, scen.S_contact0),
        ("2. contact -> off -> cue2", scen.S_contact0, 0, 2, scen.S_cue2_contact0),
        ("3. cue2 -> off -> cue2", scen.S_cue2_contact0, 2, 2, scen.S_cue2_contact0),
        ("4. cue2 -> off -> cue1", scen.S_cue2_contact0, 2, 0, scen.S_contact0),
    ]

    heatmaps = []
    for title, S0, clear_ch, reinject_ch, reinject_src in experiments:
        grid = np.full((len(ni_values), len(m_values)), np.nan, dtype=np.float32)
        for i, ni in enumerate(ni_values):
            for j, m in enumerate(m_values):
                if m < ni:
                    continue
                grid[i, j] = final_mass_reintro(
                    system, S0, p11, p01, p21, ni, m, t_end, clear_ch, reinject_ch, reinject_src
                )
                print(f"{title} | Ni={ni:3d} M={m:3d} | mass={grid[i, j]:.4f}")
        heatmaps.append((title, grid))

    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    axs = axs.ravel()
    vmin = np.nanmin([g for _, g in heatmaps])
    vmax = np.nanmax([g for _, g in heatmaps])

    for ax, (title, grid) in zip(axs, heatmaps):
        im = ax.imshow(
            grid, origin="lower", aspect="auto",
            extent=[m_values[0], m_values[-1], ni_values[0], ni_values[-1]],
            vmin=vmin, vmax=vmax, cmap="inferno",
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("M (cue reintroduction)")
        ax.set_ylabel("Ni (cue removal)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=f"mass A @ {t_end}")

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"saved -> {out_path}")
