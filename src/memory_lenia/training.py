"""Single training loop that reproduces all six notebook training cells,
parameterized by RunConfig (loss_type x use_pool x cue_off).

This replaces ~90 lines x 6 near-identical cells in the original notebook.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .config import Hyperparams, RunConfig
from .lenia import LeniaSystem, default_fixed_banks, clamp_bank
from .pool import PyTorchSamplePool
from .scenarios import Scenarios, build_scenarios


@dataclass
class TrainResult:
    """Everything needed to reproduce the notebook's plots and JSON export."""
    run: RunConfig
    hp: Hyperparams
    mean_init: float

    loss_hist: List[float] = field(default_factory=list)
    loss_nocue_hist: List[float] = field(default_factory=list)
    loss_contact_hist: List[float] = field(default_factory=list)
    loss_far_hist: List[float] = field(default_factory=list)
    loss_cue2_contact_hist: List[float] = field(default_factory=list)
    loss_cue2_far_hist: List[float] = field(default_factory=list)

    snap_epochs: List[int] = field(default_factory=list)  # 0-based iteration index
    snap_p11: List[Dict[str, torch.Tensor]] = field(default_factory=list)
    snap_p01: List[Dict[str, torch.Tensor]] = field(default_factory=list)
    snap_p21: List[Dict[str, torch.Tensor]] = field(default_factory=list)
    cont_mass_snap: List[float] = field(default_factory=list)
    c2c_mass_snap: List[float] = field(default_factory=list)


def train_run(cfg: RunConfig, hp: Hyperparams, device: torch.device,
              verbose: bool = True) -> TrainResult:
    """Run one of the six trainings from scratch (fresh banks + optimizer)."""
    system = LeniaSystem(hp.SIZE, device)
    scen: Scenarios = build_scenarios(system)

    p11, p01, p21 = default_fixed_banks(device)
    params = [v for p in (p11, p01, p21) for v in p.values()]
    opt = torch.optim.Adam([
        {"params": list(p11.values()), "lr": hp.LR},
        {"params": list(p01.values()) + list(p21.values()), "lr": hp.LR_CUE},
    ])

    pool_cue2: Optional[PyTorchSamplePool] = None
    A_ref = scen.A_seed.detach().clone()
    if cfg.use_pool:
        pool_cue2 = PyTorchSamplePool(pool_size=hp.POOL_SIZE, seed_tensor=scen.S_cue2_contact0)

    result = TrainResult(run=cfg, hp=hp, mean_init=scen.mean_init)

    for it in range(hp.OPT_ITERS):
        opt.zero_grad()

        S1 = scen.S_nocue0.detach().clone()
        S2 = scen.S_contact0.detach().clone()
        S3 = scen.S_far0.detach().clone()
        S5 = scen.S_cue2_far0.detach().clone()

        indices = None
        if cfg.use_pool:
            if it < hp.POOL_WARMUP:
                S4 = scen.S_cue2_contact0.detach().clone()
            else:
                indices, S4 = pool_cue2.sample(hp.BATCH_C2C)
                # reseed the RESEED_K worst (max shape distance) samples; keep the rest
                with torch.no_grad():
                    d = (S4[:, 1:2] - A_ref).pow(2).mean(dim=[1, 2, 3])
                    worst = torch.topk(d, k=min(hp.RESEED_K, hp.BATCH_C2C)).indices
                    for w in worst:
                        S4[w] = scen.S_cue2_contact0[0].detach().clone()
        else:
            S4 = scen.S_cue2_contact0.detach().clone()

        loss_nocue = torch.zeros((), device=device)
        loss_contact = torch.zeros((), device=device)
        loss_far = torch.zeros((), device=device)
        loss_cue2_contact = torch.zeros((), device=device)
        loss_cue2_far = torch.zeros((), device=device)

        for t in range(hp.T_FINAL):
            if cfg.cue_off and t == hp.CUE_OFF_AT:
                S2, S3, S4, S5 = (S * scen.cue_mask for S in (S2, S3, S4, S5))

            S1 = system.step(S1, p11, p01, p21, training=True)
            S2 = system.step(S2, p11, p01, p21, training=True)
            S3 = system.step(S3, p11, p01, p21, training=True)
            S4 = system.step(S4, p11, p01, p21, training=True)
            S5 = system.step(S5, p11, p01, p21, training=True)

            loss_nocue = loss_nocue + S1[:, 1:2].mean()
            loss_contact = loss_contact + (hp.CONTACT_TARGET - S2[:, 1:2].mean()).clamp(min=0)
            loss_far = loss_far + S3[:, 1:2].mean()
            loss_cue2_far = loss_cue2_far + S5[:, 1:2].mean()

            if cfg.loss_type == "mass":
                if cfg.use_pool:
                    loss_cue2_contact = loss_cue2_contact + (
                        S4[:, 1:2].mean(dim=[1, 2, 3]) - scen.mean_init
                    ).abs().mean()
                else:
                    loss_cue2_contact = loss_cue2_contact + (S4[:, 1:2].mean() - scen.mean_init).abs()
            else:  # "l2": shape loss only over the last LOSS_LAST steps
                if t >= hp.T_FINAL - hp.LOSS_LAST:
                    loss_cue2_contact = loss_cue2_contact + (S4[:, 1:2] - A_ref).pow(2).mean()

        loss = (
            loss_nocue
            + cfg.w_contact * loss_contact
            + 2 * loss_far
            + cfg.w_c2cont * loss_cue2_contact
            + loss_cue2_far
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        with torch.no_grad():
            if cfg.use_pool and indices is not None and torch.isfinite(S4).all():
                pool_cue2.commit(indices, S4)
            clamp_bank(p11)
            clamp_bank(p01)
            clamp_bank(p21)

        result.loss_hist.append(loss.item())
        result.loss_nocue_hist.append(loss_nocue.item())
        result.loss_contact_hist.append(loss_contact.item())
        result.loss_far_hist.append(loss_far.item())
        result.loss_cue2_contact_hist.append(loss_cue2_contact.item())
        result.loss_cue2_far_hist.append(loss_cue2_far.item())

        if it % hp.SNAPSHOT_EVERY == 0 or it == hp.OPT_ITERS - 1:
            result.snap_epochs.append(it)
            result.snap_p11.append({k: v.detach().clone() for k, v in p11.items()})
            result.snap_p01.append({k: v.detach().clone() for k, v in p01.items()})
            result.snap_p21.append({k: v.detach().clone() for k, v in p21.items()})
            result.cont_mass_snap.append(S2[:, 1].mean().item())
            result.c2c_mass_snap.append(S4[:, 1].mean().item())
            if verbose:
                phase = ""
                if cfg.use_pool:
                    phase = f"[{'warmup' if it < hp.POOL_WARMUP else 'pool'}] "
                print(
                    f"[{cfg.name}] epoch {it + 1}/{hp.OPT_ITERS} {phase}"
                    f"| loss={loss.item():.4f} "
                    f"| L_c2c={loss_cue2_contact.item():.4f} "
                    f"| L_cont={loss_contact.item():.4f} "
                    f"| cont_mass={S2[:, 1].mean().item():.3f} "
                    f"| c2c_mass={S4[:, 1].mean().item():.3f}"
                )

    return result
