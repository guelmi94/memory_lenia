"""Global hyperparameters and the registry of the six interchangeable
training runs described in the original notebook.

The six runs differ along exactly three axes:
  - loss_type : "mass" (mass-difference loss) or "l2" (shape L2 loss)
  - use_pool  : whether the cue2-contact rollout is drawn from a
                Growing-CA-style sample pool (with warm-up + reseeding)
  - cue_off   : whether cues are zeroed out mid-rollout at CUE_OFF_AT

Everything else (grid size, rollout length, learning rates, kernel
counts, pool settings...) is shared across all runs.
"""
from dataclasses import dataclass
from typing import Dict, Literal


@dataclass(frozen=True)
class Hyperparams:
    """Shared hyperparameters (notebook section I)."""

    SIZE: int = 64
    T_FINAL: int = 80
    CUE_OFF_AT: int = 50

    OPT_ITERS: int = 350
    LR: float = 0.0003      # p11 (shared creature physics, sensitive)
    LR_CUE: float = 0.001   # p01 / p21 (cue kernels, higher lr)

    N_11: int = 3
    N_01: int = 3
    N_21: int = 3

    CONTACT_TARGET: float = 0.13  # target density beyond which contact loss saturates

    # --- Sample pool (Growing-CA style) for the cue2-contact rollout ---
    POOL_SIZE: int = 512
    BATCH_C2C: int = 8
    POOL_WARMUP: int = 80
    RESEED_K: int = 3

    LOSS_LAST: int = 10  # nb of final rollout steps over which L2 shape loss is evaluated

    SNAPSHOT_EVERY: int = 10  # snapshot banks every N iterations (+ final iter)


@dataclass(frozen=True)
class RunConfig:
    """One of the six interchangeable trainings."""

    name: str
    loss_type: Literal["mass", "l2"]
    use_pool: bool
    cue_off: bool

    @property
    def w_contact(self) -> float:
        return 3.0

    @property
    def w_c2cont(self) -> float:
        # Matches the notebook exactly: no-pool runs use 5/2, pool runs use
        # 96.0 (documented there as "12 x (80 / LOSS_LAST)" scale compensation).
        return 96.0 if self.use_pool else 5.0 / 2.0


RUN_CONFIGS: Dict[str, RunConfig] = {
    cfg.name: cfg
    for cfg in [
        RunConfig("mass_loss_no_pool", loss_type="mass", use_pool=False, cue_off=False),
        RunConfig("mass_loss_no_pool_cue_off", loss_type="mass", use_pool=False, cue_off=True),
        RunConfig("mass_loss_pool", loss_type="mass", use_pool=True, cue_off=False),
        RunConfig("mass_loss_pool_cue_off", loss_type="mass", use_pool=True, cue_off=True),
        RunConfig("l2_loss_pool", loss_type="l2", use_pool=True, cue_off=False),
        RunConfig("l2_loss_pool_cue_off", loss_type="l2", use_pool=True, cue_off=True),
    ]
}
