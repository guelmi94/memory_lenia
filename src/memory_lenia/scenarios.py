"""Builds the cue masks and the five scenario states shared by every
training run and every inference script:
  nocue, contact (cue1 near), far (cue1 far), cue2_contact, cue2_far.
"""
from dataclasses import dataclass

import torch

from .lenia import LeniaSystem


@dataclass
class Scenarios:
    """All cue masks and initial states for one (size, device) grid."""
    cue_contact: torch.Tensor
    cue_far: torch.Tensor
    cue2_contact: torch.Tensor
    cue2_far: torch.Tensor
    cue_mask: torch.Tensor  # zeroes out channels 0 and 2, keeps channel 1

    S_nocue0: torch.Tensor
    S_contact0: torch.Tensor
    S_far0: torch.Tensor
    S_cue2_contact0: torch.Tensor
    S_cue2_far0: torch.Tensor

    A_seed: torch.Tensor
    mean_init: float


def build_scenarios(system: LeniaSystem, radius: int = 6) -> Scenarios:
    size = system.size
    device = system.device

    A_seed = system.make_seed()
    mean_init = A_seed.mean().item()

    yy, xx = torch.meshgrid(
        torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij"
    )

    cx_c, cy_c = size // 2 + 4, size // 2
    cx_f, cy_f = size - radius - 2, radius + 2
    cx2_c, cy2_c = size // 2 - 4, size // 2
    cx2_f, cy2_f = radius + 2, size - radius - 2

    cue_contact = (((xx - cx_c) ** 2 + (yy - cy_c) ** 2) <= radius ** 2).float()[None, None]
    cue_far = (((xx - cx_f) ** 2 + (yy - cy_f) ** 2) <= radius ** 2).float()[None, None]
    cue2_contact = (((xx - cx2_c) ** 2 + (yy - cy2_c) ** 2) <= radius ** 2).float()[None, None]
    cue2_far = (((xx - cx2_f) ** 2 + (yy - cy2_f) ** 2) <= radius ** 2).float()[None, None]

    cue_mask = torch.tensor([0., 1., 0.], device=device).view(1, 3, 1, 1)

    def state(c0=None, c2=None) -> torch.Tensor:
        S = torch.zeros(1, 3, size, size, device=device)
        S[:, 1:2] = A_seed
        if c0 is not None:
            S[:, 0:1] = c0
        if c2 is not None:
            S[:, 2:3] = c2
        return S

    return Scenarios(
        cue_contact=cue_contact,
        cue_far=cue_far,
        cue2_contact=cue2_contact,
        cue2_far=cue2_far,
        cue_mask=cue_mask,
        S_nocue0=state(),
        S_contact0=state(c0=cue_contact),
        S_far0=state(c0=cue_far),
        S_cue2_contact0=state(c2=cue2_contact),
        S_cue2_far0=state(c2=cue2_far),
        A_seed=A_seed,
        mean_init=mean_init,
    )
