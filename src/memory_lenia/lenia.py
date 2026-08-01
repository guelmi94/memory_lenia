"""Core 3-channel Lenia system (notebook section II).

Channels are, in order: cue1 (A0), creature (A1), cue2 (A2). Only the
creature channel evolves; cue channels are static "boundary conditions"
that the creature channel's kernel banks (p11, p01, p21) react to.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

# Canonical Orbium creature pattern (Lenia reference solitary wave).
ORB = np.array([
    [0, 0, 0, 0, 0, 0, 0.1, 0.14, 0.1, 0, 0, 0.03, 0.03, 0, 0, 0.3, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0.08, 0.24, 0.3, 0.3, 0.18, 0.14, 0.15, 0.16, 0.15, 0.09, 0.2, 0, 0, 0, 0],
    [0, 0, 0, 0, 0.15, 0.34, 0.44, 0.46, 0.38, 0.18, 0.14, 0.11, 0.13, 0.19, 0.18, 0.45, 0, 0, 0, 0],
    [0, 0, 0, 0.06, 0.13, 0.39, 0.5, 0.5, 0.37, 0.06, 0, 0, 0, 0.02, 0.16, 0.68, 0, 0, 0, 0],
    [0, 0, 0, 0.11, 0.17, 0.17, 0.33, 0.4, 0.38, 0.28, 0.14, 0, 0, 0, 0, 0, 0.18, 0.42, 0, 0],
    [0, 0, 0.09, 0.18, 0.13, 0.06, 0.08, 0.26, 0.32, 0.32, 0.27, 0, 0, 0, 0, 0, 0, 0.82, 0, 0],
    [0.27, 0, 0.16, 0.12, 0, 0, 0, 0.25, 0.38, 0.44, 0.45, 0.34, 0, 0, 0, 0, 0, 0.22, 0.17, 0],
    [0, 0.07, 0.2, 0.02, 0, 0, 0, 0.31, 0.48, 0.57, 0.6, 0.57, 0, 0, 0, 0, 0, 0, 0.49, 0],
    [0, 0.59, 0.19, 0, 0, 0, 0, 0.2, 0.57, 0.69, 0.76, 0.76, 0.49, 0, 0, 0, 0, 0, 0.36, 0],
    [0, 0.58, 0.19, 0, 0, 0, 0, 0, 0.67, 0.83, 0.9, 0.92, 0.87, 0.12, 0, 0, 0, 0, 0.22, 0.07],
    [0, 0, 0.46, 0, 0, 0, 0, 0, 0.7, 0.93, 1, 1, 1, 0.61, 0, 0, 0, 0, 0.18, 0.11],
    [0, 0, 0.82, 0, 0, 0, 0, 0, 0.47, 1, 1, 0.98, 1, 0.96, 0.27, 0, 0, 0, 0.19, 0.1],
    [0, 0, 0.46, 0, 0, 0, 0, 0, 0.25, 1, 1, 0.84, 0.92, 0.97, 0.54, 0.14, 0.04, 0.1, 0.21, 0.05],
    [0, 0, 0, 0.4, 0, 0, 0, 0, 0.09, 0.8, 1, 0.82, 0.8, 0.85, 0.63, 0.31, 0.18, 0.19, 0.2, 0.01],
    [0, 0, 0, 0.36, 0.1, 0, 0, 0, 0.05, 0.54, 0.86, 0.79, 0.74, 0.72, 0.6, 0.39, 0.28, 0.24, 0.13, 0],
    [0, 0, 0, 0.01, 0.3, 0.07, 0, 0, 0.08, 0.36, 0.64, 0.7, 0.64, 0.6, 0.51, 0.39, 0.29, 0.19, 0.04, 0],
    [0, 0, 0, 0, 0.1, 0.24, 0.14, 0.1, 0.15, 0.29, 0.45, 0.53, 0.52, 0.46, 0.4, 0.31, 0.21, 0.08, 0, 0],
    [0, 0, 0, 0, 0, 0.08, 0.21, 0.21, 0.22, 0.29, 0.36, 0.39, 0.37, 0.33, 0.26, 0.18, 0.09, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0.03, 0.13, 0.19, 0.22, 0.24, 0.24, 0.23, 0.18, 0.13, 0.05, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0.02, 0.06, 0.08, 0.09, 0.07, 0.05, 0.01, 0, 0, 0, 0, 0],
], dtype=np.float32)

DT_FIXED = 0.1  # fixed integration step used everywhere in the notebook


# --------------------------------------------------------------------------
# Kernel banks: a "bank" is an nn.ParameterDict of per-kernel (R, sk, mu, sg, h)
# arrays, i.e. a small mixture of ring kernels driving one target channel.
# --------------------------------------------------------------------------

def fixed_bank(n: int, R: float, sk: float, mu: float, sg: float, h: float,
                device: torch.device) -> nn.ParameterDict:
    """A bank of n kernels all initialized to the same (R, sk, mu, sg, h)."""
    return nn.ParameterDict(dict(
        R=nn.Parameter(torch.full((n,), R, device=device)),
        sk=nn.Parameter(torch.full((n,), sk, device=device)),
        mu=nn.Parameter(torch.full((n,), mu, device=device)),
        sg=nn.Parameter(torch.full((n,), sg, device=device)),
        h=nn.Parameter(torch.full((n,), h, device=device)),
    ))


def random_bank(n: int, R_rng: Tuple[float, float], sk_rng: Tuple[float, float],
                 mu_rng: Tuple[float, float], sg_rng: Tuple[float, float],
                 device: torch.device,
                 h_rng: Tuple[float, float] = (1.0, 1.0)) -> nn.ParameterDict:
    """A bank of n kernels with parameters drawn uniformly from the given ranges."""
    return nn.ParameterDict(dict(
        R=nn.Parameter(torch.empty(n, device=device).uniform_(*R_rng)),
        sk=nn.Parameter(torch.empty(n, device=device).uniform_(*sk_rng)),
        mu=nn.Parameter(torch.empty(n, device=device).uniform_(*mu_rng)),
        sg=nn.Parameter(torch.empty(n, device=device).uniform_(*sg_rng)),
        h=nn.Parameter(torch.empty(n, device=device).uniform_(*h_rng)),
    ))


def bank_from_dict(d: Dict[str, list], device: torch.device) -> nn.ParameterDict:
    """Build a bank (trainable) from plain python lists, e.g. loaded from JSON."""
    return nn.ParameterDict({
        k: nn.Parameter(torch.tensor(v, device=device, dtype=torch.float32))
        for k, v in d.items()
    })


def bank_from_dict_frozen(d: Dict[str, list], device: torch.device) -> nn.ParameterDict:
    """Build a bank from plain python lists for *inference only* (no grad tracking
    needed, but kept as ParameterDict for API symmetry with the trainable banks).
    """
    return nn.ParameterDict({
        k: torch.tensor(v, device=device, dtype=torch.float32) for k, v in d.items()
    })


def clamp_bank(b: nn.ParameterDict) -> None:
    """In-place clamp to keep kernel parameters in valid/stable ranges."""
    b["R"].clamp_(min=1.0)
    b["sk"].clamp_(1e-3, 2.0)
    b["mu"].clamp_(0.01, 0.99)
    b["sg"].clamp_(1e-3, 1.0)
    b["h"].clamp_(min=0.0)  # positive weight


def bank_to_lists(bank) -> Dict[str, list]:
    """Bank (or plain dict of tensors) -> dict of python lists, for JSON export."""
    out = {}
    for k, v in bank.items():
        t = v.detach().cpu() if torch.is_tensor(v) else v
        out[k] = t.tolist() if hasattr(t, "tolist") else t
    return out


def default_fixed_banks(device: torch.device) -> Tuple[nn.ParameterDict, nn.ParameterDict, nn.ParameterDict]:
    """The hardcoded initial banks used by every training run in the notebook
    (init tag: lenia5_init_20260630_121003).
    """
    p11 = bank_from_dict({
        "R": [16.987995147705078, 12.0, 20.0],
        "h": [3.0, 0.3, 0.3],
        "mu": [0.475149929523468, 0.30, 0.60],
        "sg": [0.3211611211299896, 0.15, 0.20],
        "sk": [0.1098901703953743, 0.15, 0.12],
    }, device)
    p01 = bank_from_dict({
        "R": [8.100221633911133, 8.66578483581543, 11.046880722045898],
        "h": [0.4052830636501312, 0.37911415100097656, 0.2811740040779114],
        "mu": [0.448379784822464, 0.5181770324707031, 0.5044550895690918],
        "sg": [0.20867660641670227, 0.22862198948860168, 0.3153124749660492],
        "sk": [0.1988685578107834, 0.2216530740261078, 0.24442249536514282],
    }, device)
    p21 = bank_from_dict({
        "R": [10.308609962463379, 10.209406852722168, 8.226818084716797],
        "h": [0.4396858215332031, 0.34866729378700256, 0.3143133521080017],
        "mu": [0.5580890774726868, 0.578795850276947, 0.48161211609840393],
        "sg": [0.316454142332077, 0.25205376744270325, 0.23157554864883423],
        "sk": [0.19051295518875122, 0.20055228471755981, 0.17073780298233032],
    }, device)
    return p11, p01, p21


# --------------------------------------------------------------------------
# The Lenia system: seed / kernel / growth / convolution / step.
# --------------------------------------------------------------------------

class LeniaSystem:
    """Encapsulates the grid size + device so kernel/seed/step helpers don't
    need those threaded through every call (notebook section II).
    """

    def __init__(self, size: int, device: torch.device):
        self.size = size
        self.device = device

    def make_seed(self) -> torch.Tensor:
        """Canonical Orbium, centered, in a single-channel [1,1,size,size] grid."""
        A = torch.zeros(1, 1, self.size, self.size, device=self.device)
        h, w = ORB.shape
        y0, x0 = (self.size - h) // 2, (self.size - w) // 2
        A[0, 0, y0:y0 + h, x0:x0 + w] = torch.from_numpy(ORB).to(self.device)
        return torch.roll(A, shifts=1, dims=-1)

    def make_kernel(self, R: torch.Tensor, sig_k: torch.Tensor) -> torch.Tensor:
        c = torch.arange(self.size, device=self.device) - self.size // 2
        yy, xx = torch.meshgrid(c.float(), c.float(), indexing="ij")
        r = torch.sqrt(xx ** 2 + yy ** 2) / R.clamp(min=1.0)
        K = torch.exp(-((r - 0.5) ** 2) / (2 * (sig_k / R.clamp(min=1.0)) ** 2)) * \
            torch.sigmoid((1.0 - r) * 30.0)
        return (K / (K.sum() + 1e-8))[None, None]

    @staticmethod
    def growth(U: torch.Tensor, mu: torch.Tensor, sig_g: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.exp(-((U - mu) ** 2) / (2 * sig_g ** 2 + 1e-8)) - 1.0

    def conv_u(self, A: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
        U = torch.fft.irfft2(torch.fft.rfft2(A) * torch.fft.rfft2(K), s=(self.size, self.size))
        return torch.roll(U, shifts=(self.size // 2, self.size // 2), dims=(-2, -1))

    def bank_drive(self, A: torch.Tensor, bank: nn.ParameterDict) -> torch.Tensor:
        """Sum of growth contributions from every kernel in the bank, normalized
        by kernel count (mean, not sum, of the per-kernel drives).
        """
        Ru = bank["R"].clamp(min=1.0)
        sku = bank["sk"].clamp(1e-3, 2.0)
        muu = bank["mu"].clamp(0.01, 0.99)
        sgu = bank["sg"].clamp(1e-3, 1.0)
        hu = bank["h"].clamp(min=0.0)
        g = torch.zeros_like(A)
        for i in range(Ru.numel()):
            U = self.conv_u(A, self.make_kernel(Ru[i], sku[i]))
            g = g + hu[i] * self.growth(U, muu[i], sgu[i])
        return g / max(Ru.numel(), 1)

    def step(self, S: torch.Tensor, p11: nn.ParameterDict, p01: nn.ParameterDict,
              p21: nn.ParameterDict, dt: float = DT_FIXED, training: bool = True) -> torch.Tensor:
        """One Euler step of the 3-channel system. Only the creature channel
        (index 1) evolves; cue channels (0 and 2) pass through unchanged.
        """
        A0, A1, A2 = S[:, 0:1], S[:, 1:2], S[:, 2:3]
        A1n = A1 + dt * (
            self.bank_drive(A1, p11) + self.bank_drive(A0, p01) + self.bank_drive(A2, p21)
        )
        if training:
            # straight-through clamp: forward value is clamped, gradient passes through
            A1n = A1n + (A1n.clamp(0, 1) - A1n).detach()
        else:
            A1n = A1n.clamp(0, 1)
        return torch.cat([A0, A1n, A2], dim=1)
