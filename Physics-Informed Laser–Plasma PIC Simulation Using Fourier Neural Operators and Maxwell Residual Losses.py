"""
laser_plasma_fno.py
===================
WarpX/PICMI laser-plasma PIC simulation with a Fourier Neural Operator (FNO)
surrogate that learns the time-evolution operator G : uⁿ → uⁿ⁺¹, trained
with combined data MSE + grid-based 8-Maxwell-residual loss + K-step
autoregressive rollout loss.

WHY THIS REPLACES THE PINN
--------------------------
A coordinate PINN is a surrogate for the SOLUTION u(x,t) — outside its
training support in t it has nothing to extrapolate from. An FNO is a
surrogate for the TIME-EVOLUTION OPERATOR — applying it N times = integrating
N timesteps, structurally analogous to FDTD itself. For hyperbolic PDEs
like Maxwell's, this is the right object to learn.

THE 8 MAXWELL RESIDUALS — GRID-DERIVED, NOT AUTOGRAD
----------------------------------------------------
Computed on the time-centered average uⁿ⁺¹⁄² = ½(uⁿ + uⁿ⁺¹) using 2nd-order
central finite differences in space (torch.roll for periodic x,y; one-sided
at z-boundaries), with forward differences in time between the FNO's input
and output. Source-free vacuum form, masked to the vacuum half-box.

  R1  Gauss-E      ∂ξ Êx + ∂η Êy + ∂ζ Êz                  [at τ = n+½]
  R2  Gauss-B      ∂ξ B̂x + ∂η B̂y + ∂ζ B̂z
  R3  Faraday-x    (∂η Êz − ∂ζ Êy)|ₙ₊½ + (B̂xⁿ⁺¹ − B̂xⁿ)/Δτ
  R4  Faraday-y    (∂ζ Êx − ∂ξ Êz)|ₙ₊½ + (B̂yⁿ⁺¹ − B̂yⁿ)/Δτ
  R5  Faraday-z    (∂ξ Êy − ∂η Êx)|ₙ₊½ + (B̂zⁿ⁺¹ − B̂zⁿ)/Δτ
  R6  Ampère-x     (∂η B̂z − ∂ζ B̂y)|ₙ₊½ − (Êxⁿ⁺¹ − Êxⁿ)/Δτ
  R7  Ampère-y     (∂ζ B̂x − ∂ξ B̂z)|ₙ₊½ − (Êyⁿ⁺¹ − Êyⁿ)/Δτ
  R8  Ampère-z     (∂ξ B̂y − ∂η B̂x)|ₙ₊½ − (Êzⁿ⁺¹ − Êzⁿ)/Δτ

MULTI-STEP ROLLOUT LOSS  (the critical piece)
---------------------------------------------
Training on (uⁿ, uⁿ⁺¹) one-step pairs minimizes 1-step error; multi-step
error is unbounded. Each training iter additionally rolls the FNO forward
K steps and supervises against uⁿ⁺ᵏ for k=1..K. This bounds the effective
operator norm of G along the trajectory and is what makes the autoregressive
inference at steps 101-200 stay stable.

ARCHITECTURE
------------
FNO3d:  lift(6→W) → [SpectralConv3d_lowmodes + 1×1×1Conv → GELU] ×L → proj(W→6)
With top-level residual: y = x + body(x)  (predict the delta, not the next state)

MEMORY (osx-arm64 budget)
-------------------------
Default knobs (FNO_WIDTH=20, MODES=(8,8,12), L=4, K_ROLLOUT=3, BUFFER=40)
peak roughly at 5-6 GB during training. If tight: lower K_ROLLOUT to 2,
FNO_WIDTH to 16, or BUFFER_SIZE to 25. Inference (steps 101-200) is much
lighter: ~500 MB.

OUTPUTS
-------
  Same diagnostic plots as the PINN version, plus:
    FNO_Training_History.png   8 residual MSEs + data/PDE/rollout loss curves
"""

from __future__ import annotations

# ── stdlib ───────────────────────────────────────────────────────────────────
import os
import gc
import glob
import sys
import warnings
import traceback
from collections import deque
from dataclasses import dataclass, field

# ── third-party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import imageio.v2 as imageio

# ── WarpX ────────────────────────────────────────────────────────────────────
from pywarpx import picmi, callbacks, fields

# ── environment ──────────────────────────────────────────────────────────────
warnings.filterwarnings("ignore", message=".*fields wrapper is now obsolete.*")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MKL_WARNINGS_AS_ERRORS"] = "0"
torch.set_num_threads(1)


# ════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Config:
    # — Physical constants —
    C:    float = 2.998e8
    EPS0: float = 8.854e-12
    ME:   float = 9.109e-31
    QE:   float = 1.602e-19

    # — Grid —
    NX: int = 128
    NY: int = 128
    NZ: int = 256
    LX: float = 10e-6
    LY: float = 10e-6
    LZ: float = 20e-6

    # — Laser —
    LAMBDA0:  float = 800e-9
    WAIST:    float = 5e-6
    DURATION: float = 30e-15
    A0:       float = 0.5

    # — Plasma —
    N_PLASMA:          float = 1e24
    PLASMA_START_FRAC: float = 0.30

    # — Run length —
    MAX_STEPS:     int = 200
    ML_START_STEP: int = 100

    # — FNO architecture —
    FNO_WIDTH:   int        = 20
    FNO_MODES:   tuple      = (8, 8, 12)
    FNO_LAYERS:  int        = 4

    # — FNO training —
    TRAIN_EVERY:    int   = 25
    PINN_ITERS:     int   = 150       # iters per training call
    K_ROLLOUT:      int   = 3         # multi-step rollout horizon
    BUFFER_SIZE:    int   = 40        # consecutive snapshots stored (float32)
    LEARNING_RATE:  float = 1e-3
    WEIGHT_DECAY:   float = 1e-4
    LAMBDA_PDE:     float = 0.05      # PDE residual weight
    LAMBDA_ROLL:    float = 1.0       # rollout supervision weight
    GRAD_CLIP:      float = 1.0

    # — Derived —
    DX:           float        = field(init=False)
    DY:           float        = field(init=False)
    DZ:           float        = field(init=False)
    DT:           float        = field(init=False)
    DXI:          float        = field(init=False)   # scaled spacings
    DETA:         float        = field(init=False)
    DZETA:        float        = field(init=False)
    DTAU:         float        = field(init=False)
    BASE_DIR:     str          = field(init=False)
    DEVICE:       torch.device = field(init=False)

    def __post_init__(self):
        _set = lambda k, v: object.__setattr__(self, k, v)
        _set("DX", self.LX / self.NX)
        _set("DY", self.LY / self.NY)
        _set("DZ", self.LZ / self.NZ)
        dt = 0.99 * self.DZ / (self.C * np.sqrt(3))
        _set("DT", dt)
        # scaled spacings (length scale = LZ; time scale = LZ/c)
        _set("DXI",   self.LX / (self.NX * self.LZ))
        _set("DETA",  self.LY / (self.NY * self.LZ))
        _set("DZETA", 1.0 / self.NZ)
        _set("DTAU",  self.C * dt / self.LZ)
        try:
            base = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            base = os.getcwd()
        _set("BASE_DIR", base)
        _set("DEVICE", torch.device("cuda" if torch.cuda.is_available() else "cpu"))


CFG = Config()


# ════════════════════════════════════════════════════════════════════════════
# 2. SIMULATION STATE
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class SimState:
    current_step: int = 0
    ai_state_scaled: np.ndarray | None = None      # current AI rollout state (scaled)

    energy_steps:     list[int]        = field(default_factory=list)
    energy_E:         list[float]      = field(default_factory=list)
    energy_B:         list[float]      = field(default_factory=list)
    physics_steps:    list[int]        = field(default_factory=list)
    physics_ez_lines: list[np.ndarray] = field(default_factory=list)

    ai_steps:         list[int]        = field(default_factory=list)
    ai_ez_lines:      list[np.ndarray] = field(default_factory=list)
    diff_relative_l2: list[float]      = field(default_factory=list)

    fno_train_iter:    list[int]              = field(default_factory=list)
    fno_loss_total:    list[float]            = field(default_factory=list)
    fno_loss_data:     list[float]            = field(default_factory=list)
    fno_loss_pde:      list[float]            = field(default_factory=list)
    fno_loss_roll:     list[float]            = field(default_factory=list)
    fno_residuals:     dict[str, list[float]] = field(default_factory=lambda: {
        k: [] for k in ("gauss_E", "gauss_B",
                        "faraday_x", "faraday_y", "faraday_z",
                        "ampere_x", "ampere_y", "ampere_z")
    })


STATE = SimState()


# ════════════════════════════════════════════════════════════════════════════
# 3. NORMALIZATION  (E ↔ B coupling enforced by factor c)
# ════════════════════════════════════════════════════════════════════════════

class MaxwellNormalizer:
    """Ê = E/E_scale,  B̂ = c·B/E_scale.  Makes residuals unit-coefficient."""

    def __init__(self, momentum: float = 0.1):
        self.momentum = momentum
        self.E_scale: float | None = None

    def update(self, raw: np.ndarray) -> None:
        peak = float(np.max(np.abs(raw[:3]))) + 1e-30
        if self.E_scale is None:
            self.E_scale = peak
        else:
            self.E_scale = (1 - self.momentum) * self.E_scale + self.momentum * peak

    def normalize(self, raw: np.ndarray) -> np.ndarray:
        s = np.empty_like(raw)
        s[:3] = raw[:3] / self.E_scale
        s[3:] = (CFG.C * raw[3:]) / self.E_scale
        return s

    def denormalize(self, scaled: np.ndarray) -> np.ndarray:
        r = np.empty_like(scaled)
        r[:3] = scaled[:3] * self.E_scale
        r[3:] = scaled[3:] * self.E_scale / CFG.C
        return r


NORM = MaxwellNormalizer()


# ════════════════════════════════════════════════════════════════════════════
# 4. SNAPSHOT BUFFER  (rolling deque of CONSECUTIVE scaled grid snapshots)
# ════════════════════════════════════════════════════════════════════════════

class SnapshotBuffer:
    """
    Maintains the last BUFFER_SIZE consecutive scaled field grids in
    chronological order so we can sample (n, n+1, ..., n+K) sequences.
    """

    def __init__(self, maxlen: int):
        self.snapshots: deque[np.ndarray] = deque(maxlen=maxlen)
        self.steps:     deque[int]        = deque(maxlen=maxlen)

    def push(self, step: int, scaled: np.ndarray) -> None:
        self.snapshots.append(scaled.astype(np.float32, copy=True))
        self.steps.append(step)

    def __len__(self) -> int:
        return len(self.snapshots)

    def sample_sequence(self, k_plus_one: int) -> list[np.ndarray] | None:
        """Return k_plus_one consecutive snapshots, or None if not enough data."""
        if len(self) < k_plus_one:
            return None
        max_start = len(self) - k_plus_one
        start = np.random.randint(0, max_start + 1)
        return [self.snapshots[start + i] for i in range(k_plus_one)]


BUFFER = SnapshotBuffer(maxlen=CFG.BUFFER_SIZE)


# ════════════════════════════════════════════════════════════════════════════
# 5. VACUUM MASK  (residual loss only where source-free Maxwell is correct)
# ════════════════════════════════════════════════════════════════════════════

def make_vacuum_mask() -> torch.Tensor:
    """1.0 in z < PLASMA_START_FRAC·LZ, 0.0 in plasma. Shape (1,1,NX,NY,NZ)."""
    mask = torch.zeros(1, 1, CFG.NX, CFG.NY, CFG.NZ, dtype=torch.float32)
    n_vac = int(CFG.PLASMA_START_FRAC * CFG.NZ)
    mask[..., :n_vac] = 1.0
    return mask.to(CFG.DEVICE)


# ════════════════════════════════════════════════════════════════════════════
# 6. FOURIER NEURAL OPERATOR — 3D
# ════════════════════════════════════════════════════════════════════════════

class SpectralConv3d(nn.Module):
    """
    Low-mode spectral convolution: FFT → truncate to (mx,my,mz) modes →
    learned complex linear mix per mode → IFFT. The 4 weight blocks cover
    the four corners of the rfftn output (z keeps only +modes by Hermitian
    symmetry of real-input FFT; x and y span ±).
    """

    def __init__(self, in_ch: int, out_ch: int, modes: tuple[int, int, int]):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.mx, self.my, self.mz = modes
        scale = 1.0 / (in_ch * out_ch)

        def make_weight():
            # last dim of 2 = (real, imag) parts of complex weight
            return nn.Parameter(
                scale * torch.randn(in_ch, out_ch, self.mx, self.my, self.mz, 2)
            )
        self.w1 = make_weight()
        self.w2 = make_weight()
        self.w3 = make_weight()
        self.w4 = make_weight()

    @staticmethod
    def _cmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: (B, in, X, Y, Z) cfloat;  w: (in, out, X, Y, Z, 2) float
        wc = torch.complex(w[..., 0], w[..., 1])
        return torch.einsum("bixyz,ioxyz->boxyz", x, wc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        xf = torch.fft.rfftn(x, dim=[-3, -2, -1])
        outf = torch.zeros(
            B, self.out_ch, xf.shape[-3], xf.shape[-2], xf.shape[-1],
            dtype=torch.cfloat, device=x.device,
        )
        mx, my, mz = self.mx, self.my, self.mz
        outf[:, :, :mx,  :my,  :mz] = self._cmul(xf[:, :, :mx,  :my,  :mz], self.w1)
        outf[:, :, -mx:, :my,  :mz] = self._cmul(xf[:, :, -mx:, :my,  :mz], self.w2)
        outf[:, :, :mx,  -my:, :mz] = self._cmul(xf[:, :, :mx,  -my:, :mz], self.w3)
        outf[:, :, -mx:, -my:, :mz] = self._cmul(xf[:, :, -mx:, -my:, :mz], self.w4)
        return torch.fft.irfftn(outf, s=x.shape[-3:])


class FNOBlock3d(nn.Module):
    """Spectral mix + pointwise residual conv + GELU."""
    def __init__(self, channels: int, modes: tuple[int, int, int]):
        super().__init__()
        self.spectral  = SpectralConv3d(channels, channels, modes)
        self.pointwise = nn.Conv3d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spectral(x) + self.pointwise(x))


class FieldFNO(nn.Module):
    """
    6 → 6 channel time-evolution operator.
    Top-level residual: predicts the DELTA so a near-zero output ≈ identity.
    """
    def __init__(self):
        super().__init__()
        W = CFG.FNO_WIDTH
        self.lift  = nn.Conv3d(6, W, 1)
        self.blocks = nn.ModuleList([
            FNOBlock3d(W, CFG.FNO_MODES) for _ in range(CFG.FNO_LAYERS)
        ])
        self.proj1 = nn.Conv3d(W, 2 * W, 1)
        self.proj2 = nn.Conv3d(2 * W, 6, 1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h = self.lift(u)
        for b in self.blocks:
            h = b(h)
        delta = self.proj2(F.gelu(self.proj1(h)))
        return u + delta


# ════════════════════════════════════════════════════════════════════════════
# 7. GRID FINITE-DIFFERENCE OPERATORS + 8 MAXWELL RESIDUALS
# ════════════════════════════════════════════════════════════════════════════

def grad_x(u: torch.Tensor, dx: float) -> torch.Tensor:
    """Central FD, periodic BC (transverse x)."""
    return (torch.roll(u, -1, dims=-3) - torch.roll(u, 1, dims=-3)) / (2 * dx)


def grad_y(u: torch.Tensor, dy: float) -> torch.Tensor:
    """Central FD, periodic BC (transverse y)."""
    return (torch.roll(u, -1, dims=-2) - torch.roll(u, 1, dims=-2)) / (2 * dy)


def grad_z(u: torch.Tensor, dz: float) -> torch.Tensor:
    """Central FD interior, one-sided at z-boundaries (open BC)."""
    g = torch.zeros_like(u)
    g[..., 1:-1] = (u[..., 2:]  - u[..., :-2]) / (2 * dz)
    g[..., 0]    = (u[..., 1]   - u[..., 0])   / dz
    g[..., -1]   = (u[..., -1]  - u[..., -2])  / dz
    return g


def maxwell_residuals_grid(u_n: torch.Tensor,
                           u_n1: torch.Tensor,
                           mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    All 8 source-free Maxwell residuals on the grid, returned as masked
    tensors of shape (B, 1, NX, NY, NZ). Caller computes ⟨R²⟩ over the
    mask support.
    """
    u_mid = 0.5 * (u_n + u_n1)
    Ex, Ey, Ez = u_mid[:, 0:1], u_mid[:, 1:2], u_mid[:, 2:3]
    Bx, By, Bz = u_mid[:, 3:4], u_mid[:, 4:5], u_mid[:, 5:6]

    dxi, deta, dze, dta = CFG.DXI, CFG.DETA, CFG.DZETA, CFG.DTAU

    # spatial derivatives (time-centered)
    dEx_dx = grad_x(Ex, dxi);  dEx_dy = grad_y(Ex, deta); dEx_dz = grad_z(Ex, dze)
    dEy_dx = grad_x(Ey, dxi);  dEy_dy = grad_y(Ey, deta); dEy_dz = grad_z(Ey, dze)
    dEz_dx = grad_x(Ez, dxi);  dEz_dy = grad_y(Ez, deta); dEz_dz = grad_z(Ez, dze)
    dBx_dx = grad_x(Bx, dxi);  dBx_dy = grad_y(Bx, deta); dBx_dz = grad_z(Bx, dze)
    dBy_dx = grad_x(By, dxi);  dBy_dy = grad_y(By, deta); dBy_dz = grad_z(By, dze)
    dBz_dx = grad_x(Bz, dxi);  dBz_dy = grad_y(Bz, deta); dBz_dz = grad_z(Bz, dze)

    # time derivatives (forward diff between n and n+1)
    dEx_dt = (u_n1[:, 0:1] - u_n[:, 0:1]) / dta
    dEy_dt = (u_n1[:, 1:2] - u_n[:, 1:2]) / dta
    dEz_dt = (u_n1[:, 2:3] - u_n[:, 2:3]) / dta
    dBx_dt = (u_n1[:, 3:4] - u_n[:, 3:4]) / dta
    dBy_dt = (u_n1[:, 4:5] - u_n[:, 4:5]) / dta
    dBz_dt = (u_n1[:, 5:6] - u_n[:, 5:6]) / dta

    R = {
        "gauss_E":   dEx_dx + dEy_dy + dEz_dz,
        "gauss_B":   dBx_dx + dBy_dy + dBz_dz,
        "faraday_x": (dEz_dy - dEy_dz) + dBx_dt,
        "faraday_y": (dEx_dz - dEz_dx) + dBy_dt,
        "faraday_z": (dEy_dx - dEx_dy) + dBz_dt,
        "ampere_x":  (dBz_dy - dBy_dz) - dEx_dt,
        "ampere_y":  (dBx_dz - dBz_dx) - dEy_dt,
        "ampere_z":  (dBy_dx - dBx_dy) - dEz_dt,
    }
    return {k: v * mask for k, v in R.items()}


def masked_mean_square(r: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (r ** 2).sum() / (mask.sum() + 1e-12)


# ════════════════════════════════════════════════════════════════════════════
# 8. FNO SURROGATE BUNDLE  (training + autoregressive inference)
# ════════════════════════════════════════════════════════════════════════════

class FNOSurrogateBundle:

    def __init__(self):
        self.model = FieldFNO().to(CFG.DEVICE)
        self.opt = torch.optim.AdamW(self.model.parameters(),
                                     lr=CFG.LEARNING_RATE,
                                     weight_decay=CFG.WEIGHT_DECAY)
        total_train_iters = CFG.PINN_ITERS * max(1, CFG.ML_START_STEP // CFG.TRAIN_EVERY)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=total_train_iters
        )
        self.vacuum_mask = make_vacuum_mask()
        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[FNO] initialized: {n_params:,} parameters, "
              f"width={CFG.FNO_WIDTH}, modes={CFG.FNO_MODES}, layers={CFG.FNO_LAYERS}")

    def train(self, buffer: SnapshotBuffer) -> None:
        if len(buffer) < CFG.K_ROLLOUT + 1:
            print(f"[FNO] skipping training: buffer has {len(buffer)} snapshots, "
                  f"need ≥ {CFG.K_ROLLOUT + 1}")
            return
        try:
            self.model.train()
            print(f"[FNO] training: snapshots={len(buffer)}, iters={CFG.PINN_ITERS}, "
                  f"K_rollout={CFG.K_ROLLOUT}")

            for it in range(CFG.PINN_ITERS):
                seq = buffer.sample_sequence(CFG.K_ROLLOUT + 1)
                if seq is None:
                    break
                # to device
                seq_t = [torch.from_numpy(s).unsqueeze(0).to(CFG.DEVICE) for s in seq]
                u0 = seq_t[0]

                # ── 1-step prediction (for data + PDE residual losses) ───
                u1_pred = self.model(u0)
                loss_data = F.mse_loss(u1_pred, seq_t[1])

                # 8 Maxwell residuals on the (u0 → u1_pred) pair
                R = maxwell_residuals_grid(u0, u1_pred, self.vacuum_mask)
                R_ms = {k: masked_mean_square(v, self.vacuum_mask) for k, v in R.items()}
                loss_pde = sum(R_ms.values())

                # ── K-step rollout supervision ───────────────────────────
                u_k = u1_pred                                     # already at k=1
                loss_roll = torch.zeros((), device=CFG.DEVICE)
                for k in range(1, CFG.K_ROLLOUT):
                    u_k = self.model(u_k)
                    loss_roll = loss_roll + F.mse_loss(u_k, seq_t[k + 1])
                loss_roll = loss_roll / max(1, CFG.K_ROLLOUT - 1)

                loss = (loss_data
                        + CFG.LAMBDA_PDE  * loss_pde
                        + CFG.LAMBDA_ROLL * loss_roll)

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), CFG.GRAD_CLIP)
                self.opt.step()
                self.sched.step()

                # diagnostics
                STATE.fno_train_iter.append(len(STATE.fno_train_iter))
                STATE.fno_loss_total.append(loss.item())
                STATE.fno_loss_data.append(loss_data.item())
                STATE.fno_loss_pde.append(loss_pde.item())
                STATE.fno_loss_roll.append(loss_roll.item())
                for k, ms in R_ms.items():
                    STATE.fno_residuals[k].append(ms.item())

                if it % 25 == 0 or it == CFG.PINN_ITERS - 1:
                    print(f"       └─ it {it:4d}  total={loss.item():.3e}  "
                          f"data={loss_data.item():.3e}  pde={loss_pde.item():.3e}  "
                          f"roll={loss_roll.item():.3e}  "
                          f"∇·E={R_ms['gauss_E'].item():.2e}  "
                          f"Far_x={R_ms['faraday_x'].item():.2e}")

                # explicit cleanup of rollout graph references
                del seq_t, u0, u1_pred, u_k, R, R_ms, loss, loss_data, loss_pde, loss_roll

            self.model.eval()
        except Exception as e:
            print(f"[FNO] training failed at step {STATE.current_step}: "
                  f"{type(e).__name__}: {e}")
            traceback.print_exc()
            self.model.eval()
        finally:
            gc.collect()

    @torch.no_grad()
    def step_forward(self, u_scaled: np.ndarray) -> np.ndarray | None:
        """One autoregressive timestep. uˆn → uˆn+1. Numpy in/out."""
        try:
            self.model.eval()
            x = torch.from_numpy(u_scaled).unsqueeze(0).to(CFG.DEVICE)
            y = self.model(x).squeeze(0).cpu().numpy()
            return y
        except Exception as e:
            print(f"[FNO] inference failed at step {STATE.current_step}: "
                  f"{type(e).__name__}: {e}")
            return None


SURROGATE = FNOSurrogateBundle()


# ════════════════════════════════════════════════════════════════════════════
# 9. WARPX SIMULATION BUILDER  (unchanged)
# ════════════════════════════════════════════════════════════════════════════

def build_simulation() -> picmi.Simulation:
    grid = picmi.Cartesian3DGrid(
        number_of_cells=[CFG.NX, CFG.NY, CFG.NZ],
        lower_bound=[0.0, 0.0, 0.0],
        upper_bound=[CFG.LX, CFG.LY, CFG.LZ],
        lower_boundary_conditions=["periodic", "periodic", "open"],
        upper_boundary_conditions=["periodic", "periodic", "open"],
        lower_boundary_conditions_particles=["periodic", "periodic", "absorbing"],
        upper_boundary_conditions_particles=["periodic", "periodic", "absorbing"],
    )
    solver = picmi.ElectromagneticSolver(grid=grid, method="Yee", cfl=0.99)

    plasma_dist = picmi.UniformDistribution(
        density=CFG.N_PLASMA,
        lower_bound=[0.0, 0.0, CFG.LZ * CFG.PLASMA_START_FRAC],
        upper_bound=[CFG.LX, CFG.LY, CFG.LZ],
        rms_velocity=[0.0, 0.0, 0.0],
    )
    electrons = picmi.Species(particle_type="electron", name="electrons",
                              initial_distribution=plasma_dist)
    ions = picmi.Species(particle_type="proton", name="ions",
                         initial_distribution=plasma_dist)

    laser = picmi.GaussianLaser(
        wavelength=CFG.LAMBDA0, waist=CFG.WAIST, duration=CFG.DURATION, a0=CFG.A0,
        polarization_direction=[1, 0, 0], propagation_direction=[0, 0, 1],
        focal_position=[CFG.LX / 2, CFG.LY / 2, CFG.LZ * 0.25],
        centroid_position=[CFG.LX / 2, CFG.LY / 2, 0.0],
    )
    laser_antenna = picmi.LaserAntenna(
        position=[CFG.LX / 2, CFG.LY / 2, 0.5 * CFG.DZ],
        normal_vector=[0, 0, 1],
    )

    sim = picmi.Simulation(solver=solver, max_steps=CFG.MAX_STEPS,
                           verbose=1, particle_shape="cubic")
    layout = picmi.GriddedLayout(grid=grid, n_macroparticle_per_cell=[2, 2, 2])
    sim.add_species(electrons, layout=layout)
    sim.add_species(ions,      layout=layout)
    sim.add_laser(laser, injection_method=laser_antenna)
    return sim


# ════════════════════════════════════════════════════════════════════════════
# 10. FIELD I/O HELPERS
# ════════════════════════════════════════════════════════════════════════════

def read_em_fields() -> tuple[np.ndarray, ...]:
    sl = (slice(None, CFG.NX), slice(None, CFG.NY), slice(None, CFG.NZ))
    return (fields.ExWrapper()[sl], fields.EyWrapper()[sl], fields.EzWrapper()[sl],
            fields.BxWrapper()[sl], fields.ByWrapper()[sl], fields.BzWrapper()[sl])


def stack_and_normalize() -> tuple[np.ndarray, np.ndarray]:
    raw = np.stack(read_em_fields(), axis=0).astype(np.float32)
    NORM.update(raw)
    return raw, NORM.normalize(raw)


# ════════════════════════════════════════════════════════════════════════════
# 11. PER-STEP PLOTTING  (unchanged)
# ════════════════════════════════════════════════════════════════════════════

def _save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(os.path.join(CFG.BASE_DIR, name), dpi=150)
    plt.close()


def _save_ex_heatmap(step: int, Ex: np.ndarray) -> None:
    Ex_slice = Ex[:, CFG.NY // 2, :]
    plt.figure(figsize=(10, 4))
    plt.imshow(Ex_slice.T, cmap="RdBu", origin="lower", aspect="auto",
               extent=[0, CFG.LZ * 1e6, 0, CFG.LX * 1e6])
    plt.title(f"Laser Pulse (Ex Field) - Step {step:04d}")
    plt.xlabel("Z-axis Propagation (µm)")
    plt.ylabel("X-axis Transverse (µm)")
    plt.colorbar(label="Electric Field (V/m)")
    _save(f"plot_Ex_step_{step:04d}.png")


def _save_ez_lineplot(step: int, Ez_line: np.ndarray) -> None:
    z_axis = np.linspace(0, CFG.LZ * 1e6, CFG.NZ)
    plt.figure(figsize=(10, 4))
    plt.plot(z_axis, Ez_line, color="purple", linewidth=2)
    plt.fill_between(z_axis, Ez_line, 0, where=(Ez_line < 0),
                     color="green", alpha=0.3, label="Accelerating Phase")
    plt.fill_between(z_axis, Ez_line, 0, where=(Ez_line > 0),
                     color="red",   alpha=0.3, label="Decelerating Phase")
    plt.title(f"Plasma Wakefield (Ez On-Axis) - Step {step:04d}")
    plt.xlabel("Z-axis Propagation (µm)")
    plt.ylabel("Electric Field Ez (V/m)")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.6)
    _save(f"plot_Ez_step_{step:04d}.png")


# ════════════════════════════════════════════════════════════════════════════
# 12. WARPX CALLBACKS
# ════════════════════════════════════════════════════════════════════════════

def cb_diagnostics() -> None:
    STATE.current_step += 1
    step = STATE.current_step
    Ex, Ey, Ez, Bx, By, Bz = read_em_fields()

    U_E = 0.5 * CFG.EPS0 * np.mean(Ex**2 + Ey**2 + Ez**2)
    U_B = 0.5 / (CFG.EPS0 * CFG.C**2) * np.mean(Bx**2 + By**2 + Bz**2)
    STATE.energy_steps.append(step)
    STATE.energy_E.append(U_E)
    STATE.energy_B.append(U_B)

    Ez_line = Ez[CFG.NX // 2, CFG.NY // 2, :]
    STATE.physics_steps.append(step)
    STATE.physics_ez_lines.append(Ez_line.copy())

    print(f"[Step {step:04d}]  U_E = {U_E:.4e} J/m³  |  "
          f"U_B = {U_B:.4e} J/m³  |  U_tot = {U_E + U_B:.4e} J/m³")

    if step % 10 == 0:
        _save_ex_heatmap(step, Ex)
        _save_ez_lineplot(step, Ez_line)
    if step % 50 == 0:
        np.save(os.path.join(CFG.BASE_DIR, f"fields_{step:04d}.npy"),
                np.stack([Ex, Ey, Ez, Bx, By, Bz], axis=0))


def cb_ai_rollout() -> None:
    """
    FNO workflow:
      • Steps 1-100: push consecutive scaled snapshots to buffer, train FNO
        at TRAIN_EVERY cadence with data + PDE residual + K-step rollout loss.
      • At step 100: snapshot the WarpX state as the AI rollout seed.
      • Steps 101-200: apply FNO once per step autoregressively, comparing
        the central-axis Ez against WarpX truth.
    """
    step = STATE.current_step
    raw, scaled = stack_and_normalize()

    # ── Training window ──
    if step <= CFG.ML_START_STEP:
        BUFFER.push(step, scaled)

    if step > 0 and step % CFG.TRAIN_EVERY == 0 and step <= CFG.ML_START_STEP:
        print(f"[FNO] training trigger at step {step}  "
              f"(buffer={len(BUFFER)}, E_scale={NORM.E_scale:.3e})")
        SURROGATE.train(BUFFER)

    # ── Handoff: seed AI rollout from WarpX state ──
    if step == CFG.ML_START_STEP:
        STATE.ai_state_scaled = scaled.copy()
        print(f"[FNO] handoff at step {step}. WarpX continues uninterrupted; "
              f"FNO begins autoregressive shadow rollout next step.")

    # ── Shadow rollout: one FNO step per WarpX step, compare on-axis ──
    if step > CFG.ML_START_STEP and STATE.ai_state_scaled is not None:
        next_scaled = SURROGATE.step_forward(STATE.ai_state_scaled)
        if next_scaled is None:
            return
        STATE.ai_state_scaled = next_scaled

        ai_raw = NORM.denormalize(next_scaled)
        ai_ez_line = ai_raw[2, CFG.NX // 2, CFG.NY // 2, :].copy()
        truth_ez   = raw[2, CFG.NX // 2, CFG.NY // 2, :]
        rel_err = float(np.linalg.norm(ai_ez_line - truth_ez) /
                        (np.linalg.norm(truth_ez) + 1e-12))

        STATE.ai_steps.append(step)
        STATE.ai_ez_lines.append(ai_ez_line)
        STATE.diff_relative_l2.append(rel_err)
        print(f"[FNO shadow step={step}] relative L2 vs physics: {rel_err:.4f}")


# ════════════════════════════════════════════════════════════════════════════
# 13. POST-PROCESSING
# ════════════════════════════════════════════════════════════════════════════

def _param_text() -> str:
    return (f"Laser Intensity ($a_0$): {CFG.A0}  |  "
            f"Plasma Density ($n_e$): {CFG.N_PLASMA:.1e} m$^{{-3}}$")


def _plot_3d_surface(z_axis, steps, data, title, cmap, fname,
                     zlabel="Ez Field (V/m)", vmin=None, vmax=None) -> None:
    if len(steps) == 0:
        return
    Z, T = np.meshgrid(z_axis, steps)
    fig = plt.figure(figsize=(12, 8))
    ax  = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(Z, T, data, cmap=cmap, edgecolor="none",
                           vmin=vmin, vmax=vmax)
    ax.set_title(f"{title}\n{_param_text()}", pad=15)
    ax.set_xlabel("Propagation Z (µm)")
    ax.set_ylabel("Simulation Step")
    ax.set_zlabel(zlabel)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label=zlabel)
    _save(fname)


def plot_energy_history() -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(STATE.energy_steps, STATE.energy_E, color="blue", label="Electric Energy ($U_E$)")
    plt.plot(STATE.energy_steps, STATE.energy_B, color="red",  label="Magnetic Energy ($U_B$)")
    plt.axvline(CFG.ML_START_STEP, color="black", linestyle="--", alpha=0.5,
                label=f"FNO handoff (step {CFG.ML_START_STEP})")
    plt.title("Simulation Energy History")
    plt.xlabel("Simulation Step")
    plt.ylabel("Energy Density (J/m³)")
    plt.yscale("log")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    _save("energy_history.png")


def plot_difference_3d_and_2d(z_axis, ai_steps, ai_ez, phys_steps, phys_ez) -> None:
    if len(ai_steps) == 0 or len(phys_steps) == 0:
        return
    common   = np.intersect1d(ai_steps, phys_steps)
    ai_idx   = np.searchsorted(ai_steps,   common)
    phys_idx = np.searchsorted(phys_steps, common)
    diff = ai_ez[ai_idx] - phys_ez[phys_idx]
    vmax = float(np.abs(diff).max()) if diff.size else 1.0

    _plot_3d_surface(z_axis, common, diff,
                     "FNO − Physics Difference (Steps 101-200)",
                     "RdBu_r", "3D_Difference_AI_minus_Physics.png",
                     zlabel="Δ Ez (V/m)", vmin=-vmax, vmax=vmax)

    plt.figure(figsize=(10, 6))
    plt.imshow(np.abs(diff), aspect="auto", cmap="magma",
               extent=[z_axis[0], z_axis[-1], common[-1], common[0]])
    plt.colorbar(label="|Δ Ez| (V/m)")
    plt.title(f"|FNO − Physics| Heatmap on Axis\n{_param_text()}")
    plt.xlabel("Propagation Z (µm)")
    plt.ylabel("Simulation Step")
    _save("2D_Difference_Heatmap.png")


def plot_divergence_curve(ai_steps, diff_err) -> None:
    if len(diff_err) == 0:
        return
    plt.figure(figsize=(10, 5))
    plt.semilogy(ai_steps, diff_err, "o-", color="darkred", markersize=4)
    plt.axhline(1.0, color="black", linestyle=":", alpha=0.5,
                label="100% error reference")
    plt.title(f"FNO Autoregressive Rollout — Relative L2 Error vs Physics Truth\n{_param_text()}")
    plt.xlabel("Simulation Step")
    plt.ylabel(r"$\| \mathrm{FNO} - \mathrm{Physics} \|_2 \;/\; \| \mathrm{Physics} \|_2$")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    _save("AI_Divergence_vs_Step.png")


def plot_snapshot_overlays(z_axis, ai_steps, ai_ez,
                           phys_steps, phys_ez, diff_err) -> None:
    snapshot_steps = [101, 125, 150, 175, 200]
    available = [s for s in snapshot_steps if s in ai_steps and s in phys_steps]
    if not available:
        return
    fig, axes = plt.subplots(len(available), 1,
                             figsize=(11, 2.4 * len(available)), sharex=True)
    if len(available) == 1:
        axes = [axes]
    for ax, snap in zip(axes, available):
        i_ai   = int(np.where(ai_steps   == snap)[0][0])
        i_phys = int(np.where(phys_steps == snap)[0][0])
        ax.plot(z_axis, phys_ez[i_phys], color="black", lw=2,           label="Physics (WarpX)")
        ax.plot(z_axis, ai_ez[i_ai],     color="red",   lw=2, ls="--",  label="FNO")
        ax.set_title(f"Step {snap}  |  relative L2 = {diff_err[i_ai]:.3f}")
        ax.set_ylabel("Ez (V/m)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("Propagation Z (µm)")
    fig.suptitle(f"Ez(z) Snapshot Comparisons — {_param_text()}", y=1.0)
    _save("Snapshot_Comparisons.png")


def plot_fno_training_history() -> None:
    if not STATE.fno_train_iter:
        return
    its = STATE.fno_train_iter
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    axes[0, 0].semilogy(its, STATE.fno_loss_total, label="total")
    axes[0, 0].semilogy(its, STATE.fno_loss_data,  label="data (1-step)")
    axes[0, 0].semilogy(its, STATE.fno_loss_pde,   label="PDE sum")
    axes[0, 0].semilogy(its, STATE.fno_loss_roll,  label=f"rollout (K={CFG.K_ROLLOUT})")
    axes[0, 0].set_title("Loss breakdown")
    axes[0, 0].legend(); axes[0, 0].grid(alpha=0.4)

    axes[0, 1].semilogy(its, STATE.fno_residuals["gauss_E"], label=r"$\nabla \cdot E$")
    axes[0, 1].semilogy(its, STATE.fno_residuals["gauss_B"], label=r"$\nabla \cdot B$")
    axes[0, 1].set_title("Divergence residuals (R1, R2)")
    axes[0, 1].legend(); axes[0, 1].grid(alpha=0.4)

    for k in ("faraday_x", "faraday_y", "faraday_z"):
        axes[1, 0].semilogy(its, STATE.fno_residuals[k], label=k)
    axes[1, 0].set_title("Faraday residuals (R3, R4, R5)")
    axes[1, 0].legend(); axes[1, 0].grid(alpha=0.4)

    for k in ("ampere_x", "ampere_y", "ampere_z"):
        axes[1, 1].semilogy(its, STATE.fno_residuals[k], label=k)
    axes[1, 1].set_title("Ampère residuals (R6, R7, R8)")
    axes[1, 1].legend(); axes[1, 1].grid(alpha=0.4)

    for ax in axes.flat:
        ax.set_xlabel("cumulative training iteration")
        ax.set_ylabel(r"$\langle R^2 \rangle$")
    plt.suptitle("FNO Training — 8 Maxwell residuals + loss breakdown", y=1.02)
    _save("FNO_Training_History.png")


def compile_videos() -> None:
    print("[Post-Processing] Compiling videos...")
    for pattern, out_name in [("plot_Ex_step_*.png", "laser_2D_video.mp4"),
                              ("plot_Ez_step_*.png", "wakefield_Ez_video.mp4")]:
        frames = sorted(glob.glob(os.path.join(CFG.BASE_DIR, pattern)))
        if not frames:
            continue
        try:
            out_path = os.path.join(CFG.BASE_DIR, out_name)
            imageio.mimsave(out_path, [imageio.imread(f) for f in frames],
                            fps=10, macro_block_size=1)
            print(f"SUCCESS: Saved → {out_path}")
        except Exception as e:
            print(f"[Error] Failed to save {out_name}: {e}")


def print_comparison_summary(diff_err) -> None:
    if len(diff_err) == 0:
        return
    print("\n" + "=" * 70)
    print("  FNO AUTOREGRESSIVE-ROLLOUT COMPARISON SUMMARY (Steps 101-200)")
    print("=" * 70)
    print(f"  First-step error (101):   {diff_err[0]:.4f}")
    print(f"  Mid-window error (~150):  {diff_err[len(diff_err) // 2]:.4f}")
    print(f"  Final error (200):        {diff_err[-1]:.4f}")
    print(f"  Mean over window:         {diff_err.mean():.4f}")
    print(f"  Max over window:          {diff_err.max():.4f}")
    print("=" * 70)


def run_post_processing() -> None:
    print("\n[Post-Processing] Building comparison arrays...")

    all_steps_arr = np.array(STATE.physics_steps)
    all_ez_arr    = np.array(STATE.physics_ez_lines)
    ai_steps_arr  = np.array(STATE.ai_steps)
    ai_ez_arr     = (np.array(STATE.ai_ez_lines)
                     if STATE.ai_ez_lines else np.empty((0, CFG.NZ)))
    diff_err_arr  = np.array(STATE.diff_relative_l2)
    z_axis        = np.linspace(0, CFG.LZ * 1e6, CFG.NZ)

    train_mask    = all_steps_arr <= CFG.ML_START_STEP
    compare_mask  = all_steps_arr >  CFG.ML_START_STEP
    phys_compare_steps = all_steps_arr[compare_mask]
    phys_compare_ez    = all_ez_arr[compare_mask]

    plot_energy_history()
    _plot_3d_surface(z_axis, all_steps_arr[train_mask], all_ez_arr[train_mask],
                     "Ground-Truth Physics — Training Regime (Steps 1-100)",
                     "plasma", "3D_Physics_Evolution_1_100.png")
    _plot_3d_surface(z_axis, phys_compare_steps, phys_compare_ez,
                     "Ground-Truth Physics — Comparison Window (Steps 101-200)",
                     "plasma", "3D_Physics_Evolution_101_200.png")
    _plot_3d_surface(z_axis, ai_steps_arr, ai_ez_arr,
                     "FNO Autoregressive Rollout (Steps 101-200)",
                     "viridis", "3D_AI_Rollout_101_200.png")
    plot_difference_3d_and_2d(z_axis,
                              ai_steps_arr, ai_ez_arr,
                              phys_compare_steps, phys_compare_ez)
    plot_divergence_curve(ai_steps_arr, diff_err_arr)
    plot_snapshot_overlays(z_axis,
                           ai_steps_arr, ai_ez_arr,
                           phys_compare_steps, phys_compare_ez,
                           diff_err_arr)
    plot_fno_training_history()
    compile_videos()
    print_comparison_summary(diff_err_arr)


# ════════════════════════════════════════════════════════════════════════════
# 14. MAIN
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    sim = build_simulation()
    callbacks.installafterstep(cb_diagnostics)
    callbacks.installafterstep(cb_ai_rollout)

    for arg in ["warpx.moving_window_dir=z", f"warpx.moving_window_v={CFG.C}"]:
        if arg not in sys.argv:
            sys.argv.append(arg)

    sim.write_input_file(os.path.join(CFG.BASE_DIR, "inputs"))

    print(f"\n--- Starting Simulation ({CFG.MAX_STEPS} steps: "
          f"1-{CFG.ML_START_STEP} physics + FNO training, "
          f"{CFG.ML_START_STEP + 1}-{CFG.MAX_STEPS} FNO autoregressive rollout) ---")
    sim.step(CFG.MAX_STEPS)

    run_post_processing()


if __name__ == "__main__":
    main()