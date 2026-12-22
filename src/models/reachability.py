"""Deterministic post-hoc geodesic reachability masking over burnable fuel.

Computes the exact K-step 3x3 Moore-neighborhood geodesic dilation starting from
active fire cells (f > tau) constrained strictly to burnable cells (u > fuel_eps).
Zeroing predicted fire outside this reachable mask provides the strongest possible
zero-retraining post-hoc baseline that couples fire outputs to fuel connectivity.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def geodesic_reachability_mask(
    fire: torch.Tensor,
    fuel: torch.Tensor,
    steps: int = 1,
    tau: float = 1.0e-2,
    fuel_eps: float = 1.0e-6,
) -> torch.Tensor:
    """Return bool mask of cells reachable from `(fire > tau)` in `steps` 3x3 hops through `(fuel > fuel_eps)`.

    Cells already burning (`fire > tau`) remain in the mask (so existing active fire can decay),
    while any newly reached cell must be 8-connected to the previous active set AND have
    remaining fuel `u > fuel_eps`. Zero-fuel firebreaks (width >= 1) strictly block propagation.
    """
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    reach = fire > float(tau)
    burnable = fuel > float(fuel_eps)
    for _ in range(int(steps)):
        nb = F.max_pool2d(reach.float(), kernel_size=3, stride=1, padding=1) > 0.5
        reach = reach | (nb & burnable)
    return reach


class PostHocReachabilityWrapper(nn.Module):
    """Wrap any trained rollout model with step-wise geodesic reachability masking.

    - For synthetic `(f, u)` models (`rollout`): at every step t, applies monotonic fuel
      clamping `u_{t+1} = clamp(u_{t+1}, 0, u_t)` and masks `f_{t+1}` to the 1-step
      geodesic fuel-connected reachability mask `R_1(f_t, u_t; tau)`.
    - For single-step satellite `forward_probs` / `rollout_fire_probs` (2D U-Net): at each
      day d, masks predicted fire probabilities `f_d` to the `steps_per_day`-step geodesic
      reachability mask `R_K(f_{d-1}, u_0; tau)` before feeding into day d+1.
    """

    def __init__(
        self,
        inner: nn.Module,
        tau: float = 1.0e-2,
        fuel_eps: float = 1.0e-6,
        steps_per_day: int = 6,
        monotonic_fuel: bool = True,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.tau = float(tau)
        self.fuel_eps = float(fuel_eps)
        self.steps_per_day = int(steps_per_day)
        self.monotonic_fuel = bool(monotonic_fuel)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.inner.parameters() if p.requires_grad)

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single synthetic rollout step with detached 1-step geodesic reachability mask."""
        u_prev = fuel.clamp(0.0, 1.0)
        reach = geodesic_reachability_mask(
            fire.detach(),
            u_prev.detach(),
            steps=1,
            tau=self.tau,
            fuel_eps=self.fuel_eps,
        )
        f_next, u_next = self.inner.step(static, fire, u_prev)
        f_out = f_next.clamp(0.0, 1.0) * reach.to(f_next.dtype)
        if self.monotonic_fuel:
            u_out = torch.minimum(u_next, u_prev).clamp_min(0.0)
        else:
            u_out = u_next.clamp(0.0, 1.0)
        return f_out, u_out

    @torch.no_grad()
    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
        steps_per_forcing: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        has_hidden = hasattr(self.inner, "init_hidden")
        f = f0
        u = u0.clamp(0.0, 1.0)
        c = self.inner.init_hidden(f0) if has_hidden else None
        fires, fuels = [], []
        is_time_varying = static.ndim == 5
        spf = max(1, int(steps_per_forcing))
        n_forcing = int(static.shape[1]) if is_time_varying else 1

        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
            st_t = (
                static[:, min(t // spf, n_forcing - 1)] if is_time_varying else static
            )
            u_prev = u
            reach = geodesic_reachability_mask(
                f, u_prev, steps=1, tau=self.tau, fuel_eps=self.fuel_eps
            )
            if has_hidden:
                f_next, u_next, c = self.inner.step(st_t, f, u_prev, c)
            else:
                f_next, u_next = self.inner.step(st_t, f, u_prev)
            f = f_next.clamp(0.0, 1.0) * reach.to(f_next.dtype)
            if self.monotonic_fuel:
                u = torch.minimum(u_next, u_prev).clamp_min(0.0)
            else:
                u = u_next.clamp(0.0, 1.0)
            fires.append(f)
            fuels.append(u)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)

    @torch.no_grad()
    def rollout_fire_probs(
        self,
        forcing: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Daily autoregressive rollout for satellite 2D U-Net with K-step geodesic masking."""
        f = f0
        u = u0.clamp_min(0.0)
        preds = []
        n_forcing = int(forcing.shape[1])
        for d in range(steps):
            if firebreak_at is not None and d == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
            reach = geodesic_reachability_mask(
                f, u, steps=self.steps_per_day, tau=self.tau, fuel_eps=self.fuel_eps
            )
            st_d = forcing[:, min(d, n_forcing - 1)]
            p_raw = torch.sigmoid(self.inner.forward_logits(st_d, f, u))
            f = p_raw * reach.to(p_raw.dtype)
            preds.append(f)
        return torch.stack(preds, dim=1)

    @torch.no_grad()
    def rollout_fire_probs_substep(
        self,
        forcing: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
        deplete_rate: float = 0.25,
    ) -> torch.Tensor:
        """Daily autoregressive rollout using substep-level R_1 reachability + depleting fuel ledger.

        Within each day d, runs `steps_per_day` 1-step geodesic reachability hops over the remaining
        fuel ledger `u`, depleting `u` monotonically (`u = clamp(u - deplete_rate * f, 0, u)`) at
        each substep so a firebreak cannot be bypassed through static-fuel multi-hop shortcuts.
        """
        f = f0
        u = u0.clamp_min(0.0)
        preds = []
        n_forcing = int(forcing.shape[1])
        for d in range(steps):
            if firebreak_at is not None and d == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
            st_d = forcing[:, min(d, n_forcing - 1)]
            p_raw = torch.sigmoid(self.inner.forward_logits(st_d, f, u))
            # Advance reachability substep-by-substep while depleting fuel on active pixels.
            reach = f > self.tau
            u_sub = u
            for _ in range(self.steps_per_day):
                burnable = u_sub > self.fuel_eps
                nb = (
                    F.max_pool2d(reach.float(), kernel_size=3, stride=1, padding=1)
                    > 0.5
                )
                reach = reach | (nb & burnable)
                f_sub = p_raw * reach.to(p_raw.dtype)
                u_sub = (
                    u_sub - float(deplete_rate) * f_sub * burnable.to(u_sub.dtype)
                ).clamp_min(0.0)
            u = torch.minimum(u_sub, u).clamp_min(0.0)
            f = p_raw * reach.to(p_raw.dtype)
            preds.append(f)
        return torch.stack(preds, dim=1)


class TrainTimeReachabilityWrapper(nn.Module):
    """Differentiable train-time geodesic reachability-masked wrapper (2x2 control).

    Applies the detached (stop-gradient) geodesic fuel-reachability mask inside the rollout
    loop at every step/day during both training and evaluation:
      - Synthetic (`rollout`): step-wise detached R_1(f_t, u_t; tau) + coupled monotonic fuel clamp.
      - NDWS (`predict_fire_prob`): single-pass detached R_K(f_0, u_0; tau) on predicted fire probs.
      - WSTS (`rollout_fire_probs`): daily autoregressive detached R_K(f_d, u_0; tau) inside BPTT.
    """

    def __init__(
        self,
        inner: nn.Module,
        tau: float = 1.0e-2,
        fuel_eps: float = 1.0e-6,
        steps_per_day: int = 6,
        ndws_steps: int = 8,
        monotonic_fuel: bool = True,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.tau = float(tau)
        self.fuel_eps = float(fuel_eps)
        self.steps_per_day = int(steps_per_day)
        self.ndws_steps = int(ndws_steps)
        self.monotonic_fuel = bool(monotonic_fuel)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.inner.parameters() if p.requires_grad)

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single synthetic rollout step with detached 1-step geodesic reachability mask."""
        u_prev = fuel.clamp(0.0, 1.0)
        reach = geodesic_reachability_mask(
            fire.detach(),
            u_prev.detach(),
            steps=1,
            tau=self.tau,
            fuel_eps=self.fuel_eps,
        )
        f_next, u_next = self.inner.step(static, fire, u_prev)
        f_out = f_next.clamp(0.0, 1.0) * reach.to(f_next.dtype)
        if self.monotonic_fuel:
            u_out = torch.minimum(u_next, u_prev).clamp_min(0.0)
        else:
            u_out = u_next.clamp(0.0, 1.0)
        return f_out, u_out

    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
        steps_per_forcing: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        has_hidden = hasattr(self.inner, "init_hidden")
        f = f0
        u = u0.clamp(0.0, 1.0)
        c = self.inner.init_hidden(f0) if has_hidden else None
        fires, fuels = [], []
        is_time_varying = static.ndim == 5
        spf = max(1, int(steps_per_forcing))
        n_forcing = int(static.shape[1]) if is_time_varying else 1

        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
            st_t = (
                static[:, min(t // spf, n_forcing - 1)] if is_time_varying else static
            )
            u_prev = u
            reach = geodesic_reachability_mask(
                f.detach(),
                u_prev.detach(),
                steps=1,
                tau=self.tau,
                fuel_eps=self.fuel_eps,
            )
            if has_hidden:
                f_next, u_next, c = self.inner.step(st_t, f, u_prev, c)
            else:
                f_next, u_next = self.inner.step(st_t, f, u_prev)
            f = f_next.clamp(0.0, 1.0) * reach.to(f_next.dtype)
            if self.monotonic_fuel:
                u = torch.minimum(u_next, u_prev).clamp_min(0.0)
            else:
                u = u_next.clamp(0.0, 1.0)
            fires.append(f)
            fuels.append(u)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)

    def predict_fire_prob(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        steps: Optional[int] = None,
    ) -> torch.Tensor:
        k = self.ndws_steps if steps is None else int(steps)
        reach = geodesic_reachability_mask(
            fire.detach(), fuel.detach(), steps=k, tau=self.tau, fuel_eps=self.fuel_eps
        )
        p_raw = torch.sigmoid(self.inner.forward_logits(static, fire, fuel)[:, 0:1])
        return p_raw * reach.to(p_raw.dtype)

    def rollout_fire_probs(
        self,
        forcing: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        f = f0
        u = u0.clamp_min(0.0)
        preds = []
        n_forcing = int(forcing.shape[1])
        for d in range(steps):
            if firebreak_at is not None and d == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
            reach = geodesic_reachability_mask(
                f.detach(),
                u.detach(),
                steps=self.steps_per_day,
                tau=self.tau,
                fuel_eps=self.fuel_eps,
            )
            st_d = forcing[:, min(d, n_forcing - 1)]
            p_raw = torch.sigmoid(self.inner.forward_logits(st_d, f, u)[:, 0:1])
            f = p_raw * reach.to(p_raw.dtype)
            preds.append(f)
        return torch.stack(preds, dim=1)
