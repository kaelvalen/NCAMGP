"""Sliding-window tiled inference wrapper for 2D U-Net baselines.

Splits an arbitrary (H, W) grid into overlapping `tile_size x tile_size` tiles
(default 64x64, stride 32) at every autoregressive step, evaluates the wrapped
`WildfireUNet` independently on each tile (matching its training resolution so
spatial GroupNorm statistics stay in-distribution), and blends overlapping tiles
back onto the full grid using either a raised/centered cosine (Hann) window or
uniform overlap averaging.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


def compute_tile_starts(length: int, tile_size: int, stride: int) -> List[int]:
    """Return sorted 1D tile start indices covering `[0, length)` completely."""
    if tile_size <= 0 or stride <= 0:
        raise ValueError(
            f"tile_size ({tile_size}) and stride ({stride}) must be positive."
        )
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def make_blend_window(
    tile_h: int,
    tile_w: int,
    blend: str = "cosine",
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create a strictly positive 2D blending weight map of shape `(1, 1, tile_h, tile_w)`.

    - `"cosine"`: separable cell-centered Hann window `sin^2(pi * (i + 0.5) / L)`.
      Strictly positive everywhere (avoiding 0/0 at outer grid boundaries) and forms
      an exact constant-overlap-add partition of unity for `stride = tile_size // 2`.
    - `"uniform"`: all-ones weighting (simple overlap average).
    """
    if blend == "uniform":
        return torch.ones((1, 1, tile_h, tile_w), dtype=torch.float32, device=device)
    if blend == "cosine":
        iy = (torch.arange(tile_h, dtype=torch.float32, device=device) + 0.5) / float(
            tile_h
        )
        ix = (torch.arange(tile_w, dtype=torch.float32, device=device) + 0.5) / float(
            tile_w
        )
        wy = torch.sin(math.pi * iy).pow(2)
        wx = torch.sin(math.pi * ix).pow(2)
        return (wy[:, None] * wx[None, :]).unsqueeze(0).unsqueeze(0)
    raise ValueError(
        f"Unsupported blend mode: {blend!r}. Expected 'cosine' or 'uniform'."
    )


class TiledUNetWrapper(nn.Module):
    """Wrap a `WildfireUNet` to perform step-wise sliding-window tiled inference.

    Exposes the exact same rollout interfaces as `WildfireUNet`:
    - `step(static, fire, fuel)` and `rollout(static, f0, u0, steps, firebreak_at=...)`
      for 2-channel synthetic wildfire models.
    - `predict_fire_prob(static, fire, fuel)` and `rollout_fire_probs(forcing, f0, u0, steps)`
      for 1-channel satellite models (NDWS / WildfireSpreadTS).

    When `H <= tile_size` and `W <= tile_size`, dispatches directly to the inner model
    with zero overhead and exact numerical identity.
    """

    def __init__(
        self,
        inner: nn.Module,
        tile_size: int = 64,
        stride: int = 32,
        blend: str = "cosine",
        max_tile_batch: int = 128,
    ) -> None:
        super().__init__()
        if tile_size <= 0 or stride <= 0:
            raise ValueError("tile_size and stride must be positive integers.")
        if stride > tile_size:
            raise ValueError(
                f"stride ({stride}) cannot exceed tile_size ({tile_size}) without gaps."
            )
        if blend not in ("cosine", "uniform"):
            raise ValueError(f"Unsupported blend mode: {blend!r}")
        self.inner = inner
        self.tile_size = int(tile_size)
        self.stride = int(stride)
        self.blend = str(blend)
        self.max_tile_batch = max(1, int(max_tile_batch))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.inner.parameters() if p.requires_grad)

    def _tile_grid(
        self, height: int, width: int
    ) -> Tuple[List[Tuple[int, int]], int, int]:
        th = min(self.tile_size, height)
        tw = min(self.tile_size, width)
        ys = compute_tile_starts(height, th, self.stride)
        xs = compute_tile_starts(width, tw, self.stride)
        coords = [(y, x) for y in ys for x in xs]
        return coords, th, tw

    def _run_tiled_step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        prob_only: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, _, H, W = fire.shape
        if H <= self.tile_size and W <= self.tile_size:
            if prob_only:
                return self.inner.predict_fire_prob(static, fire, fuel), None
            return self.inner.step(static, fire, fuel)

        coords, th, tw = self._tile_grid(H, W)
        n_tiles = len(coords)
        win = make_blend_window(
            th, tw, blend=self.blend, device=fire.device
        )  # (1, 1, th, tw) fp32

        f_acc = torch.zeros((B, 1, H, W), dtype=torch.float32, device=fire.device)
        u_acc = (
            None
            if prob_only
            else torch.zeros((B, 1, H, W), dtype=torch.float32, device=fire.device)
        )
        w_acc = torch.zeros((1, 1, H, W), dtype=torch.float32, device=fire.device)

        # Process tiles in chunks of `tiles_per_chunk` so total batch `B * tiles_per_chunk <= max_tile_batch`.
        tiles_per_chunk = max(1, self.max_tile_batch // max(1, B))
        for start_idx in range(0, n_tiles, tiles_per_chunk):
            chunk_coords = coords[start_idx : start_idx + tiles_per_chunk]
            k = len(chunk_coords)

            st_tiles = torch.cat(
                [static[:, :, y : y + th, x : x + tw] for y, x in chunk_coords], dim=0
            )
            f_tiles = torch.cat(
                [fire[:, :, y : y + th, x : x + tw] for y, x in chunk_coords], dim=0
            )
            u_tiles = torch.cat(
                [fuel[:, :, y : y + th, x : x + tw] for y, x in chunk_coords], dim=0
            )

            if prob_only:
                f_out = self.inner.predict_fire_prob(st_tiles, f_tiles, u_tiles).float()
                u_out = None
            else:
                f_out_raw, u_out_raw = self.inner.step(st_tiles, f_tiles, u_tiles)
                f_out = f_out_raw.float()
                u_out = u_out_raw.float()

            f_chunks = f_out.view(k, B, 1, th, tw)
            u_chunks = None if u_out is None else u_out.view(k, B, 1, th, tw)
            for idx, (y, x) in enumerate(chunk_coords):
                f_acc[:, :, y : y + th, x : x + tw] += f_chunks[idx] * win
                if u_acc is not None and u_chunks is not None:
                    u_acc[:, :, y : y + th, x : x + tw] += u_chunks[idx] * win
                w_acc[:, :, y : y + th, x : x + tw] += win

        inv_w = 1.0 / w_acc.clamp_min(1e-12)
        f_stitched = (f_acc * inv_w).to(dtype=fire.dtype)
        u_stitched = None if u_acc is None else (u_acc * inv_w).to(dtype=fuel.dtype)
        return f_stitched, u_stitched

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f_next, u_next = self._run_tiled_step(static, fire, fuel, prob_only=False)
        assert u_next is not None
        return f_next, u_next

    def predict_fire_prob(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
    ) -> torch.Tensor:
        f_prob, _ = self._run_tiled_step(static, fire, fuel, prob_only=True)
        return f_prob

    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f = f0
        u = u0
        fires = []
        fuels = []
        is_time_varying = static.ndim == 5
        n_forcing = int(static.shape[1]) if is_time_varying else 1
        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
            st_t = static[:, min(t, n_forcing - 1)] if is_time_varying else static
            f, u = self.step(st_t, f, u)
            fires.append(f)
            fuels.append(u)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)

    def rollout_fire_probs(
        self,
        forcing: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
    ) -> torch.Tensor:
        f = f0
        preds = []
        is_time_varying = forcing.ndim == 5
        n_forcing = int(forcing.shape[1]) if is_time_varying else 1
        for d in range(steps):
            st_d = forcing[:, min(d, n_forcing - 1)] if is_time_varying else forcing
            f = self.predict_fire_prob(st_d, f, u0)
            preds.append(f)
        return torch.stack(preds, dim=1)
