"""Next Day Wildfire Spread (NDWS) real satellite dataset adapter.

Plugs into the WildfireEpisodeSource abstraction while supporting NDWS-specific
cloud/nodata masks (-1 in PrevFireMask and FireMask) and all 11 standard NDWS
static channels:
    [elevation, wx, wy, sph, erc, pdsi, tmmn, tmmx, pr, population, prev_valid_mask]
plus dynamic channels:
    f_0 = (PrevFireMask == 1)
    u_0 = normalized NDVI in [0, 1]

Wind vector sign convention (verified empirically on the NDWS train split):
gridMET `th` is meteorological direction wind blows FROM (degrees clockwise from North),
so downwind propagation vector in image coordinates (x=East, y=South) is:
    wx = -vs_norm * sin(th),  wy = +vs_norm * cos(th).
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset
from zarr.storage import ZipStore

from src.data.dataset import WildfireEpisode, WildfireEpisodeSource

DEFAULT_CLIP_BOUNDS: Dict[str, Tuple[float, float]] = {
    "elevation": (0.0, 3536.0),
    "vs": (0.0, 10.024),
    "th": (0.0, 360.0),
    "sph": (0.0, 0.02),
    "erc": (0.0, 106.248),
    "pdsi": (-6.129, 7.876),
    "tmmn": (253.15, 298.948),
    "tmmx": (253.15, 315.092),
    "pr": (0.0, 44.53),
    "population": (0.0, 3000.0),
    "NDVI": (0.0, 9000.0),
}

STATIC_CHANNEL_NAMES = (
    "elevation",
    "wx",
    "wy",
    "sph",
    "erc",
    "pdsi",
    "tmmn",
    "tmmx",
    "pr",
    "population",
    "prev_valid_mask",
)


def ensure_ndws_downloaded(
    data_dir: Path | str = "data_cache/ndws",
    repo_id: str = "TheRootOf3/next-day-wildfire-spread",
) -> Path:
    """Download NDWS Zarr zip splits from Hugging Face if not already cached locally."""
    root = Path(data_dir)
    needed = [f"data/{s}.zarr.zip" for s in ("train", "eval", "test")]
    if all((root / rel).exists() for rel in needed):
        return root
    root.mkdir(parents=True, exist_ok=True)
    cmd = [
        "hf",
        "download",
        repo_id,
        *needed,
        "--repo-type",
        "dataset",
        "--local-dir",
        str(root),
    ]
    subprocess.run(cmd, check=True)
    return root


def _minmax_scale(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    arr_c = np.clip(np.nan_to_num(arr, nan=lo), lo, hi)
    return ((arr_c - lo) / max(hi - lo, 1e-8)).astype(np.float32)


def preprocess_ndws_arrays(
    raw: Dict[str, np.ndarray],
    clip_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, np.ndarray]:
    """Convert raw NDWS Zarr arrays into normalized physical tensors.

    Returns dict of float32/bool arrays:
      static       : (N, 11, H, W)
      f0           : (N, 1, H, W)   in {0.0, 1.0}
      u0           : (N, 1, H, W)   in [0.0, 1.0] (NDVI vegetation proxy)
      target_fire  : (N, 1, H, W)   in {0.0, 1.0} (-1 cloud pixels zeroed, tracked by target_valid)
      prev_valid   : (N, 1, H, W)   bool (PrevFireMask >= 0)
      target_valid : (N, 1, H, W)   bool (FireMask >= 0)
    """
    bounds = dict(DEFAULT_CLIP_BOUNDS)
    if clip_bounds:
        for k, v in clip_bounds.items():
            bounds[k] = (float(v[0]), float(v[1]))

    elev = _minmax_scale(raw["elevation"], *bounds["elevation"])
    vs_norm = _minmax_scale(raw["vs"], *bounds["vs"])

    # Clip extreme interpolation outliers in wind angle th before trig projection.
    th_raw = np.nan_to_num(raw["th"], nan=0.0)
    th_deg = np.clip(th_raw, bounds["th"][0], bounds["th"][1])
    th_rad = np.deg2rad(th_deg)
    # Meteorological FROM -> downwind travel vector in (x=East, y=South) coords.
    wx = (-vs_norm * np.sin(th_rad)).astype(np.float32)
    wy = (vs_norm * np.cos(th_rad)).astype(np.float32)

    sph = _minmax_scale(raw["sph"], *bounds["sph"])
    erc = _minmax_scale(raw["erc"], *bounds["erc"])
    pdsi = _minmax_scale(raw["pdsi"], *bounds["pdsi"])
    tmmn = _minmax_scale(raw["tmmn"], *bounds["tmmn"])
    tmmx = _minmax_scale(raw["tmmx"], *bounds["tmmx"])
    pr = _minmax_scale(raw["pr"], *bounds["pr"])

    pop_lo, pop_hi = bounds["population"]
    pop_c = np.clip(np.nan_to_num(raw["population"], nan=0.0), pop_lo, pop_hi)
    population = (np.log1p(pop_c) / math.log1p(pop_hi)).astype(np.float32)

    pfm = raw["PrevFireMask"]
    fm = raw["FireMask"]
    prev_valid = pfm >= 0.0
    target_valid = fm >= 0.0

    f0 = (pfm == 1.0).astype(np.float32)
    target_fire = (fm == 1.0).astype(np.float32)
    u0 = _minmax_scale(raw["NDVI"], *bounds["NDVI"])

    static = np.stack(
        [
            elev,
            wx,
            wy,
            sph,
            erc,
            pdsi,
            tmmn,
            tmmx,
            pr,
            population,
            prev_valid.astype(np.float32),
        ],
        axis=1,
    )  # (N, 11, H, W)

    return {
        "static": static,
        "f0": f0[:, None, :, :],
        "u0": u0[:, None, :, :],
        "target_fire": target_fire[:, None, :, :],
        "prev_valid": prev_valid[:, None, :, :],
        "target_valid": target_valid[:, None, :, :],
    }


def load_ndws_zarr_split(
    zarr_zip_path: Path | str,
    split_name: str,
    max_samples: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Read required NDWS arrays from a Zarr zip store or directory."""
    path = Path(zarr_zip_path)
    required = [
        "elevation",
        "vs",
        "th",
        "sph",
        "erc",
        "pdsi",
        "tmmn",
        "tmmx",
        "pr",
        "population",
        "NDVI",
        "PrevFireMask",
        "FireMask",
    ]
    if path.is_dir():
        root = zarr.open_group(store=str(path), mode="r")
        out = {
            k: np.asarray(
                root[k][:max_samples] if max_samples else root[k], dtype=np.float32
            )
            for k in required
        }
        return out

    store = ZipStore(str(path), mode="r")
    try:
        try:
            root = zarr.open_group(store=store, path=f"{split_name}.zarr", mode="r")
        except Exception:
            root = zarr.open_group(store=store, mode="r")
        out = {
            k: np.asarray(
                root[k][:max_samples] if max_samples else root[k], dtype=np.float32
            )
            for k in required
        }
    finally:
        store.close()
    return out


class NDWSDataset(Dataset, WildfireEpisodeSource):
    """In-memory PyTorch Dataset & WildfireEpisodeSource for Next Day Wildfire Spread."""

    def __init__(
        self,
        split: str = "train",
        data_dir: Path | str = "data_cache/ndws",
        clip_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        max_samples: Optional[int] = None,
        zarr_path: Optional[Path | str] = None,
        store_fp16: bool = True,
    ) -> None:
        self.split = split
        path = (
            Path(zarr_path)
            if zarr_path is not None
            else Path(data_dir) / "data" / f"{split}.zarr.zip"
        )
        if not path.exists():
            raise FileNotFoundError(
                f"NDWS split not found at {path}. Run ensure_ndws_downloaded() first."
            )

        raw = load_ndws_zarr_split(path, split_name=split, max_samples=max_samples)
        proc = preprocess_ndws_arrays(raw, clip_bounds=clip_bounds)

        dtype = torch.float16 if store_fp16 else torch.float32
        self.static = torch.from_numpy(proc["static"]).to(dtype=dtype)
        self.f0 = torch.from_numpy(proc["f0"]).to(dtype=dtype)
        self.u0 = torch.from_numpy(proc["u0"]).to(dtype=dtype)
        self.target_fire = torch.from_numpy(proc["target_fire"]).to(dtype=dtype)
        self.prev_valid = torch.from_numpy(proc["prev_valid"])
        self.target_valid = torch.from_numpy(proc["target_valid"])

    def __len__(self) -> int:
        return int(self.static.shape[0])

    def get_episode(self, idx: int) -> WildfireEpisode:
        """Expose single-day (t=0 -> t=1) chip via the shared WildfireEpisodeSource contract.

        Note: NDWS has no ground-truth next-day fuel map, so fuel[1] repeats u0 as a placeholder.
        """
        st = self.static[idx].float()
        f_seq = torch.stack(
            [self.f0[idx].float(), self.target_fire[idx].float()], dim=0
        )
        u_seq = torch.stack([self.u0[idx].float(), self.u0[idx].float()], dim=0)
        return WildfireEpisode(static=st, fire=f_seq, fuel=u_seq, seed=idx)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "static": self.static[idx].float(),
            "f0": self.f0[idx].float(),
            "u0": self.u0[idx].float(),
            "target_fire": self.target_fire[idx].float(),
            "prev_valid": self.prev_valid[idx],
            "target_valid": self.target_valid[idx],
        }
