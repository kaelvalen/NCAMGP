"""WildfireSpreadTS (375 m VIIRS multi-day) real satellite dataset adapter.

Downloads only a deterministic, rule-based ~125-fire subset (~1.0 GB raw transfer)
from the lossless Hugging Face TACO mirror (`isp-uv-es/wildfirespreadts-taco`) via
HTTP byte-range requests on `wildfirespreadts.0000.zip`, preprocesses calibrated
terrain, landcover, vegetation, and gridMET daily meteorology (excluding the known
uncalibrated GFS forecast wind direction and inconsistent GFS forecast precipitation),
and packs fire-centered 128x128 multi-day (T=5) windows into a local float16 Zarr
cache under `data_cache/wsts/`.

Plugs into `WildfireEpisodeSource` while supporting:
  - 64x64 training crops (with optional jitter around fire center)
  - 64x64 center eval and 128x128 full-chip zero-shot spatial scaling eval
  - Strict leave-one-year-out splits: train={2018, 2019}, val={2021}, test={2020}
  - Explicit NaN / missing-observation masking across both forcing and targets
"""

from __future__ import annotations

import io
import json
import struct
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
import pandas as pd
import tifffile
import torch
import zarr
from torch.utils.data import Dataset

from src.data.dataset import WildfireEpisode, WildfireEpisodeSource

DEFAULT_HF_REPO = "isp-uv-es/wildfirespreadts-taco"

# Exact physical channel bounds (matching gridMET/SRTM/VIIRS scales).
WSTS_CLIP_BOUNDS: Dict[str, Tuple[float, float]] = {
    "elevation": (0.0, 3600.0),
    "slope": (0.0, 45.0),
    "vs": (0.0, 15.0),
    "th": (0.0, 360.0),
    "tmmn": (250.0, 305.0),
    "tmmx": (260.0, 320.0),
    "sph": (0.0, 0.02),
    "pr": (0.0, 50.0),
    "erc": (0.0, 110.0),
    "pdsi": (-7.0, 7.0),
    "NDVI": (0.0, 9000.0),
}

STATIC_TERRAIN_CHANNELS: Tuple[str, ...] = (
    "elevation",
    "slope",
    "aspect_sin",
    "aspect_cos",
    "lc_forest",
    "lc_shrub_grass",
    "lc_nonburn",
)

DAILY_FORCING_CHANNELS: Tuple[str, ...] = (
    "wx",
    "wy",
    "tmmn",
    "tmmx",
    "sph",
    "pr",
    "erc",
    "pdsi",
    "day_valid",
)

TOTAL_FORCING_CHANNELS: int = len(STATIC_TERRAIN_CHANNELS) + len(
    DAILY_FORCING_CHANNELS
)  # 16

# MODIS IGBP classes grouped into physically meaningful fuel classes:
#   forest: 1..5 (needleleaf/broadleaf/mixed), 8 (woody savanna)
#   shrub_grass: 6..7 (shrublands), 9..10 (savanna/grassland)
#   nonburn: 0 (unclassified), 11 (wetland), 13 (urban), 15 (snow/ice), 16 (barren), 17 (water)
_FOREST_CLASSES = (1, 2, 3, 4, 5, 8)
_SHRUB_GRASS_CLASSES = (6, 7, 9, 10)
_NONBURN_CLASSES = (0, 11, 13, 15, 16, 17)

_REQUIRED_SLOTS: Tuple[str, ...] = (
    "fire.tif",
    "elevation.tif",
    "slope.tif",
    "aspect.tif",
    "landcover.tif",
    "vegetation.tif",
    "wind_speed.tif",
    "wind_direction.tif",
    "temperature.tif",
    "humidity.tif",
    "precipitation.tif",
    "energy_release.tif",
    "drought.tif",
)


class _HTTPRangeFile(io.RawIOBase):
    """Minimal seekable HTTP byte-range reader for remote ZIP central-directory & member access."""

    def __init__(self, client: httpx.Client, url: str) -> None:
        self.client = client
        self.url = url
        head = client.head(url)
        head.raise_for_status()
        self.size = int(head.headers["content-length"])
        self.pos = 0
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = self.client.get(
                    self.url, headers={"Range": f"bytes={self.pos}-{end}"}
                )
                resp.raise_for_status()
                data = resp.content
                self.pos += len(data)
                self.bytes_fetched += len(data)
                return data
            except Exception as exc:  # pragma: no cover - network retry path
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"HTTP range read failed at {self.pos}-{end}: {last_err}")


def _max_consecutive_positive(detections: Sequence[int]) -> int:
    best = cur = 0
    for d in detections:
        if int(d) > 0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def build_wsts_manifest(
    manifest_path: Path | str = "configs/wsts_manifest.json",
    repo_id: str = DEFAULT_HF_REPO,
    min_consec_days: int = 6,
    min_spatial_size: int = 128,
    year_quotas: Optional[Dict[str, int]] = None,
    selection_seed: int = 2024,
) -> dict:
    """Create a deterministic, rule-based, non-cherry-picked WildfireSpreadTS fire manifest.

    Leave-one-year-out splits:
      train: 2018 + 2019
      val  : 2021
      test : 2020
    """
    mpath = Path(manifest_path)
    if year_quotas is None:
        year_quotas = {"2018": 45, "2019": 35, "2021": 20, "2020": 25}

    base_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main"
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        resp = client.get(f"{base_url}/.tacocat/sample.parquet")
        resp.raise_for_status()
        df = pd.read_parquet(io.BytesIO(resp.content))

    df["year_str"] = df["ml:year"].astype(str)
    df["max_consec"] = df["ml:fire_detections"].apply(_max_consecutive_positive)

    elig = df[
        (df["max_consec"] >= int(min_consec_days))
        & (df["ml:height"] >= int(min_spatial_size))
        & (df["ml:width"] >= int(min_spatial_size))
    ].copy()

    year_to_split = {"2018": "train", "2019": "train", "2021": "val", "2020": "test"}
    rng = np.random.default_rng(int(selection_seed))

    selected_records: List[dict] = []
    counts_by_year: Dict[str, int] = {}
    eligible_by_year: Dict[str, int] = {}

    for year in ("2018", "2019", "2021", "2020"):
        sub = (
            elig[elig["year_str"] == year]
            .sort_values("ml:fire_id")
            .reset_index(drop=True)
        )
        eligible_by_year[year] = int(len(sub))
        quota = min(int(year_quotas.get(year, len(sub))), len(sub))
        if quota < len(sub):
            chosen_idx = np.sort(rng.choice(len(sub), size=quota, replace=False))
            chosen = sub.iloc[chosen_idx]
        else:
            chosen = sub
        counts_by_year[year] = int(len(chosen))

        for _, row in chosen.iterrows():
            selected_records.append(
                {
                    "split": year_to_split[year],
                    "year": year,
                    "fire_id": str(row["ml:fire_id"]),
                    "taco_idx": str(row["internal:relative_path"]),
                    "frames": int(row["ml:frames"]),
                    "fire_days": int(row["ml:fire_days"]),
                    "max_consec_days": int(row["max_consec"]),
                    "fire_pixels": int(row["ml:fire_pixels"]),
                    "height": int(row["ml:height"]),
                    "width": int(row["ml:width"]),
                }
            )

    manifest = {
        "repo_id": repo_id,
        "selection_rule": {
            "min_consec_days": int(min_consec_days),
            "min_spatial_size": int(min_spatial_size),
            "selection_seed": int(selection_seed),
            "split_by_year": year_to_split,
            "year_quotas": year_quotas,
            "note": "Deterministic uniform random sampling without replacement from sorted eligible fire_ids per year.",
        },
        "eligible_by_year": eligible_by_year,
        "selected_by_year": counts_by_year,
        "total_fires": len(selected_records),
        "fires": selected_records,
    }
    mpath.parent.mkdir(parents=True, exist_ok=True)
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _minmax_scale_nan(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    arr_f = arr.astype(np.float32, copy=False)
    arr_c = np.clip(np.nan_to_num(arr_f, nan=lo), lo, hi)
    return ((arr_c - lo) / max(hi - lo, 1e-8)).astype(np.float32)


def preprocess_wsts_event(
    raw: Dict[str, np.ndarray],
    clip_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, np.ndarray]:
    """Convert one WildfireSpreadTS event's raw rasters into normalized physical arrays.

    Expected shapes in `raw` (for an event with L days and grid H x W):
      fire           : (L, H, W)        uint16 or float32 (HHMM > 0 = active fire; NaN = invalid)
      elevation      : (H, W)           float32 (meters)
      slope          : (H, W)           float32 (degrees)
      aspect         : (H, W)           float32 (degrees)
      landcover      : (L, H, W) or (H, W) uint8 (MODIS IGBP 0..17)
      ndvi           : (L, H, W)        float32 (VIIRS VNP13A1 scaled x10000)
      wind_speed     : (L, H, W)        float32 (gridMET m/s)
      wind_direction : (L, H, W)        float32 (gridMET degrees FROM North)
      tmmn           : (L, H, W)        float32 (gridMET K)
      tmmx           : (L, H, W)        float32 (gridMET K)
      sph            : (L, H, W)        float32 (gridMET kg/kg)
      pr             : (L, H, W)        float32 (gridMET mm/day, observed band 0 only)
      erc            : (L, H, W)        float32 (gridMET ERC)
      pdsi           : (L, H, W)        float32 (gridMET PDSI)

    Returns dict:
      static_topo   : (7, H, W)         float32
      daily_forcing : (L, 9, H, W)      float32
      fire          : (L, 1, H, W)      float32 in {0.0, 1.0}
      ndvi_fuel     : (L, 1, H, W)      float32 in [0.0, 1.0]
      valid_mask    : (L, 1, H, W)      bool (True where fire + core env are finite)
    """
    bounds = dict(WSTS_CLIP_BOUNDS)
    if clip_bounds:
        for k, v in clip_bounds.items():
            bounds[k] = (float(v[0]), float(v[1]))

    fire_raw = raw["fire"]
    L, H, W = fire_raw.shape

    elev_raw = raw["elevation"].astype(np.float32, copy=False)
    slope_raw = raw["slope"].astype(np.float32, copy=False)
    aspect_raw = raw["aspect"].astype(np.float32, copy=False)

    topo_valid = (
        np.isfinite(elev_raw) & np.isfinite(slope_raw) & np.isfinite(aspect_raw)
    )

    elev = _minmax_scale_nan(elev_raw, *bounds["elevation"])
    slope = _minmax_scale_nan(slope_raw, *bounds["slope"])
    aspect_rad = np.deg2rad(np.clip(np.nan_to_num(aspect_raw, nan=0.0), 0.0, 360.0))
    aspect_sin = np.sin(aspect_rad).astype(np.float32)
    aspect_cos = np.cos(aspect_rad).astype(np.float32)

    lc_raw = raw["landcover"]
    lc0 = lc_raw[0] if lc_raw.ndim == 3 else lc_raw
    lc_forest = np.isin(lc0, _FOREST_CLASSES).astype(np.float32)
    lc_shrub_grass = np.isin(lc0, _SHRUB_GRASS_CLASSES).astype(np.float32)
    lc_nonburn = np.isin(lc0, _NONBURN_CLASSES).astype(np.float32)

    static_topo = np.stack(
        [elev, slope, aspect_sin, aspect_cos, lc_forest, lc_shrub_grass, lc_nonburn],
        axis=0,
    )  # (7, H, W)

    # Dynamic meteorology (gridMET observed daily fields)
    vs_raw = raw["wind_speed"].astype(np.float32, copy=False)
    th_raw = raw["wind_direction"].astype(np.float32, copy=False)
    tmmn_raw = raw["tmmn"].astype(np.float32, copy=False)
    tmmx_raw = raw["tmmx"].astype(np.float32, copy=False)
    sph_raw = raw["sph"].astype(np.float32, copy=False)
    pr_raw = raw["pr"].astype(np.float32, copy=False)
    erc_raw = raw["erc"].astype(np.float32, copy=False)
    pdsi_raw = raw["pdsi"].astype(np.float32, copy=False)

    met_valid = (
        np.isfinite(vs_raw)
        & np.isfinite(th_raw)
        & np.isfinite(tmmn_raw)
        & np.isfinite(tmmx_raw)
        & np.isfinite(sph_raw)
        & np.isfinite(erc_raw)
    )

    if np.issubdtype(fire_raw.dtype, np.floating):
        fire_finite = np.isfinite(fire_raw)
        fire_bin = (np.nan_to_num(fire_raw, nan=0.0) > 0.0).astype(np.float32)
    else:
        fire_finite = np.ones((L, H, W), dtype=bool)
        fire_bin = (fire_raw > 0).astype(np.float32)

    valid_mask = fire_finite & met_valid & topo_valid[None, :, :]  # (L, H, W)

    vs_norm = _minmax_scale_nan(vs_raw, *bounds["vs"])
    th_deg = np.clip(np.nan_to_num(th_raw, nan=0.0), bounds["th"][0], bounds["th"][1])
    th_rad = np.deg2rad(th_deg)
    # Meteorological FROM -> downwind travel vector in image coordinates (x=East, y=South).
    wx = (-vs_norm * np.sin(th_rad)).astype(np.float32)
    wy = (vs_norm * np.cos(th_rad)).astype(np.float32)

    tmmn = _minmax_scale_nan(tmmn_raw, *bounds["tmmn"])
    tmmx = _minmax_scale_nan(tmmx_raw, *bounds["tmmx"])
    sph = _minmax_scale_nan(sph_raw, *bounds["sph"])
    pr = _minmax_scale_nan(pr_raw, *bounds["pr"])
    erc = _minmax_scale_nan(erc_raw, *bounds["erc"])
    pdsi = _minmax_scale_nan(pdsi_raw, *bounds["pdsi"])

    daily_forcing = np.stack(
        [wx, wy, tmmn, tmmx, sph, pr, erc, pdsi, valid_mask.astype(np.float32)],
        axis=1,
    )  # (L, 9, H, W)

    ndvi_fuel = _minmax_scale_nan(raw["ndvi"], *bounds["NDVI"])
    # Enforce zero initial fuel on non-burnable cover (water, urban, snow/ice, barren).
    ndvi_fuel = np.where(lc_nonburn[None, :, :] > 0.5, 0.0, ndvi_fuel).astype(
        np.float32
    )

    # Zero out fire on invalid pixels (tracked explicitly by valid_mask).
    fire_bin = np.where(valid_mask, fire_bin, 0.0).astype(np.float32)

    return {
        "static_topo": static_topo,
        "daily_forcing": daily_forcing,
        "fire": fire_bin[:, None, :, :],
        "ndvi_fuel": ndvi_fuel[:, None, :, :],
        "valid_mask": valid_mask[:, None, :, :],
    }


def extract_windows_from_event(
    proc: Dict[str, np.ndarray],
    horizon: int = 5,
    chip_size: int = 128,
    stride: int = 1,
    max_windows_per_fire: int = 12,
    min_init_fire_px: int = 5,
    min_valid_frac: float = 0.85,
) -> Dict[str, np.ndarray]:
    """Extract fire-centered (chip_size x chip_size) multi-day windows from one event.

    Centering is strictly causal: computed ONLY from day t0 active fire centroid
    (zero lookahead into target days t0+1 .. t0+horizon).
    """
    fire = proc["fire"]  # (L, 1, H, W)
    ndvi_fuel = proc["ndvi_fuel"]  # (L, 1, H, W)
    static_topo = proc["static_topo"]  # (7, H, W)
    daily_forcing = proc["daily_forcing"]  # (L, 9, H, W)
    valid_mask = proc["valid_mask"]  # (L, 1, H, W)

    L, _, H, W = fire.shape
    half = chip_size // 2
    if L < horizon + 1 or H < chip_size or W < chip_size:
        return {}

    candidate_starts: List[int] = []
    for t0 in range(0, L - horizon, max(1, int(stride))):
        f0_full = fire[t0, 0]
        if int((f0_full >= 0.5).sum()) < min_init_fire_px:
            continue
        candidate_starts.append(t0)

    if not candidate_starts:
        return {}

    # Uniformly subsample starts if an event has more windows than max_windows_per_fire.
    if len(candidate_starts) > max_windows_per_fire:
        idxs = np.linspace(0, len(candidate_starts) - 1, max_windows_per_fire)
        candidate_starts = [candidate_starts[int(round(i))] for i in idxs]
        # Preserve uniqueness while keeping sorted order.
        candidate_starts = sorted(set(candidate_starts))

    topos, forcings, fires, u0s, valids, t0_list = [], [], [], [], [], []
    for t0 in candidate_starts:
        ys, xs = np.nonzero(fire[t0, 0] >= 0.5)
        cy = int(round(float(ys.mean())))
        cx = int(round(float(xs.mean())))
        y0 = max(0, min(H - chip_size, cy - half))
        x0 = max(0, min(W - chip_size, cx - half))
        y1, x1 = y0 + chip_size, x0 + chip_size

        v_win = valid_mask[t0 : t0 + horizon + 1, :, y0:y1, x0:x1]
        if float(v_win.mean()) < min_valid_frac:
            continue
        f_win = fire[t0 : t0 + horizon + 1, :, y0:y1, x0:x1]
        # Ensure active fire exists inside the central 64x64 region too so 64x64 train/eval is non-degenerate.
        c_off = (chip_size - 64) // 2
        if int((f_win[0, 0, c_off : c_off + 64, c_off : c_off + 64] >= 0.5).sum()) < 3:
            continue

        topos.append(static_topo[:, y0:y1, x0:x1])
        forcings.append(daily_forcing[t0 : t0 + horizon, :, y0:y1, x0:x1])
        fires.append(f_win)
        u0s.append(ndvi_fuel[t0, :, y0:y1, x0:x1])
        valids.append(v_win)
        t0_list.append(t0)

    if not topos:
        return {}

    return {
        "static_topo": np.stack(topos, axis=0).astype(np.float16),
        "daily_forcing": np.stack(forcings, axis=0).astype(np.float16),
        "fire": np.stack(fires, axis=0).astype(np.uint8),
        "u0": np.stack(u0s, axis=0).astype(np.float16),
        "valid_mask": np.stack(valids, axis=0).astype(bool),
        "start_day": np.asarray(t0_list, dtype=np.int32),
    }


def _parse_local_zip_member(
    buf: bytes, rel_offset: int, zinfo: zipfile.ZipInfo
) -> bytes:
    """Extract raw member bytes from a pre-fetched contiguous slice of a ZIP archive."""
    sig, _, _, comp_type, _, _, _, _, _, fname_len, extra_len = struct.unpack_from(
        "<IHHHHHIIIHH", buf, rel_offset
    )
    if sig != 0x04034B50:
        raise ValueError(
            f"Bad ZIP local header signature {sig:#x} for {zinfo.filename}"
        )
    data_start = rel_offset + 30 + fname_len + extra_len
    data_end = data_start + zinfo.compress_size
    payload = buf[data_start:data_end]
    if comp_type == zipfile.ZIP_STORED:
        return payload
    if comp_type == zipfile.ZIP_DEFLATED:
        import zlib

        return zlib.decompress(payload, -zlib.MAX_WBITS)
    raise ValueError(
        f"Unsupported ZIP compression type {comp_type} for {zinfo.filename}"
    )


def _fetch_event_from_remote_zip(
    client: httpx.Client,
    zip_url: str,
    info_map: Dict[str, zipfile.ZipInfo],
    taco_idx: str,
    n_frames: int,
) -> Tuple[Dict[str, np.ndarray], int]:
    """Fetch all 13 physical TIFFs of one fire in a SINGLE contiguous HTTP Range GET."""
    prefix = f"DATA/{taco_idx}"
    infos = {slot: info_map[f"{prefix}/{slot}"] for slot in _REQUIRED_SLOTS}
    min_off = min(zi.header_offset for zi in infos.values())
    # Add generous 256-byte local header allowance past the last entry's header_offset + compress_size.
    max_end = max(zi.header_offset + 256 + zi.compress_size for zi in infos.values())

    last_err: Optional[Exception] = None
    buf = b""
    for attempt in range(4):
        try:
            resp = client.get(
                zip_url, headers={"Range": f"bytes={min_off}-{max_end - 1}"}
            )
            resp.raise_for_status()
            buf = resp.content
            break
        except Exception as exc:  # pragma: no cover - network retry path
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    else:
        raise RuntimeError(f"Failed fetching fire {taco_idx}: {last_err}")

    def _read(slot: str) -> np.ndarray:
        zi = infos[slot]
        raw_bytes = _parse_local_zip_member(buf, zi.header_offset - min_off, zi)
        return tifffile.imread(io.BytesIO(raw_bytes))

    fire = _read("fire.tif")
    elev = _read("elevation.tif")
    slope = _read("slope.tif")
    aspect = _read("aspect.tif")
    landcover = _read("landcover.tif")

    H, W = elev.shape
    veg = _read("vegetation.tif").reshape(n_frames, 2, H, W)
    ws = _read("wind_speed.tif").reshape(n_frames, 2, H, W)
    wd = _read("wind_direction.tif")
    temp = _read("temperature.tif").reshape(n_frames, 2, H, W)
    hum = _read("humidity.tif").reshape(n_frames, 2, H, W)
    precip = _read("precipitation.tif").reshape(n_frames, 2, H, W)
    erc = _read("energy_release.tif")
    pdsi = _read("drought.tif")

    raw = {
        "fire": fire,
        "elevation": elev,
        "slope": slope,
        "aspect": aspect,
        "landcover": landcover,
        "ndvi": veg[:, 0],  # band 0 = NDVI
        "wind_speed": ws[:, 0],  # band 0 = gridMET observed wind speed
        "wind_direction": wd,  # gridMET observed wind direction (FROM North)
        "tmmn": temp[:, 0],  # band 0 = gridMET daily min temp (K)
        "tmmx": temp[:, 1],  # band 1 = gridMET daily max temp (K)
        "sph": hum[:, 0],  # band 0 = gridMET observed specific humidity
        "pr": precip[
            :, 0
        ],  # band 0 = gridMET observed precip (excludes inconsistent GFS band 1)
        "erc": erc,
        "pdsi": pdsi,
    }
    return raw, len(buf)


def ensure_wsts_prepared(
    data_dir: Path | str = "data_cache/wsts",
    manifest_path: Path | str = "configs/wsts_manifest.json",
    repo_id: str = DEFAULT_HF_REPO,
    horizon: int = 5,
    chip_size: int = 128,
    train_stride: int = 1,
    eval_stride: int = 2,
    max_windows_train: int = 12,
    max_windows_eval: int = 8,
    clip_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    max_workers: int = 6,
) -> Path:
    """Ensure manifest and local float16 Zarr splits (train/val/test) exist under `data_dir`."""
    root = Path(data_dir)
    needed = [root / f"{s}.zarr" for s in ("train", "val", "test")]
    if all((p / "zarr.json").exists() or (p / ".zgroup").exists() for p in needed):
        return root

    mpath = Path(manifest_path)
    if mpath.exists():
        with open(mpath, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = build_wsts_manifest(manifest_path=mpath, repo_id=repo_id)

    root.mkdir(parents=True, exist_ok=True)
    zip_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/wildfirespreadts.0000.zip"

    t_start = time.perf_counter()
    fires = manifest["fires"]
    print(
        f"[WSTS] Preparing {len(fires)} fires via parallel HTTP range fetch from {repo_id}...",
        flush=True,
    )

    # Read ZIP central directory once (~2 MB) to map member byte offsets.
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        rf = _HTTPRangeFile(client, zip_url)
        with zipfile.ZipFile(rf, "r") as zf:
            info_map = {zi.filename: zi for zi in zf.infolist()}
        cd_bytes = rf.bytes_fetched

    # Resolve final redirect URL once so worker threads hit the CDN directly.
    with httpx.Client(follow_redirects=True, timeout=60.0) as c:
        head = c.head(zip_url)
        head.raise_for_status()
        resolved_url = str(head.url)

    def _worker(
        idx_rec: Tuple[int, dict],
    ) -> Tuple[int, dict, Dict[str, np.ndarray], int]:
        idx, rec = idx_rec
        with httpx.Client(follow_redirects=True, timeout=120.0) as worker_client:
            raw, nbytes = _fetch_event_from_remote_zip(
                worker_client,
                resolved_url,
                info_map,
                rec["taco_idx"],
                int(rec["frames"]),
            )
        proc = preprocess_wsts_event(raw, clip_bounds=clip_bounds)
        stride = train_stride if rec["split"] == "train" else eval_stride
        max_w = max_windows_train if rec["split"] == "train" else max_windows_eval
        win = extract_windows_from_event(
            proc,
            horizon=horizon,
            chip_size=chip_size,
            stride=stride,
            max_windows_per_fire=max_w,
        )
        return idx, rec, win, nbytes

    results_by_idx: Dict[int, Tuple[dict, Dict[str, np.ndarray]]] = {}
    total_bytes = cd_bytes
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_worker, (i, rec)) for i, rec in enumerate(fires)]
        for fut in as_completed(futs):
            idx, rec, win, nbytes = fut.result()
            results_by_idx[idx] = (rec, win)
            total_bytes += nbytes
            done += 1
            if done % 15 == 0 or done == len(fires):
                mb = total_bytes / (1024**2)
                print(
                    f"  [{done:3d}/{len(fires)}] fetched={mb:6.1f} MiB ({time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

    # Assemble splits in exact manifest order for 100% determinism.
    split_buckets: Dict[str, Dict[str, List[np.ndarray]]] = {
        s: {
            "static_topo": [],
            "daily_forcing": [],
            "fire": [],
            "u0": [],
            "valid_mask": [],
            "start_day": [],
            "fire_idx": [],
        }
        for s in ("train", "val", "test")
    }
    split_fire_ids: Dict[str, List[str]] = {s: [] for s in ("train", "val", "test")}

    for i in range(len(fires)):
        rec, win = results_by_idx[i]
        if not win:
            continue
        split = rec["split"]
        n_w = int(win["fire"].shape[0])
        local_fid = len(split_fire_ids[split])
        split_fire_ids[split].append(rec["fire_id"])
        for k in (
            "static_topo",
            "daily_forcing",
            "fire",
            "u0",
            "valid_mask",
            "start_day",
        ):
            split_buckets[split][k].append(win[k])
        split_buckets[split]["fire_idx"].append(
            np.full((n_w,), local_fid, dtype=np.int32)
        )

    total_mb = total_bytes / (1024**2)

    meta_summary: Dict[str, object] = {
        "repo_id": repo_id,
        "horizon": int(horizon),
        "chip_size": int(chip_size),
        "raw_transfer_mib": round(total_mb, 2),
        "splits": {},
    }

    for split in ("train", "val", "test"):
        b = split_buckets[split]
        if not b["fire"]:
            raise RuntimeError(f"No valid windows extracted for split={split}")
        zpath = root / f"{split}.zarr"
        grp = zarr.open_group(store=str(zpath), mode="w")
        n_win = 0
        for k in (
            "static_topo",
            "daily_forcing",
            "fire",
            "u0",
            "valid_mask",
            "start_day",
            "fire_idx",
        ):
            arr = np.concatenate(b[k], axis=0)
            if k == "fire":
                n_win = int(arr.shape[0])
            grp.create_array(k, data=arr)
        grp.attrs["split"] = split
        grp.attrs["horizon"] = int(horizon)
        grp.attrs["chip_size"] = int(chip_size)
        grp.attrs["fire_ids"] = split_fire_ids[split]
        meta_summary["splits"][split] = {
            "n_fires_used": len(split_fire_ids[split]),
            "n_windows": n_win,
        }

    with open(root / "cache_summary.json", "w", encoding="utf-8") as f:
        json.dump(meta_summary, f, indent=2)

    print(
        f"[WSTS] Packed Zarr cache under {root} (raw transfer={total_mb:.1f} MiB, "
        f"{time.perf_counter() - t_start:.1f}s): {meta_summary['splits']}",
        flush=True,
    )
    return root


class WildfireSpreadTSDataset(Dataset, WildfireEpisodeSource):
    """In-memory PyTorch Dataset & WildfireEpisodeSource for multi-day WildfireSpreadTS."""

    def __init__(
        self,
        split: str = "train",
        data_dir: Path | str = "data_cache/wsts",
        zarr_path: Optional[Path | str] = None,
        crop_size: int = 64,
        random_crop: bool = False,
        jitter_radius: int = 8,
        max_samples: Optional[int] = None,
    ) -> None:
        self.split = split
        self.crop_size = int(crop_size)
        self.random_crop = bool(random_crop)
        self.jitter_radius = int(jitter_radius)

        path = (
            Path(zarr_path)
            if zarr_path is not None
            else Path(data_dir) / f"{split}.zarr"
        )
        if not path.exists():
            raise FileNotFoundError(
                f"WSTS split Zarr not found at {path}. Run ensure_wsts_prepared() first."
            )

        grp = zarr.open_group(store=str(path), mode="r")
        sl = slice(0, max_samples) if max_samples is not None else slice(None)

        self.static_topo = torch.from_numpy(
            np.asarray(grp["static_topo"][sl], dtype=np.float16)
        )  # (N, 7, H, W)
        self.daily_forcing = torch.from_numpy(
            np.asarray(grp["daily_forcing"][sl], dtype=np.float16)
        )  # (N, T, 9, H, W)
        self.fire = torch.from_numpy(
            np.asarray(grp["fire"][sl], dtype=np.uint8)
        )  # (N, T+1, 1, H, W)
        self.u0 = torch.from_numpy(
            np.asarray(grp["u0"][sl], dtype=np.float16)
        )  # (N, 1, H, W)
        self.valid_mask = torch.from_numpy(
            np.asarray(grp["valid_mask"][sl], dtype=bool)
        )  # (N, T+1, 1, H, W)
        self.fire_idx = np.asarray(grp["fire_idx"][sl], dtype=np.int32)
        self.start_day = np.asarray(grp["start_day"][sl], dtype=np.int32)

        self.full_size = int(self.static_topo.shape[-1])
        self.horizon = int(self.daily_forcing.shape[1])
        if self.crop_size > self.full_size:
            raise ValueError(
                f"crop_size={self.crop_size} exceeds stored chip size={self.full_size}"
            )

    def __len__(self) -> int:
        return int(self.static_topo.shape[0])

    def _crop_bounds(self, deterministic: bool) -> Tuple[int, int]:
        if self.crop_size == self.full_size:
            return 0, 0
        c0 = (self.full_size - self.crop_size) // 2
        if deterministic or not self.random_crop or self.jitter_radius <= 0:
            return c0, c0
        lo = max(0, c0 - self.jitter_radius)
        hi = min(self.full_size - self.crop_size, c0 + self.jitter_radius)
        y0 = int(torch.randint(lo, hi + 1, (1,)).item())
        x0 = int(torch.randint(lo, hi + 1, (1,)).item())
        return y0, x0

    def _slice_item(
        self, idx: int, deterministic: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y0, x0 = self._crop_bounds(deterministic=deterministic)
        y1, x1 = y0 + self.crop_size, x0 + self.crop_size

        topo = self.static_topo[idx, :, y0:y1, x0:x1].float()  # (7, C, C)
        dyn = self.daily_forcing[idx, :, :, y0:y1, x0:x1].float()  # (T, 9, C, C)
        fire = self.fire[idx, :, :, y0:y1, x0:x1].float()  # (T+1, 1, C, C)
        u0 = self.u0[idx, :, y0:y1, x0:x1].float()  # (1, C, C)
        valid = self.valid_mask[idx, :, :, y0:y1, x0:x1]  # (T+1, 1, C, C) bool
        return topo, dyn, fire, u0, valid

    def get_episode(self, idx: int) -> WildfireEpisode:
        """Expose multi-day fire trajectory via the shared WildfireEpisodeSource contract."""
        topo, dyn, fire, u0, valid = self._slice_item(idx, deterministic=True)
        # No ground-truth daily fuel consumption in WSTS; repeat u0 as placeholder matching NDWSDataset.
        u_seq = u0.unsqueeze(0).expand(self.horizon + 1, -1, -1, -1).clone()
        return WildfireEpisode(
            static=topo,
            fire=fire,
            fuel=u_seq,
            seed=idx,
            dynamic_forcing=dyn,
            valid_mask=valid,
        )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        topo, dyn, fire, u0, valid = self._slice_item(idx, deterministic=False)
        # Concatenate static terrain (7) + daily weather forcing (9) -> (T, 16, H, W).
        topo_rep = topo.unsqueeze(0).expand(self.horizon, -1, -1, -1)
        forcing = torch.cat([topo_rep, dyn], dim=1)  # (T, 16, H, W)
        return {
            "forcing": forcing,
            "f0": fire[0],
            "u0": u0,
            "target_fire": fire[1:],  # (T, 1, H, W)
            "prev_valid": valid[0],  # (1, H, W)
            "target_valid": valid[1:],  # (T, 1, H, W)
        }
