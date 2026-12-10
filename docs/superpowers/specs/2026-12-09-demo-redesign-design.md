# Demo workbench redesign

Date: 2026-12-09. Approved direction: the "hybrid" mockup (map from A, fuel ledger from B, all-models grid from C).

## Why

The demo is shown live in the course presentation. Its one claim is that FC-NCA never breaks fuel physics while matching the unconstrained NCA on accuracy. Today that claim lives in a small "Neg" number under four equal panels. The redesign puts it on screen at all times and makes model errors visible on the map, so the presenter can point at them.

## Goals

- One large map of the selected model, drawn in a topographic-map language: elevation contours, fuel-tinted ground, fire perimeters over time, and error colours against the truth (blue: predicted fire with none observed, amber: observed fire the model missed).
- The fuel ledger is the timeline. A line chart of "cells with fuel below zero" per model and step sits under the map; clicking it moves to that step. FC-NCA's line stays flat on zero.
- An "All models" view showing truth and three models side by side at the same step, matching the paper figures.
- Scrubbing back in time works in all three modes, and painting a firebreak at a past step continues the story from there.
- Plain, human copy. One typeface (Overpass), chosen for its Highway Gothic road-sign lineage and verified tabular figures.

## Non-goals

- No rule-based CA in the live session (the server never ran it; adding it is new model work).
- No dark theme, no swipe comparison (dropped in the approved hybrid).
- No new metrics. The ledger plots the existing `neg_fuel_cells` metric (u < -1e-3).

## Anti-goals

- Template look: identical cards, uppercase eyebrows, monospace labels, gradient decoration.
- A chart that implies U-Net has zero violations on real data. On NDWS and WSTS the U-Net does not model fuel; it gets no ledger line and says so.

## Constraints found in the code

- The server paints RGBA images itself (`_encode_panel`, `_encode_ndws_panel`, `_encode_wsts_panel`). The map style, error colours and perimeters need the raw fields, so **the server must change**. (The earlier chat estimate "no server change" was wrong.)
- Elevation is channel 0 in all three inputs (synthetic `static`, NDWS `static`, WSTS `forcing[:, day]`).
- U-Net in NDWS/WSTS has no fuel (`neg_fuel_cells: None`).
- NDWS has 8 sub-steps for one day; WSTS has 5 days; synthetic is open-ended.
- Paint in NDWS/WSTS edits the initial state and re-runs the rollout; in synthetic it edits the live state.

## Approaches considered

1. Keep server RGBA, draw overlays on top client-side. Cannot draw error colours or burned scars without the masks. Rejected.
2. Send both RGBA and raw fields. Doubles payload, keeps three near-duplicate encoders alive. Rejected.
3. **Replace RGBA `panels` with raw `fields`; the client renders everything.** Deletes the three encoders, one small packing helper instead. Chosen.

## Design

### Server (`src/demo/server.py`)

- Every snapshot carries `fields`: base64 `uint8` arrays of `H*W` bytes.
  - Shared: `elev` (channel 0, min-max to 0..255), `valid` (1 = observed; all ones in synthetic), `firebreak`.
  - NDWS only: `prev_fire` (day t input, for a "yesterday" perimeter).
  - Per model key (`gt`, `fc_nca`, `unc_nca`, `unet`): `fire` (clip 0..1 × 255); `neg` (1 where u < -eps) only for models that carry fuel; `fuel` for synthetic GT only (ground tint). Real modes tint ground with `u0`, sent once as `ground`.
  - `metrics[k].threshold` is present in all modes (synthetic uses `evaluation.fire_threshold`).
- New command `rewind {to}` in all three sockets.
  - Synthetic: the session keeps a per-step stack of cloned states (cap 256 steps); rewind restores step `to` and drops later steps.
  - NDWS/WSTS: `_reset_rollouts()` then `step(to)`; paint is kept because it lives in `f0_eff/u0_eff`.
- Removed: the three `_encode_*` functions, `show_neg_fuel`, and the `overlay` command (the client owns layers now).

### Client (`src/demo/static/index.html`, rewritten)

- Layout: top bar (title, mode tabs, Map / All models), body (map 512 px + right rail), timeline (play, step, reset, ledger chart).
- Rail: model list (truth first; each row shows IoU at this step and ledger count), map key, scenario controls for the active mode, brush.
- History: a per-mode array of snapshots indexed by step. Scrubbing to a cached step renders locally. Stepping past the cache asks the server. Painting while viewing a past step sends `rewind` to that step first, truncates the cache, then paints. In NDWS/WSTS, painting invalidates the whole cache and the client rebuilds it with `rewind 0` and single steps (at most 8 round trips).
- Rendering per cell: ground tint, hatched grey for no data, firebreak, burned scar (was on fire at an earlier cached step), current fire coloured by agreement with truth, perimeters every 4 steps (synthetic) or every day (WSTS) or yesterday's fire (NDWS), contour lines from `elev`, teal squares for fuel below zero.
- Keyboard: Space play, ←/→ step back/forward, R reset, F/I brush, G toggles All models.

### Copy and type

- Overpass 400/600/700 from Google Fonts with system fallbacks; tabular numbers everywhere numbers change.
- Sentence case, plain verbs, numbers with units ("Day 3 of 5", "Sub-step 5 of 8"). Loading and empty states say what is happening and how long it takes.

### Tests (`tests/test_demo.py`)

- Update assertions from `panels` to `fields` (sizes, neg mask threshold, cloud pixel in `valid`), index copy strings, and add rewind tests for synthetic and NDWS.

## Left to the builder

- Exact colour values, spacing, contour level count, chart padding.
- How the brush preview looks on hover.
