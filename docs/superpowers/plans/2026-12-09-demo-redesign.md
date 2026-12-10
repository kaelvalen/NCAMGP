# Demo Workbench Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the four-panel demo with the approved map + fuel-ledger workbench, with the server sending raw fields instead of painted RGBA.

**Architecture:** The server packs fire/neg/elevation/valid/firebreak masks as base64 uint8 per snapshot and gains a `rewind {to}` command. The single static page renders the map, grid and ledger on canvas and keeps a per-mode snapshot history for scrubbing.

**Tech Stack:** FastAPI + WebSocket, PyTorch, vanilla JS/canvas, Overpass (Google Fonts).

**Spec:** `docs/superpowers/specs/2026-12-09-demo-redesign-design.md`

## Global Constraints

- One typeface: Overpass 400/600/700, `font-variant-numeric: tabular-nums` on changing numbers.
- Ledger metric is the existing `neg_fuel_cells` (u < -1e-3); U-Net in NDWS/WSTS gets no line.
- No rule-based CA, no dark theme, no swipe.
- Copy: sentence case, plain verbs, no uppercase eyebrows, no monospace labels, no em dashes in UI copy.

## Review Focus

- Painting while scrubbed back: must rewind the server to the viewed step first, not paint the live step.
- WSTS grid toggle 64↔128 mid-rollout: history must be dropped (field sizes change).
- Synthetic run past 256 steps: history cap must not break rewind to an evicted step (clamp to oldest kept).
- NDWS chip with heavy cloud: `valid` must hatch cells and errors must ignore invalid cells.
- Reconnect after a socket drop: the page must say so and offer reload rather than freeze.

---

### Task 1: Server sends raw fields and supports rewind

**Files:**
- Modify: `src/demo/server.py`
- Test: `tests/test_demo.py`

**Interfaces:**
- Produces: snapshot key `fields: {elev, valid, firebreak, ground?, prev_fire?, <model>: {fire, neg?, fuel?}}` (base64 uint8, H*W bytes); `metrics[k].threshold` in every mode; socket command `{"type": "rewind", "to": int}` on `/ws`, `/ws/ndws`, `/ws/wsts`.
- Removes: `panels`, `show_neg_fuel`, `overlay` command, three `_encode_*` methods.

- [ ] **Step 1: Update tests** — replace `panels` assertions with `fields` (key sets, `len(b64decode(fields[k]["fire"])) == H*W`), neg jitter test asserts `neg[5*64+5]==0` and `neg[6*64+6]==1`, NDWS cloud test asserts `valid[62*64+62]==0`, drop overlay steps, add `test_synthetic_rewind_restores_step` (step 3, rewind to 1 → `step==1`, fields equal to the step-1 frame) and NDWS rewind (paint, rewind 0 → `k_step==0`, `perturbed` stays True). Index copy assertions move to Task 2.
- [ ] **Step 2: Run** `uv run pytest tests/test_demo.py -q` → new assertions FAIL.
- [ ] **Step 3: Implement** helper `_u8_b64(x: np.ndarray) -> str` and `_mask_b64(m) -> str`; per-session `_fields()`; synthetic `_history: list[dict]` of cloned states (cap 256) pushed after reset/step/paint at the current step, `rewind(to)` restores; NDWS/WSTS `rewind(to)` = `_reset_rollouts(); step(to)`.
- [ ] **Step 4: Run** `uv run pytest tests/test_demo.py -q` → PASS.
- [ ] **Step 5: Commit** `feat(demo): send raw fields and support rewind`.

### Task 2: Rewrite the workbench page

**Files:**
- Modify (rewrite): `src/demo/static/index.html`
- Test: `tests/test_demo.py` (index copy assertions), manual browser check against a running server

**Interfaces:**
- Consumes: Task 1 snapshot shape and `rewind`.

- [ ] **Step 1: Update index assertions** to the new copy: title `Fire spread workbench`, `data-chip="915"` etc., `data-window="71"` etc., key text `Fuel below zero`, `No satellite data`.
- [ ] **Step 2: Implement** the page per spec layout; per-mode `history[]`; `render(step)`; ledger chart as scrubber; keyboard map.
- [ ] **Step 3: Run** `uv run pytest -q` → PASS.
- [ ] **Step 4: Browser check** all three modes: play, scrub back, paint at past step, All models, WSTS 64↔128; screenshot and critique.
- [ ] **Step 5: Update README demo paragraph; commit** `feat(demo): map and fuel-ledger workbench`.
