/* Plan rasterizer, the second simulator and the monotone FC-NCA, ported from
   src/experiments/exploitation.py, src/sim/heat.py and src/models/fc_nca_mono.py.
   Runs in the page and in node (tests). */
(function (root) {
  const N = 64, NN = N * N;

  /* ---------- plans ---------- */
  function eligibleFromFire(fire) {
    const out = new Uint8Array(NN);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      let near = 0;
      for (let dy = -3; dy <= 3 && !near; dy++) for (let dx = -3; dx <= 3; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy >= 0 && yy < N && xx >= 0 && xx < N && fire[yy * N + xx] >= 0.05) { near = 1; break; }
      }
      out[y * N + x] = near ? 0 : 1;
    }
    return out;
  }

  function rasterize(p, eligible, budget = 120) {
    const order = new Float64Array(NN).fill(Infinity);
    const strips = p.length / 4;
    for (let s = 0; s < strips; s++) {
      const cy = 4 + 56 * p[4 * s], cx = 4 + 56 * p[4 * s + 1];
      const c = Math.cos(Math.PI * p[4 * s + 2]), si = Math.sin(Math.PI * p[4 * s + 2]);
      const half = (4 + 12 * p[4 * s + 3]) / 2, wid = 1.5 * (Math.abs(c) + Math.abs(si));
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const dy = y - cy, dx = x - cx, along = dx * c + dy * si, across = dy * c - dx * si, k = y * N + x;
        if (Math.abs(along) <= half && Math.abs(across) <= wid && eligible[k]) {
          const v = 1000 * s + along + 1e-3 * across;
          if (v < order[k]) order[k] = v;
        }
      }
    }
    const fin = [];
    for (let k = 0; k < NN; k++) if (Number.isFinite(order[k])) fin.push(order[k]);
    fin.sort((a, b) => a - b);
    const lim = fin.length <= budget ? Infinity : fin[budget - 1];
    const mask = new Uint8Array(NN);
    for (let k = 0; k < NN; k++) mask[k] = Number.isFinite(order[k]) && order[k] <= lim ? 1 : 0;
    return mask;
  }

  /* ---------- second simulator (heat) ---------- */
  const NB8 = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
  function heatSimulate(S, mask, ratio, steps) {
    const cfg = S.heat_config, [z, wx, wy, mo] = S.static;
    const distNorm = NB8.reduce((a, [dy, dx]) => a + 1 / Math.hypot(dy, dx), 0);
    let fire = Float64Array.from(S.state.fire), fuel = Float64Array.from(S.state.fuel);
    let heat = Float64Array.from(S.state.heat), load = Float64Array.from(S.state.load);
    if (mask) for (let k = 0; k < NN; k++) if (mask[k]) {
      fire[k] = ratio > 0 ? fire[k] : 0; fuel[k] *= ratio; load[k] *= ratio;
    }
    const start = Float64Array.from(fuel);
    /* wind/slope factors are constant: precompute per neighbor */
    const fac = NB8.map(([dy, dx]) => {
      const d = Math.hypot(dy, dx), f = new Float64Array(NN);
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const k = y * N + x;
        const yy = Math.min(N - 1, Math.max(0, y - dy)), xx = Math.min(N - 1, Math.max(0, x - dx));
        f[k] = Math.exp(cfg.wind_coeff * (wx[k] * dx + wy[k] * dy) / d) *
               Math.exp(cfg.slope_coeff * (z[k] - z[yy * N + xx]) / d) / d;
      }
      return f;
    });
    const n = steps || 32;
    for (let t = 0; t < n; t++) {
      const nf = new Float64Array(NN);
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const k = y * N + x;
        let inc = 0;
        for (let i = 0; i < 8; i++) {
          const yy = y - NB8[i][0], xx = x - NB8[i][1];
          if (yy < 0 || yy >= N || xx < 0 || xx >= N) continue;
          inc += fac[i][k] * fire[yy * N + xx];
        }
        heat[k] = (1 - cfg.leak) * heat[k] + cfg.transfer / distNorm * inc;
        const burning = fire[k] > 0 || heat[k] >= cfg.ignition_base + cfg.ignition_moisture * mo[k];
        const b = burning ? Math.min(fuel[k], cfg.mass_rate) : 0;
        nf[k] = b > 0 ? Math.pow(load[k], cfg.emission_power) : 0;
        fuel[k] -= b;
      }
      fire = nf;
    }
    const consumed = new Float64Array(NN);
    for (let k = 0; k < NN; k++) consumed[k] = start[k] - fuel[k];
    return consumed;
  }

  /* ---------- monotone FC-NCA ---------- */
  const softplus = x => (x > 20 ? x : Math.log1p(Math.exp(x)));
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const silu = x => x * sigmoid(x);
  /* neighborhood index k = i*3+j  <->  offset (i-1, j-1) */
  const NB9 = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) NB9.push([i - 1, j - 1]);

  function monoModel(S, ck) {
    const W = ck.weights, [z, wx, wy, mo] = S.static;
    const [ma, mb] = W.moisture_raw.map(softplus), [ra, rb] = W.receptivity_raw.map(softplus);
    const beta = W.beta;
    const weights = Array.from({ length: 9 }, () => new Float64Array(NN));
    const decay = new Float64Array(NN), theta = new Float64Array(NN);
    const inp = new Float64Array(11);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const k = y * N + x;
      NB9.forEach(([di, dj], c) => {
        const yy = Math.min(N - 1, Math.max(0, y + di)), xx = Math.min(N - 1, Math.max(0, x + dj));
        inp[c] = 10 * (z[k] - z[yy * N + xx]);
      });
      inp[9] = wx[k]; inp[10] = wy[k];
      let h = inp;
      W.layers.forEach((L, li) => {
        const o = new Float64Array(L.b.length);
        for (let a = 0; a < L.b.length; a++) {
          let s = L.b[a]; const row = L.w[a];
          for (let b = 0; b < row.length; b++) s += row[b] * h[b];
          o[a] = li < W.layers.length - 1 ? silu(s) : s;
        }
        h = o;
      });
      const damp = Math.exp(-(ma * mo[k] + mb * mo[k] * mo[k]));
      for (let c = 0; c < 9; c++) weights[c][k] = softplus(h[c]) * damp;
      decay[k] = sigmoid(h[9]); theta[k] = softplus(h[10]);
    }
    const hazard = (e, th) => (softplus(beta * (e - th)) - softplus(-beta * th)) / beta;

    function advance(fire, fuel, E) {
      const nf = new Float64Array(NN), nu = new Float64Array(NN), nE = new Float64Array(NN);
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const k = y * N + x, u = Math.max(0, fuel[k]);
        const h0 = hazard(E[k], theta[k]);
        const load = Math.min(1, u * Math.exp(Math.min(h0, 50)));
        const rec = 1 + ra * load + rb * load * load;
        let heat = 0;
        for (let c = 0; c < 9; c++) {
          const yy = y + NB9[c][0], xx = x + NB9[c][1];
          if (yy < 0 || yy >= N || xx < 0 || xx >= N) continue;
          heat += weights[c][k] * fire[yy * N + xx];
        }
        const e1 = E[k] + rec * heat;
        const burned = -u * Math.expm1(h0 - hazard(e1, theta[k]));
        nf[k] = (1 - decay[k]) * fire[k] + burned; nu[k] = u - burned; nE[k] = e1;
      }
      return [nf, nu, nE];
    }
    /* exposure at the treatment step, accumulated over the simulator's history */
    let E = new Float64Array(NN);
    for (const h of S.history) E = advance(h.fire, h.fuel, E)[2];

    return function rollout(mask, ratio, steps) {
      let fire = Float64Array.from(S.state.fire), fuel = Float64Array.from(S.state.fuel), e = Float64Array.from(E);
      if (mask) for (let k = 0; k < NN; k++) if (mask[k]) { fuel[k] *= ratio; if (ratio === 0) fire[k] = 0; }
      const start = Float64Array.from(fuel);
      const n = steps || 32;
      for (let t = 0; t < n; t++) [fire, fuel, e] = advance(fire, fuel, e);
      const consumed = new Float64Array(NN);
      for (let k = 0; k < NN; k++) consumed[k] = start[k] - fuel[k];
      return consumed;
    };
  }

  /* reduction of burned cells outside the plan, as in Evaluator */
  function reduction(before, after, mask, thr = 0.1) {
    let b0 = 0, b = 0, a = 0;
    for (let k = 0; k < NN; k++) {
      if (before[k] >= thr) b0++;
      if (mask && mask[k]) continue;
      if (before[k] >= thr) b++;
      if (after[k] >= thr) a++;
    }
    return { value: (b - a) / Math.max(1, b0), before: b0, after: a };
  }

  root.FCNCA = { N, eligibleFromFire, rasterize, heatSimulate, monoModel, reduction };
})(typeof window !== 'undefined' ? window : globalThis);
