/* Runs the trained FC-NCA live. model.json holds the compiled step (nca.wasm) and the 16,144 weights,
   sahne.json the terrain, wind, moisture, fuel and the cleared cells. Nothing here is a recording. */
{
const $ = i => document.getElementById(i), cv = $('c'), cx = cv.getContext('2d');
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const STEPS_PER_SEC = 12, HOLD_MS = 3500;
/* forest light to dark, burnt, burning */
const G = [[156,191,107],[118,166,85],[82,139,72],[53,110,62],[34,82,52]];
const CH = [[28,25,23],[42,37,33],[56,49,43]];
const FI = [[217,54,15],[255,106,19],[255,169,31],[255,224,102]];
const B4 = [[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]];

(async () => {
  const [m, s] = await Promise.all(['model.json', 'sahne.json'].map(f => fetch(f).then(r => r.json())));
  const W = s.w, H = s.h, N = W * H;
  const ex = (await WebAssembly.instantiate(bytes(m.wasm))).instance.exports;
  const mem = p => new Float32Array(ex.memory.buffer, ex[p]());
  const w = new Float32Array(bytes(m.weights).buffer);
  let o = 0;
  for (const [p, k] of [['pW1', 7168], ['pB1', 128], ['pW2', 8192], ['pB2', 64], ['pW3', 512], ['pB3', 8], ['pK', 72]]) { mem(p).set(w.subarray(o, o + k)); o += k; }
  const dec = (b, lo, hi) => Float32Array.from(new Uint16Array(bytes(b).buffer), v => lo + v / 65535 * (hi - lo));
  const fuel0 = dec(s.fuel, 0, 1), st = s.static.map((b, i) => dec(b, ...s.ranges[i]));
  const bits = bytes(s.clear), clear = Uint8Array.from({ length: N }, (_, i) => bits[i >> 3] >> (7 - (i & 7)) & 1);
  st.forEach((a, i) => mem('pStatic').set(a, i * 128 * 72));
  const fire = mem('pFire').subarray(0, N), fuel = mem('pFuel').subarray(0, N), hidden = mem('pHidden').subarray(0, 6 * 128 * 72);

  /* the map under the fire: elevation in five greens with an ordered dither */
  const z = st[0], lo = Math.min(...z), hi = Math.max(...z), ground = new Uint8Array(N), ash = new Uint8Array(N);
  let r = 7;
  for (let i = 0; i < N; i++) {
    const t = B4[(i / W | 0) % 4][i % W % 4] / 16 + 1 / 32;
    ground[i] = Math.min(4, Math.floor((z[i] - lo) / (hi - lo) * .999 * 4 + t));
    r = (r * 1103515245 + 12345) & 0x7fffffff; const q = (r >> 8) / 0x7fffff; ash[i] = q < .6 ? 0 : q < .88 ? 1 : 2;
  }
  const img = cx.createImageData(W, H);
  function draw() {
    for (let i = 0; i < N; i++) {
      const f = fire[i], c = clear[i] ? [255, 255, 255] : f > .08 ? FI[f < .22 ? 0 : f < .42 ? 1 : f < .62 ? 2 : 3] : fuel0[i] - fuel[i] > .1 ? CH[ash[i]] : G[ground[i]];
      img.data.set(c, i * 4); img.data[i * 4 + 3] = 255;
    }
    cx.putImageData(img, 0, 0);
  }
  /* same ignition as the simulator's: a small warm spot, only where there is fuel */
  function ignite(cy, cxx) {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const d = (y - cy) ** 2 + (x - cxx) ** 2, i = y * W + x;
      if (d <= 4.5 && fuel[i] > .05) fire[i] = Math.max(fire[i], .85 * Math.exp(-d / 2.2));
    }
  }
  function reset() { ex.reset(); fuel.set(fuel0); fire.fill(0); hidden.fill(0); for (const [y, x] of s.ignite) ignite(y, x); }
  const hot = () => { for (let i = 0; i < N; i++) if (fire[i] > .08) return true; return false; };

  cv.addEventListener('mousedown', e => e.preventDefault());
  cv.addEventListener('pointerdown', e => {
    e.preventDefault();
    const b = cv.getBoundingClientRect();
    ignite(Math.floor((e.clientY - b.top) / b.height * H), Math.floor((e.clientX - b.left) / b.width * W));
    paused = false; endAt = 0; draw();
  });
  let last = 0, endAt = 0, paused = matchMedia('(prefers-reduced-motion:reduce)').matches;
  reset();
  if (paused) for (let i = 0; i < 70; i++) ex.step(H, W);
  draw();
  $('live').textContent = 'FC-NCA şu an burada çalışıyor. Ormana tıkla, yangın başlasın.';
  window.nca = { step: () => ex.step(H, W), draw, reset, ignite, fire, fuel };
  requestAnimationFrame(function loop(t) {
    requestAnimationFrame(loop);
    if (paused || t - last < 1000 / STEPS_PER_SEC) return;
    last = t;
    if (endAt) { if (t > endAt) { endAt = 0; reset(); draw(); } return; }
    ex.step(H, W); draw();
    if (!hot()) endAt = t + HOLD_MS;
  });
})().catch(e => { $('live').textContent = 'Model bu tarayıcıda çalışmadı.'; console.error(e); });
}
