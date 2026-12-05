// Yaşayan ekosistem 3B Petri Kabı demosu (demo/life3d.html).
// Fizik demo/life.js, kural GPU'da demo/life_gpu.js, 3B petri kabı ve canlı kabartma saf WebGL2.
(function () {
  "use strict";
  const model = window.LIFE_MODEL, states = window.LIFE_STATES || [];
  const $ = (id) => document.getElementById(id);
  if (!model || !states.length) {
    $("app").style.display = "none";
    $("nomodels").style.display = "block";
    return;
  }

  const S = states[0].H, M = 3, V = 4, E = 5;
  const canvas = $("view3d"), chart = $("chart");
  const cctx = chart.getContext("2d");
  const css = getComputedStyle(document.documentElement), color = (n) => css.getPropertyValue(n).trim();
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const world = new LifeWorld(model, S, S);

  // Soy görünümü için sabit rastgele izdüşüm (genom -> renk)
  let seed = 12345;
  const rand01 = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const proj = Array.from({ length: 3 * world.G }, () => (rand01() - 0.5) * 1.2);

  let running = !matchMedia("(prefers-reduced-motion: reduce)").matches, speed = 20, budget = 0, relief = 1.2;
  let lastFrame = performance.now(), tool = "follow", viewMode = "rgb", followId = null;
  let stepsSec = 0, fpsT = performance.now(), lastStats = -Infinity, gpu = null;

  // Kamera durumu (küresel koordinatlar: hedef (0, 0, 0))
  const cam = { yaw: 0.55, pitch: 0.88, dist: 2.85, tyaw: 0.55, tpitch: 0.88, tdist: 2.85 };
  let orbitDrag = null, toolDrag = null, hoverDish = null;

  const HINTS = {
    orbit: "Sürükleyerek petri kabını döndürün ve eğin. Tekerlekle yakınlaştırın.",
    follow: "Bir canlıya tıklayın. Hızı, avcılık payı, yaşı ve ebeveyni yukarıda izlenir.",
    cut: "Agar üzerindeki bir canlının üstünden çizgi çekerek kesin.",
    erase: "Sürükleyerek bir bölgeyi silin. Besin agara döner, kenarda yara oluşur.",
    seed: "Agara tıklayın. İzlenen canlının (yoksa rastgele bir canlının) genomuyla tohum ekilir.",
  };

  // --- Küçük mat4 / vec3 yardımcıları (column-major) ---
  function norm3(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; }
  function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function cross3(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

  function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function lookAt(eye, target, up) {
    const z = norm3(sub3(eye, target));
    const x = norm3(cross3(up, z));
    const y = cross3(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1,
    ]);
  }

  function mul4(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++)
      for (let r = 0; r < 4; r++)
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  }

  function inv4(m) {
    const o = new Float32Array(16);
    const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
    const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
    const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
    const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (!det) return o;
    det = 1 / det;
    o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
    o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
    o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
    o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
    o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
    o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
    o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
    o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
    o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return o;
  }

  function cameraEye() {
    const cp = Math.cos(cam.pitch);
    return [cam.dist * cp * Math.sin(cam.yaw), cam.dist * Math.sin(cam.pitch), cam.dist * cp * Math.cos(cam.yaw)];
  }

  let viewProj = new Float32Array(16), invViewProj = new Float32Array(16);

  // --- WebGL2 3B Petri Kabı Motoru ---
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, depth: true });
  if (!gl) {
    $("engine").textContent = "WebGL2 desteklenmiyor; 2B demo için life.html kullanın.";
    return;
  }

  function compile(vsSrc, fsSrc) {
    const p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vsSrc], [gl.FRAGMENT_SHADER, fsSrc]]) {
      const sh = gl.createShader(t);
      gl.shaderSource(sh, s);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  // 1) Masa yüzeyi + sade petri gölgesi
  const benchProg = compile(`#version 300 es
    in vec2 aPos;
    uniform mat4 uVP;
    out vec2 vXZ;
    void main() {
      vXZ = aPos * 3.4;
      gl_Position = uVP * vec4(vXZ.x, -0.074, vXZ.y, 1.0);
    }`, `#version 300 es
    precision highp float;
    in vec2 vXZ;
    uniform vec3 uBg;
    uniform float uDark;
    out vec4 frag;
    void main() {
      float r = length(vXZ);
      float rSh = length(vXZ - vec2(0.05, -0.04));
      // Yumuşak temel gölge + cam taban kenarında ince temas gölgesi
      float shadow = smoothstep(1.18, 0.96, rSh) * (uDark > 0.5 ? 0.38 : 0.085);
      float contact = exp(-pow((r - 1.015) / 0.022, 2.0)) * (uDark > 0.5 ? 0.28 : 0.10);
      float caustic = exp(-pow((rSh - 1.04) / 0.028, 2.0)) * (uDark > 0.5 ? 0.05 : 0.04);
      float vig = smoothstep(3.4, 0.9, r);
      vec3 col = uBg * (0.95 + 0.05 * vig) - shadow - contact + vec3(0.90, 0.97, 1.0) * caustic;
      frag = vec4(col, 1.0);
    }`);

  // 2) Agar yüzeyi ve 3B yaşayan organizma kabartması (192x192 alt-bölümlü ızgara)
  const agarProg = compile(`#version 300 es
    in vec2 aUV;
    uniform mat4 uVP;
    uniform sampler2D uField;
    uniform float uRelief;
    out vec2 vUV;
    out vec3 vPos;
    void main() {
      vUV = aUV;
      vec2 xz = (aUV * 2.0 - 1.0) * 0.985;
      vec4 f = texture(uField, aUV);
      // r: yumuşatılmış kütle, g: enerji, b: besin, a: yara
      float edge = smoothstep(0.985, 0.955, length(xz));
      float h = f.r * (0.048 * uRelief) * (0.72 + 0.45 * f.g) * edge;
      // Besin yoğunluğu agarı çok hafifçe kabartır
      h += (f.b - 0.5) * 0.004 * edge;
      vPos = vec3(xz.x, h, xz.y);
      gl_Position = uVP * vec4(vPos, 1.0);
    }`, `#version 300 es
    precision highp float;
    in vec2 vUV;
    in vec3 vPos;
    uniform sampler2D uColor;
    uniform sampler2D uField;
    uniform vec3 uEye;
    uniform float uRelief;
    uniform float uDark;
    uniform vec4 uFollow;   // (x, z, radius, active)
    uniform vec4 uBrush;    // (x, z, radius, active)
    uniform vec4 uCutA;     // (x0, z0, x1, z1)
    uniform float uCutOn;
    uniform vec3 uWoundCol;
    out vec4 frag;

    float heightAt(vec2 uv) {
      vec4 f = texture(uField, uv);
      return f.r * (0.052 * uRelief) * (0.72 + 0.45 * f.g) + (f.b - 0.5) * 0.004;
    }

    float segDist(vec2 p, vec2 a, vec2 b) {
      vec2 pa = p - a, ba = b - a;
      float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
      return length(pa - ba * h);
    }

    void main() {
      float r = length(vPos.xz);
      if (r > 0.985) discard;
      vec4 colTex = texture(uColor, vUV);
      vec4 fld = texture(uField, vUV);
      float mass = colTex.a;
      float smoothM = fld.r;
      float energy = fld.g;
      float nutrient = fld.b;

      // Merkezi farklarla pürüzsüz 3B yüzey normali
      float eps = 1.0 / ${S}.0;
      float hL = heightAt(vUV - vec2(eps, 0.0));
      float hR = heightAt(vUV + vec2(eps, 0.0));
      float hD = heightAt(vUV - vec2(0.0, eps));
      float hU = heightAt(vUV + vec2(0.0, eps));
      float stepW = 2.0 * 0.985 * eps;
      vec3 N = normalize(vec3(hL - hR, 2.0 * stepW, hD - hU));

      vec3 Vdir = normalize(uEye - vPos);
      vec3 L1 = normalize(vec3(-0.55, 0.85, 0.45));   // ana stüdyo ışığı
      vec3 L2 = normalize(vec3(0.7, 0.45, -0.55));    // serin dolgu ışığı
      float diff1 = max(dot(N, L1), 0.0);
      float diff2 = max(dot(N, L2), 0.0);
      vec3 H1 = normalize(L1 + Vdir);
      vec3 H2 = normalize(L2 + Vdir);

      // Agar jel tabanı: hafif yarı saydam laboratuvar agarı
      vec3 agarBase = uDark > 0.5
        ? mix(vec3(0.11, 0.13, 0.14), vec3(0.16, 0.21, 0.23), nutrient)
        : mix(vec3(0.92, 0.92, 0.89), vec3(0.86, 0.91, 0.94), nutrient * 0.65);

      // Canlı kenarlarında agara düşen yumuşak ortam gölgesi (AO)
      float ao = 1.0 - smoothstep(0.02, 0.35, smoothM) * (1.0 - smoothstep(0.15, 0.65, mass)) * 0.28;
      vec3 baseCol = mix(agarBase * ao, colTex.rgb, clamp(mass, 0.0, 1.0));

      // Canlı doku ıslak/jelatinimsi parıltı, agar daha yumuşak mat-saten parıltı
      float specPow = mix(24.0, 64.0, smoothstep(0.08, 0.5, mass));
      float specStr = mix(0.10, 0.42, smoothstep(0.08, 0.5, mass));
      float spec = pow(max(dot(N, H1), 0.0), specPow) * specStr + pow(max(dot(N, H2), 0.0), 20.0) * 0.10;

      // Subsurface / kenar parıltısı (canlı dokularda ince yarı saydamlık hissi)
      float fres = pow(1.0 - max(dot(N, Vdir), 0.0), 3.0);
      vec3 sss = colTex.rgb * fres * smoothstep(0.1, 0.7, mass) * (0.20 + 0.18 * energy);

      vec3 lit = baseCol * (0.44 + 0.56 * diff1 + 0.16 * diff2) + vec3(1.0, 0.99, 0.96) * spec + sss;

      // Petri kabı iç cam kenarında ince, temiz menisküs çizgisi
      float meniscus = smoothstep(0.962, 0.985, r);
      lit = mix(lit, lit * 0.96 + (uDark > 0.5 ? vec3(0.10, 0.14, 0.15) : vec3(0.05, 0.07, 0.08)), meniscus * 0.45);

      // İzlenen canlı halkası
      if (uFollow.w > 0.5) {
        float d = abs(length(vPos.xz - uFollow.xy) - uFollow.z);
        float ring = 1.0 - smoothstep(0.005, 0.013, d);
        lit = mix(lit, uWoundCol, ring * 0.92);
      }
      // Silgi fırça halkası
      if (uBrush.w > 0.5) {
        float d = abs(length(vPos.xz - uBrush.xy) - uBrush.z);
        float ring = 1.0 - smoothstep(0.004, 0.011, d);
        lit = mix(lit, uWoundCol, ring * 0.85);
      }
      // Kesme çizgisi
      if (uCutOn > 0.5) {
        float d = segDist(vPos.xz, uCutA.xy, uCutA.zw);
        float line = 1.0 - smoothstep(0.004, 0.011, d);
        lit = mix(lit, uWoundCol, line * 0.95);
      }

      float alpha = smoothstep(0.985, 0.978, r);
      frag = vec4(lit, alpha);
    }`);

  // 3) Agar jel yan duvarı + keskin köşeli sade borosilikat cam petri kabı
  const glassProg = compile(`#version 300 es
    in vec3 aPos;
    in vec3 aNorm;
    in float aPart; // 0: duvar/taban, 1: üst keskin cam kenar
    uniform mat4 uVP;
    out vec3 vPos;
    out vec3 vNorm;
    out float vPart;
    void main() {
      vPos = aPos;
      vNorm = aNorm;
      vPart = aPart;
      gl_Position = uVP * vec4(aPos, 1.0);
    }`, `#version 300 es
    precision highp float;
    in vec3 vPos;
    in vec3 vNorm;
    in float vPart;
    uniform vec3 uEye;
    uniform vec4 uTint;     // rgb + baz saydamlık
    uniform float uGlass;   // 1 = cam, 0 = agar yan duvarı
    uniform float uDark;
    out vec4 frag;
    void main() {
      vec3 N = normalize(vNorm);
      if (!gl_FrontFacing) N = -N;
      vec3 V = normalize(uEye - vPos);
      vec3 L1 = normalize(vec3(-0.55, 0.85, 0.45));
      vec3 L2 = normalize(vec3(0.75, 0.40, -0.55));
      if (uGlass < 0.5) {
        float diff = 0.68 + 0.32 * max(dot(N, L1), 0.0);
        frag = vec4(uTint.rgb * diff, uTint.a);
        return;
      }
      float ndv = max(dot(N, V), 0.0);
      float fres = pow(1.0 - ndv, 3.6);
      vec3 H1 = normalize(L1 + V);
      vec3 H2 = normalize(L2 + V);
      float spec1 = pow(max(dot(N, H1), 0.0), 160.0) * 1.15;
      float spec2 = pow(max(dot(N, H2), 0.0), 72.0) * 0.42;
      // Borosilikat camın keskin üst kenarında iç yansıma parıltısı (hafif buz/nane tonu)
      vec3 edgeCol = uDark > 0.5 ? vec3(0.76, 0.90, 0.92) : vec3(0.78, 0.89, 0.90);
      vec3 rimCol = uDark > 0.5 ? vec3(0.86, 0.96, 0.98) : vec3(0.92, 0.97, 0.98);
      // Silindirik duvarda sade dikey stüdyo yansıma şeridi
      float envBand = smoothstep(0.75, 0.98, abs(dot(normalize(vec2(N.x, N.z) + 1e-5), normalize(vec2(-0.55, 0.45))))) * (1.0 - abs(N.y)) * 0.16;
      vec3 col = mix(uTint.rgb, edgeCol, fres * 0.85) + vec3(1.0) * (spec1 + spec2 + envBand);
      float alpha = uTint.a + fres * 0.52 + spec1 * 0.65 + spec2 * 0.25 + envBand * 0.45;
      if (vPart > 0.5) {
        // Keskin üst dudak: cam kalınlığı boyunca temiz, parlak optik çizgi
        col = mix(edgeCol, rimCol, 0.55) + vec3(1.0) * (spec1 * 0.8 + 0.12);
        alpha = clamp(0.42 + fres * 0.45 + spec1 * 0.5, 0.0, 0.86);
      }
      frag = vec4(col, clamp(alpha, 0.0, 0.88));
    }`);

  // --- Geometri oluşturucular ---
  function makeVao(prog, attribs, idx) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    for (const [name, data, size] of attribs) {
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, name);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    }
    let count = 0, type = gl.UNSIGNED_SHORT;
    if (idx) {
      const ib = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
      count = idx.length;
      type = idx instanceof Uint32Array ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
    }
    gl.bindVertexArray(null);
    return { vao, count, type };
  }

  // Masa dörtgeni
  const benchVao = makeVao(benchProg, [
    ["aPos", new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]), 2],
  ]);

  // 192x192 agar kabartma ızgarası
  const GSEG = S;
  const agarUV = new Float32Array((GSEG + 1) * (GSEG + 1) * 2);
  const agarIdx = new Uint32Array(GSEG * GSEG * 6);
  let p = 0;
  for (let j = 0; j <= GSEG; j++)
    for (let i = 0; i <= GSEG; i++) { agarUV[p++] = i / GSEG; agarUV[p++] = j / GSEG; }
  p = 0;
  for (let j = 0; j < GSEG; j++)
    for (let i = 0; i < GSEG; i++) {
      const a = j * (GSEG + 1) + i, b = a + 1, c = a + GSEG + 1, d = c + 1;
      agarIdx[p++] = a; agarIdx[p++] = c; agarIdx[p++] = b;
      agarIdx[p++] = b; agarIdx[p++] = c; agarIdx[p++] = d;
    }
  const agarVao = makeVao(agarProg, [["aUV", agarUV, 2]], agarIdx);

  // Keskin köşeli dönel yüzey üretici: her profil kenarı kendi düz normalini alır (yumuşatma yok)
  function makeSharpLathe(segments, segs = 160) {
    const pos = [], norm = [], part = [], idx = [];
    let base = 0;
    const stride = segs + 1;
    for (const [r0, y0, r1, y1, pFlag = 0] of segments) {
      const dr = r1 - r0, dy = y1 - y0, l = Math.hypot(dr, dy) || 1;
      const nr = dy / l, ny = -dr / l;
      for (const [r, y] of [[r0, y0], [r1, y1]]) {
        for (let s = 0; s <= segs; s++) {
          const th = (s / segs) * Math.PI * 2, c = Math.cos(th), sn = Math.sin(th);
          pos.push(r * c, y, r * sn);
          norm.push(nr * c, ny, nr * sn);
          part.push(pFlag);
        }
      }
      for (let s = 0; s < segs; s++) {
        const a = base + s, b = a + 1, c = a + stride, d = c + 1;
        idx.push(a, c, b, b, c, d);
      }
      base += stride * 2;
    }
    return makeVao(glassProg, [
      ["aPos", new Float32Array(pos), 3],
      ["aNorm", new Float32Array(norm), 3],
      ["aPart", new Float32Array(part), 1],
    ], new Uint16Array(idx));
  }

  // Agar yan duvarı (y = -0.052 .. 0.0)
  const agarSideVao = makeSharpLathe([[0.985, -0.052, 0.985, 0.0, 0]], 160);

  // Keskin 90° köşeli sade laboratuvar petri kabı: düz taban, dik dış duvar, düz üst kenar, dik iç duvar
  const glassVao = makeSharpLathe([
    [0.0,   -0.072, 1.024, -0.072, 0], // düz dış taban
    [1.024, -0.072, 1.024,  0.158, 0], // dik dış cam duvar
    [1.024,  0.158, 0.994,  0.158, 1], // keskin düz üst cam kenar
    [0.994,  0.158, 0.994, -0.052, 0], // dik iç cam duvar
    [0.994, -0.052, 0.0,   -0.052, 0], // düz iç taban
  ], 160);

  // --- Canlı simülasyon dokuları ---
  function makeTex() {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, S, S, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }
  const colorTex = makeTex(), fieldTex = makeTex();
  const colorBuf = new Uint8Array(S * S * 4), fieldBuf = new Uint8Array(S * S * 4);
  const massSmooth = new Float32Array(S * S);

  function uploadWorld() {
    const { N, C, G, x, g, R, nb } = world;
    // Kabartma için 3x3 hafif yumuşatılmış kütle: organizmalar pürüzsüz kubbeli görünür
    for (let i = 0; i < N; i++) {
      let s = x[i * C + M] * 4;
      for (let j = 0; j < 9; j++) s += x[nb[i * 9 + j] * C + M];
      massSmooth[i] = Math.min(1, s / 13);
    }
    for (let i = 0; i < N; i++) {
      const m = Math.min(1, Math.max(0, x[i * C + M]));
      let r, gg, b, al = m;
      if (viewMode === "rgb") {
        r = x[i * C] * 255; gg = x[i * C + 1] * 255; b = x[i * C + 2] * 255;
      } else if (viewMode === "lineage") {
        const c = [0, 0, 0];
        for (let k = 0; k < 3; k++) {
          let s = 0;
          for (let q = 0; q < G; q++) s += proj[k * G + q] * g[i * G + q];
          c[k] = 127.5 + 127.5 * Math.tanh(s);
        }
        [r, gg, b] = c;
      } else if (viewMode === "energy") {
        const e = Math.min(1, Math.max(0, x[i * C + E] / 2));
        r = 255 * e; gg = 120 * e; b = 20; al = m;
      } else {
        const v = Math.min(1, R[i]);
        r = 42; gg = 120; b = 214; al = v;
      }
      colorBuf[i * 4] = Math.max(0, Math.min(255, r));
      colorBuf[i * 4 + 1] = Math.max(0, Math.min(255, gg));
      colorBuf[i * 4 + 2] = Math.max(0, Math.min(255, b));
      colorBuf[i * 4 + 3] = Math.max(0, Math.min(255, al * 255));

      const en = Math.min(1, Math.max(0, x[i * C + E] / 2));
      const nut = Math.min(1, Math.max(0, R[i]));
      const wnd = Math.min(1, Math.max(0, x[i * C + V]));
      fieldBuf[i * 4] = Math.round(massSmooth[i] * 255);
      fieldBuf[i * 4 + 1] = Math.round(en * 255);
      fieldBuf[i * 4 + 2] = Math.round(nut * 255);
      fieldBuf[i * 4 + 3] = Math.round(wnd * 255);
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, colorTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, S, S, gl.RGBA, gl.UNSIGNED_BYTE, colorBuf);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, fieldTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, S, S, gl.RGBA, gl.UNSIGNED_BYTE, fieldBuf);
  }

  function hexToRgb01(s) {
    const m = /^#([0-9a-f]{6})$/i.exec(s);
    if (!m) return [0.82, 0.01, 0.11];
    const v = parseInt(m[1], 16);
    return [(v >> 16) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
  }
  const bgRgb = dark ? [0.08, 0.085, 0.09] : [0.935, 0.935, 0.915];
  const woundRgb = hexToRgb01(color("--wound"));

  // Uniform önbelleği
  const uLoc = (prog, names) => Object.fromEntries(names.map((n) => [n, gl.getUniformLocation(prog, n)]));
  const uBench = uLoc(benchProg, ["uVP", "uBg", "uDark"]);
  const uAgar = uLoc(agarProg, ["uVP", "uColor", "uField", "uEye", "uRelief", "uDark", "uFollow", "uBrush", "uCutA", "uCutOn", "uWoundCol"]);
  const uGlass = uLoc(glassProg, ["uVP", "uEye", "uTint", "uGlass", "uDark"]);

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  }

  function render3D() {
    resize();
    // Yumuşak kamera sönümleme
    cam.yaw += (cam.tyaw - cam.yaw) * 0.18;
    cam.pitch += (cam.tpitch - cam.pitch) * 0.18;
    cam.dist += (cam.tdist - cam.dist) * 0.18;

    const aspect = canvas.width / canvas.height;
    const eye = cameraEye();
    viewProj = mul4(perspective(0.68, aspect, 0.1, 20.0), lookAt(eye, [0, 0.02, 0], [0, 1, 0]));
    invViewProj = inv4(viewProj);

    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(bgRgb[0], bgRgb[1], bgRgb[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);

    // 1) Masa + gölge
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.useProgram(benchProg);
    gl.uniformMatrix4fv(uBench.uVP, false, viewProj);
    gl.uniform3fv(uBench.uBg, bgRgb);
    gl.uniform1f(uBench.uDark, dark ? 1 : 0);
    gl.bindVertexArray(benchVao.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // 2) Agar yan duvarı
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(glassProg);
    gl.uniformMatrix4fv(uGlass.uVP, false, viewProj);
    gl.uniform3fv(uGlass.uEye, eye);
    gl.uniform4fv(uGlass.uTint, dark ? [0.14, 0.18, 0.20, 0.92] : [0.85, 0.88, 0.87, 0.92]);
    gl.uniform1f(uGlass.uGlass, 0.0);
    gl.bindVertexArray(agarSideVao.vao);
    gl.drawElements(gl.TRIANGLES, agarSideVao.count, agarSideVao.type, 0);

    // 3) Agar üst yüzeyi + 3B canlı kabartması
    gl.useProgram(agarProg);
    gl.uniformMatrix4fv(uAgar.uVP, false, viewProj);
    gl.uniform1i(uAgar.uColor, 0);
    gl.uniform1i(uAgar.uField, 1);
    gl.uniform3fv(uAgar.uEye, eye);
    gl.uniform1f(uAgar.uRelief, relief);
    gl.uniform1f(uAgar.uDark, dark ? 1 : 0);
    gl.uniform3fv(uAgar.uWoundCol, woundRgb);

    const o = world.orgs.get(followId);
    if (o && o.alive) {
      const [cy, cx] = o.centroid;
      const fx = ((cx + 0.5) / S * 2 - 1) * 0.985;
      const fz = ((cy + 0.5) / S * 2 - 1) * 0.985;
      const fr = ((Math.sqrt(o.area / Math.PI) + 3) / S) * 1.97;
      gl.uniform4f(uAgar.uFollow, fx, fz, fr, 1);
    } else {
      gl.uniform4f(uAgar.uFollow, 0, 0, 0, 0);
    }
    if (hoverDish && tool === "erase") {
      gl.uniform4f(uAgar.uBrush, hoverDish.x, hoverDish.z, (+$("brush").value / S) * 1.97, 1);
    } else {
      gl.uniform4f(uAgar.uBrush, 0, 0, 0, 0);
    }
    if (toolDrag && tool === "cut") {
      gl.uniform4f(uAgar.uCutA, toolDrag.a.x, toolDrag.a.z, toolDrag.b.x, toolDrag.b.z);
      gl.uniform1f(uAgar.uCutOn, 1);
    } else {
      gl.uniform4f(uAgar.uCutA, 0, 0, 0, 0);
      gl.uniform1f(uAgar.uCutOn, 0);
    }
    gl.bindVertexArray(agarVao.vao);
    gl.drawElements(gl.TRIANGLES, agarVao.count, agarVao.type, 0);

    // 4) Cam petri kabı (arka yüzler sonra ön yüzler: saydamlık hatasız)
    gl.depthMask(false);
    gl.enable(gl.CULL_FACE);
    gl.useProgram(glassProg);
    gl.uniformMatrix4fv(uGlass.uVP, false, viewProj);
    gl.uniform3fv(uGlass.uEye, eye);
    gl.uniform4fv(uGlass.uTint, dark ? [0.76, 0.89, 0.92, 0.05] : [0.82, 0.92, 0.94, 0.06]);
    gl.uniform1f(uGlass.uGlass, 1.0);
    gl.uniform1f(uGlass.uDark, dark ? 1 : 0);
    gl.bindVertexArray(glassVao.vao);
    gl.cullFace(gl.FRONT);
    gl.drawElements(gl.TRIANGLES, glassVao.count, glassVao.type, 0);
    gl.cullFace(gl.BACK);
    gl.drawElements(gl.TRIANGLES, glassVao.count, glassVao.type, 0);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(true);
  }

  // --- Işın-düzlem kesişimi (ekran noktası -> agar Y=0 düzlemi -> ızgara hücresi) ---
  function pickAgar(e) {
    const r = canvas.getBoundingClientRect();
    const nx = ((e.clientX - r.left) / r.width) * 2 - 1;
    const ny = 1 - ((e.clientY - r.top) / r.height) * 2;
    const unproj = (nz) => {
      const m = invViewProj;
      const w = m[3] * nx + m[7] * ny + m[11] * nz + m[15];
      return [
        (m[0] * nx + m[4] * ny + m[8] * nz + m[12]) / w,
        (m[1] * nx + m[5] * ny + m[9] * nz + m[13]) / w,
        (m[2] * nx + m[6] * ny + m[10] * nz + m[14]) / w,
      ];
    };
    const p0 = unproj(-1), p1 = unproj(1);
    const dy = p1[1] - p0[1];
    if (Math.abs(dy) < 1e-6) return null;
    const t = -p0[1] / dy;
    if (t < 0) return null;
    const x = p0[0] + (p1[0] - p0[0]) * t;
    const z = p0[2] + (p1[2] - p0[2]) * t;
    const gx = ((x / 0.985) * 0.5 + 0.5) * S;
    const gy = ((z / 0.985) * 0.5 + 0.5) * S;
    return { x, z, gx, gy, inside: x * x + z * z <= 0.985 * 0.985 };
  }
  const cellAt = (p) => (((Math.floor(p.gy) % S) + S) % S) * S + (((Math.floor(p.gx) % S) + S) % S);

  // --- Başlangıç & Sıfırlama ---
  function start(k) {
    const st = states[k];
    world.loadState(st);
    followId = null;
    $("mu").value = st.name === "mu0" ? 0 : model.world.mu;
    $("mu").oninput();
    document.querySelectorAll("#starts button").forEach((b, i) => b.classList.toggle("on", i === k));
    $("start-hint").textContent = st.label;
    if (!gpu && location.hash !== "#cpu") {
      gpu = LifeGPU.create(world);
      if (gpu) world.forwardHook = (out) => gpu.forward(out);
    }
    $("engine").textContent = world.forwardHook ? `Kural GPU'da çalışıyor: ${gpu.renderer}` : "Kural işlemcide çalışıyor (yavaş). Hızı düşürmek ısınmayı azaltır.";
    uploadWorld();
    updatePanels();
    drawChart();
  }

  function startFresh() {
    world.reset(12);
    followId = null;
    document.querySelectorAll("#starts button").forEach((b) => b.classList.remove("on"));
    $("start-hint").textContent = "sıfırdan (t = 0, 12 ata tohumu)";
    uploadWorld();
    updatePanels();
    drawChart();
  }

  // --- Kontroller ---
  states.forEach((st, k) => {
    const b = document.createElement("button");
    b.textContent = { ata: "Ata", mu1: "Evrimleşmiş", mu0: "Mutasyonsuz" }[st.name] || st.name;
    b.onclick = () => start(k);
    $("starts").appendChild(b);
  });
  const bind = (id, fmt, fn) => {
    const el = $(id), o = $(id + "-o");
    el.oninput = () => { o.textContent = fmt(+el.value); fn && fn(+el.value); };
    el.oninput();
  };
  bind("brush", (v) => v);
  bind("relief", (v) => v.toFixed(1), (v) => (relief = v));
  bind("mu", (v) => v.toFixed(2), (v) => (world.p.mu = v));
  bind("speed", (v) => v, (v) => (speed = v));
  const syncPlay = () => ($("play").textContent = running ? "Duraklat" : "Oynat");
  $("play").onclick = () => { running = !running; syncPlay(); };
  syncPlay();
  $("step").onclick = () => { world.step(); uploadWorld(); updatePanels(); };
  $("reset").onclick = startFresh;

  document.querySelectorAll("#views button").forEach((b) => (b.onclick = () => {
    viewMode = b.dataset.view;
    document.querySelectorAll("#views button").forEach((o) => o.classList.toggle("on", o === b));
    uploadWorld();
  }));

  const CAMS = {
    angle: { yaw: 0.55, pitch: 0.88, dist: 2.85 },
    top:   { yaw: 0.0,  pitch: 1.54, dist: 2.75 },
    low:   { yaw: 0.45, pitch: 0.36, dist: 2.65 },
  };
  document.querySelectorAll("#cams button").forEach((b) => (b.onclick = () => {
    const c = CAMS[b.dataset.cam];
    cam.tyaw = c.yaw; cam.tpitch = c.pitch; cam.tdist = c.dist;
    document.querySelectorAll("#cams button").forEach((o) => o.classList.toggle("on", o === b));
  }));

  function setTool(t) {
    tool = t;
    document.querySelectorAll("#tools button").forEach((b) => b.classList.toggle("on", b.dataset.tool === t));
    $("tool-hint").textContent = HINTS[t];
    canvas.classList.toggle("tool-cursor", t !== "orbit");
  }
  document.querySelectorAll("#tools button").forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
  setTool("follow");

  function seedAt(p) {
    const live = world.liveOrgs();
    const src = world.orgs.get(followId);
    const g = src && src.alive ? src.genome : live.length ? live[Math.floor(Math.random() * live.length)].genome : null;
    const i = cellAt(p);
    world.plant(Math.floor(i / S), i % S, g);
    uploadWorld();
  }

  // --- Fare & dokunmatik etkileşim ---
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    const hit = pickAgar(e);
    const wantOrbit = tool === "orbit" || e.button === 2 || e.button === 1 || e.shiftKey || !hit || !hit.inside;
    if (wantOrbit) {
      orbitDrag = { x: e.clientX, y: e.clientY };
      canvas.classList.add("dragging");
      document.querySelectorAll("#cams button").forEach((o) => o.classList.remove("on"));
      return;
    }
    toolDrag = { a: hit, b: hit };
    if (tool === "erase") { world.erase(Math.floor(hit.gy), Math.floor(hit.gx), +$("brush").value); uploadWorld(); }
    else if (tool === "seed") seedAt(hit);
    else if (tool === "follow") {
      const l = world.labels[cellAt(hit)];
      followId = l ? world.labelToId.get(l) : null;
      if (followId === undefined) followId = null;
      updatePanels();
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    if (orbitDrag) {
      cam.tyaw -= (e.clientX - orbitDrag.x) * 0.008;
      cam.tpitch = Math.max(0.22, Math.min(1.55, cam.tpitch + (e.clientY - orbitDrag.y) * 0.007));
      orbitDrag = { x: e.clientX, y: e.clientY };
      return;
    }
    const hit = pickAgar(e);
    hoverDish = hit && hit.inside ? hit : null;
    if (!toolDrag || !hit) return;
    toolDrag.b = hit;
    if (tool === "erase" && hit.inside) { world.erase(Math.floor(hit.gy), Math.floor(hit.gx), +$("brush").value); uploadWorld(); }
  });
  const endPtr = () => {
    if (toolDrag && tool === "cut") {
      const { a, b } = toolDrag;
      if (Math.hypot(b.gx - a.gx, b.gy - a.gy) > 2) { world.cut(a.gy, a.gx, b.gy, b.gx); uploadWorld(); }
    }
    orbitDrag = null;
    toolDrag = null;
    canvas.classList.remove("dragging");
  };
  canvas.addEventListener("pointerup", endPtr);
  canvas.addEventListener("pointercancel", endPtr);
  canvas.addEventListener("pointerleave", () => (hoverDish = null));
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    cam.tdist = Math.max(1.45, Math.min(4.8, cam.tdist * Math.exp(e.deltaY * 0.0012)));
  }, { passive: false });

  // --- Grafik & paneller ---
  function drawChart() {
    const W = chart.width, H = chart.height, hist = world.history;
    cctx.clearRect(0, 0, W, H);
    if (hist.length < 2) return;
    for (const [key, col] of [["n_org", color("--ink")], ["R_mean", color("--res")], ["pred_share", color("--wound")]]) {
      const max = Math.max(1e-6, ...hist.map((h) => h[key]));
      cctx.strokeStyle = col;
      cctx.lineWidth = 3;
      cctx.beginPath();
      hist.forEach((h, i) => {
        const px = (i / (hist.length - 1)) * (W - 4) + 2, py = H - 4 - (h[key] / max) * (H - 10);
        i ? cctx.lineTo(px, py) : cctx.moveTo(px, py);
      });
      cctx.stroke();
    }
  }

  function updatePanels() {
    const st = world.history.length ? world.history[world.history.length - 1] : world.stats();
    $("s-step").textContent = world.t;
    $("s-org").textContent = st.n_org;
    $("s-res").textContent = st.R_mean.toFixed(3);
    $("s-pred").textContent = st.pred_share.toFixed(3);
    if (world.extinct) $("tool-hint").textContent = "Nüfus tükendi. Tohum aracıyla yeni canlı ekin.";
    const o = world.orgs.get(followId), set = (id, v) => ($(id).textContent = v);
    if (!o) { for (const id of ["f-id", "f-parent", "f-gen", "f-age", "f-area", "f-speed", "f-pred"]) set(id, "–"); return; }
    set("f-id", o.alive ? o.id : `${o.id} (öldü, adım ${o.died})`);
    set("f-parent", o.parent < 0 ? "yok" : o.parent);
    set("f-gen", o.generation);
    set("f-age", (o.alive ? world.t : o.died) - o.born);
    set("f-area", o.area);
    set("f-speed", o.speed.toFixed(3));
    set("f-pred", o.eaten + o.uptake > 0 ? (o.eaten / (o.eaten + o.uptake)).toFixed(3) : "0");
  }

  function frame(now) {
    budget = Math.min(budget + (speed * (now - lastFrame)) / 1000, 2);
    lastFrame = now;
    let stepped = false;
    if (running && budget >= 1) {
      const n = Math.floor(budget);
      budget -= n;
      for (let i = 0; i < n; i++) world.step();
      stepsSec += n;
      stepped = true;
    }
    if (stepped) uploadWorld();
    render3D();
    if (now - lastStats > 300) {
      updatePanels();
      drawChart();
      lastStats = now;
    }
    if (now - fpsT > 1000) {
      $("s-fps").textContent = ((stepsSec * 1000) / (now - fpsT)).toFixed(1);
      stepsSec = 0;
      fpsT = now;
    }
    requestAnimationFrame(frame);
  }

  start(Math.max(0, states.findIndex((s) => s.name === "mu1")));
  requestAnimationFrame(frame);
})();
