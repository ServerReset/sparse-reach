'use strict';

/* ------------------------------------------------------------------ *
 *  Sparse Reach - design a sparse attention pattern, stack L layers,
 *  and watch multi-hop reachability grow.
 *
 *  Everything is bitsets over token indices: one Uint32Array row per
 *  query, so a layer of reachability is a handful of ORs per edge.
 * ------------------------------------------------------------------ */

const $ = (id) => document.getElementById(id);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => Math.round(a + (b - a) * t);

function popcount32(x) {
  x = x - ((x >> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
  return (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24;
}

/* deterministic pseudo-randomness so a pattern is reproducible */
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ------------------------------------------------------------------ *
 *  state
 * ------------------------------------------------------------------ */

const state = {
  N: 128,
  mode: 'bigbird',
  w: 4,
  s: 8,
  k: 4,
  g: 2,
  b: 4,
  L: 6,
  causal: true,
  selected: 127,
};

const MODES = ['local', 'strided', 'block', 'random', 'global', 'bigbird'];
const URL_KEYS = ['N', 'mode', 'w', 's', 'k', 'g', 'b', 'L'];

let current = null;   // { mask, avgEdges, layers, stats }
let hover = null;     // { i, j }
let animating = null; // requestAnimationFrame id

/* ------------------------------------------------------------------ *
 *  pattern
 * ------------------------------------------------------------------ */

function buildMask() {
  const { N, mode, w, s, k, g, b, causal } = state;
  const words = Math.ceil(N / 32);
  const mask = Array.from({ length: N }, () => new Uint32Array(words));
  const setBit = (i, j) => { mask[i][j >> 5] |= 1 << (j & 31); };

  for (let i = 0; i < N; i++) {
    setBit(i, i); // every token sees itself
    const hi = causal ? i : N - 1;
    const add = (j) => { if (j >= 0 && j <= hi) setBit(i, j); };
    const addRange = (a, z) => {
      for (let j = Math.max(0, a); j <= Math.min(hi, z); j++) setBit(i, j);
    };

    const globals = [];
    for (let t = 0; t < Math.min(g, N); t++) if (t <= hi) globals.push(t);

    const rng = mulberry32(0x9e3779b9 ^ (i * 2654435761));
    const randomEdges = () => {
      if (!k) return;
      const excl = new Set([i, ...globals]);
      const pool = [];
      for (let j = 0; j <= hi; j++) if (!excl.has(j)) pool.push(j);
      for (let t = 0; t < k && pool.length; t++) {
        const idx = Math.floor(rng() * pool.length);
        add(pool[idx]);
        pool[idx] = pool[pool.length - 1];
        pool.pop();
      }
    };

    switch (mode) {
      case 'local':
        addRange(i - w + 1, i);
        break;
      case 'strided':
        addRange(i - w + 1, i);
        for (let j = i % s; j <= hi; j += s) add(j);
        break;
      case 'block': {
        const start = Math.floor(i / b) * b;
        addRange(start, start + b - 1);
        break;
      }
      case 'random':
        randomEdges();
        break;
      case 'global':
        if (i < g) addRange(0, hi);
        globals.forEach(add);
        randomEdges();
        break;
      case 'bigbird':
        addRange(i - w + 1, i);
        for (let j = i % s; j <= hi; j += s) add(j);
        if (i < g) addRange(0, hi);
        globals.forEach(add);
        randomEdges();
        break;
    }
  }
  return mask;
}

function countEdges(mask, N) {
  let total = 0;
  for (let i = 0; i < N; i++) {
    for (let wi = 0; wi < mask[i].length; wi++) total += popcount32(mask[i][wi]);
  }
  return total / N; // average per query
}

/* ------------------------------------------------------------------ *
 *  multi-hop reachability
 *
 *  R0 = I
 *  R(l+1)[i] = R(l)[i] union over j in mask[i] of R(l)[j]
 *
 *  which is boolean matrix powering of (I | A): after L layers,
 *  R[i] holds every token whose information can reach query i.
 * ------------------------------------------------------------------ */

function reachStats(R, N) {
  let sum = 0, min = Infinity, max = 0;
  for (let i = 0; i < N; i++) {
    let c = 0;
    for (let w = 0; w < R[i].length; w++) c += popcount32(R[i][w]);
    sum += c;
    if (c < min) min = c;
    if (c > max) max = c;
  }
  return { avg: sum / N, min, max };
}

function computeReach(mask, N, L) {
  const words = Math.ceil(N / 32);
  let R = Array.from({ length: N }, (_, i) => {
    const row = new Uint32Array(words);
    row[i >> 5] |= 1 << (i & 31);
    return row;
  });
  const layers = [R];
  const stats = [reachStats(R, N)];

  for (let l = 0; l < L; l++) {
    const next = new Array(N);
    for (let i = 0; i < N; i++) {
      const row = new Uint32Array(R[i]); // identity is always in reach
      const m = mask[i];
      for (let wi = 0; wi < words; wi++) {
        let bits = m[wi];
        while (bits) {
          const low = bits & -bits;
          const j = wi * 32 + (31 - Math.clz32(low));
          const rj = R[j];
          for (let t = 0; t < words; t++) row[t] |= rj[t];
          bits ^= low;
        }
      }
      next[i] = row;
    }
    R = next;
    layers.push(R);
    stats.push(reachStats(R, N));
  }
  return { layers, stats };
}

/* ------------------------------------------------------------------ *
 *  drawing
 * ------------------------------------------------------------------ */

const SIZE = 512;
const maskCanvas = $('maskCanvas');
const reachCanvas = $('reachCanvas');
const maskCtx = maskCanvas.getContext('2d');
const reachCtx = reachCanvas.getContext('2d');
const maskBase = document.createElement('canvas');
const reachBase = document.createElement('canvas');
maskBase.width = maskBase.height = SIZE;
reachBase.width = reachBase.height = SIZE;

function maskColor(i, j, N) {
  const d = Math.abs(i - j) / Math.max(1, N - 1);
  if (d < 0.5) {
    const t = d / 0.5;
    return [lerp(126, 88, t), lerp(231, 196, t), lerp(199, 221, t)];
  }
  const t = (d - 0.5) / 0.5;
  return [lerp(88, 167, t), lerp(196, 139, t), lerp(221, 250, t)];
}

function renderMatrixBase(ctx, N, isOn, colorFn) {
  const img = ctx.createImageData(SIZE, SIZE);
  const data = img.data;
  for (let p = 0; p < SIZE * SIZE; p++) {
    data[p * 4] = 10;
    data[p * 4 + 1] = 13;
    data[p * 4 + 2] = 19;
    data[p * 4 + 3] = 255;
  }
  const cell = SIZE / N;
  for (let i = 0; i < N; i++) {
    const y0 = Math.round(i * cell);
    const y1 = Math.max(y0 + 1, Math.round((i + 1) * cell));
    for (let j = 0; j < N; j++) {
      if (!isOn(i, j)) continue;
      const [r, g, b] = colorFn(i, j);
      const x0 = Math.round(j * cell);
      const x1 = Math.max(x0 + 1, Math.round((j + 1) * cell));
      for (let y = y0; y < y1; y++) {
        let p = (y * SIZE + x0) * 4;
        for (let x = x0; x < x1; x++, p += 4) {
          data[p] = r;
          data[p + 1] = g;
          data[p + 2] = b;
        }
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}

function drawGrid(ctx, N) {
  const step = N >= 192 ? 32 : 16;
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  for (let g = step; g < N; g += step) {
    const p = Math.round(g * SIZE / N) + 0.5;
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, SIZE); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(SIZE, p); ctx.stroke();
  }
  ctx.restore();
}

function paintWithSelection(ctx, base) {
  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.drawImage(base, 0, 0);
  if (state.selected < 0) return;
  const cell = SIZE / state.N;
  const y = Math.floor(state.selected * cell);
  const h = Math.max(2, Math.round(cell));
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.55)';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, y + 0.5, SIZE - 1, h - 1);
  ctx.restore();
}

function paintMask() {
  paintWithSelection(maskCtx, maskBase);
  if (!hover) return;
  const cell = SIZE / state.N;
  maskCtx.save();
  maskCtx.strokeStyle = 'rgba(255,255,255,0.35)';
  maskCtx.lineWidth = 1;
  maskCtx.strokeRect(
    Math.floor(hover.j * cell) + 0.5,
    Math.floor(hover.i * cell) + 0.5,
    Math.max(1, Math.ceil(cell)),
    Math.max(1, Math.ceil(cell))
  );
  maskCtx.restore();
}

function paintReach() {
  paintWithSelection(reachCtx, reachBase);
}

function renderReach(layerIdx) {
  const idx = clamp(layerIdx, 0, current.layers.length - 1);
  const R = current.layers[idx];
  const N = state.N;
  renderMatrixBase(
    reachBase.getContext('2d'),
    N,
    (i, j) => ((R[i][j >> 5] >>> (j & 31)) & 1) === 1,
    (i, j) => (i === j ? [126, 231, 199] : [255, 184, 107])
  );
  drawGrid(reachBase.getContext('2d'), N);
}

/* ------------------------------------------------------------------ *
 *  chart + token strip
 * ------------------------------------------------------------------ */

function renderChart(highlightLayer = -1) {
  const canvas = $('chartCanvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 40, padR = 12, padT = 12, padB = 24;
  const N = state.N;
  const stats = current.stats;
  const L = stats.length - 1;

  ctx.font = '10px ui-monospace, monospace';
  ctx.lineWidth = 1;
  for (const frac of [0, 0.5, 1]) {
    const y = padT + (1 - frac) * (H - padT - padB);
    ctx.strokeStyle = 'rgba(255,255,255,0.07)';
    ctx.beginPath(); ctx.moveTo(padL, y + 0.5); ctx.lineTo(W - padR, y + 0.5); ctx.stroke();
    ctx.fillStyle = 'rgba(255,255,255,0.35)';
    ctx.fillText(Math.round(frac * 100) + '%', 6, y + 3);
  }

  const xAt = (l) => padL + (L === 0 ? 0 : (l / L) * (W - padL - padR));
  const yAt = (v) => padT + (1 - v / N) * (H - padT - padB);

  ctx.beginPath();
  ctx.moveTo(xAt(0), yAt(stats[0].avg));
  for (let l = 1; l <= L; l++) ctx.lineTo(xAt(l), yAt(stats[l].avg));
  ctx.lineTo(xAt(L), H - padB);
  ctx.lineTo(xAt(0), H - padB);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, padT, 0, H - padB);
  grad.addColorStop(0, 'rgba(255,184,107,0.22)');
  grad.addColorStop(1, 'rgba(255,184,107,0)');
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(xAt(0), yAt(stats[0].avg));
  for (let l = 1; l <= L; l++) ctx.lineTo(xAt(l), yAt(stats[l].avg));
  ctx.strokeStyle = '#ffb86b';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  for (let l = 0; l <= L; l++) {
    ctx.beginPath();
    ctx.arc(xAt(l), yAt(stats[l].avg), l === highlightLayer ? 4 : 2, 0, Math.PI * 2);
    ctx.fillStyle = l === highlightLayer ? '#fff' : '#ffb86b';
    ctx.fill();
  }

  ctx.fillStyle = 'rgba(255,255,255,0.35)';
  ctx.fillText('layer 0', padL, H - 6);
  ctx.fillText('layer ' + L, W - padR - 44, H - 6);
}

function renderStrip() {
  const canvas = $('stripCanvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const N = state.N;
  const R = current.layers[current.layers.length - 1];
  const sel = state.selected;
  ctx.clearRect(0, 0, W, H);
  const cell = W / N;
  for (let j = 0; j < N; j++) {
    const on = sel >= 0 && ((R[sel][j >> 5] >>> (j & 31)) & 1) === 1;
    ctx.fillStyle = j === sel ? '#7ee7c7' : on ? '#ffb86b' : '#1a2130';
    ctx.fillRect(j * cell, 0, Math.max(1, cell - (cell > 2 ? 1 : 0)), H);
  }
  if (sel < 0) return;
  let count = 0;
  for (let w = 0; w < R[sel].length; w++) count += popcount32(R[sel][w]);
  $('stripCaption').textContent =
    `token ${sel} sees ${count} of ${N} tokens after ${state.L} layers - click a row to follow another`;
}

/* ------------------------------------------------------------------ *
 *  stats
 * ------------------------------------------------------------------ */

function updateStats() {
  const N = state.N;
  const denseAvg = state.causal ? (N + 1) / 2 : N;
  const last = current.stats[current.stats.length - 1];
  $('statEdges').textContent = current.avgEdges.toFixed(1);
  $('statCost').textContent = (100 * current.avgEdges / denseAvg).toFixed(1) + '%';
  $('statReach').textContent = last.avg.toFixed(1);
  $('statReachPct').textContent = (100 * last.avg / N).toFixed(1) + '%';
  $('maskCaption').textContent = Math.round(current.avgEdges * N).toLocaleString('en-US') + ' edges';
}

/* ------------------------------------------------------------------ *
 *  animation over layers
 * ------------------------------------------------------------------ */

function cancelAnim() {
  if (animating) cancelAnimationFrame(animating);
  animating = null;
  $('play').textContent = 'play layers';
}

function playLayers() {
  if (animating) { cancelAnim(); rebuild(); return; }
  const btn = $('play');
  btn.textContent = 'stop';
  const L = state.L;
  const t0 = performance.now();
  const stepMs = Math.max(140, Math.min(380, 2600 / L));

  animating = requestAnimationFrame(function tick(t) {
    const layer = Math.min(L, Math.floor((t - t0) / stepMs));
    renderReach(layer);
    paintReach();
    renderChart(layer);
    $('reachLayerLabel').textContent = String(layer);
    if (layer >= L) {
      animating = null;
      btn.textContent = 'play layers';
      return;
    }
    animating = requestAnimationFrame(tick);
  });
}

/* ------------------------------------------------------------------ *
 *  URL state
 * ------------------------------------------------------------------ */

const num = (v, fallback) => {
  const n = parseInt(v, 10);
  return Number.isFinite(n) ? n : fallback;
};

function syncURL() {
  const p = new URLSearchParams();
  for (const key of URL_KEYS) p.set(key, state[key]);
  if (!state.causal) p.set('causal', '0');
  if (state.selected !== state.N - 1) p.set('sel', state.selected);
  window.history.replaceState(null, '', '#' + p.toString());
}

const DEFAULTS = { N: 128, mode: 'bigbird', w: 4, s: 8, k: 4, g: 2, b: 4, L: 6, causal: true };

function loadURL() {
  Object.assign(state, DEFAULTS);
  state.selected = state.N - 1;
  if (!location.hash) return;
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.has('N')) state.N = clamp(Math.round(num(p.get('N'), 128) / 32) * 32, 32, 256);
  const m = p.get('mode');
  if (m && MODES.includes(m)) state.mode = m;
  if (p.has('w')) state.w = clamp(num(p.get('w'), 4), 1, 16);
  if (p.has('s')) state.s = clamp(num(p.get('s'), 8), 2, 32);
  if (p.has('k')) state.k = clamp(num(p.get('k'), 4), 0, 16);
  if (p.has('g')) state.g = clamp(num(p.get('g'), 2), 0, 8);
  if (p.has('b')) state.b = clamp(num(p.get('b'), 4), 2, 16);
  if (p.has('L')) state.L = clamp(num(p.get('L'), 6), 1, 12);
  if (p.get('causal') === '0') state.causal = false;
  state.selected = p.has('sel')
    ? clamp(num(p.get('sel'), state.N - 1), 0, state.N - 1)
    : state.N - 1;
}

/* ------------------------------------------------------------------ *
 *  rebuild
 * ------------------------------------------------------------------ */

function rebuild() {
  cancelAnim();
  hover = null;

  const N = state.N;
  const mask = buildMask();
  const avgEdges = countEdges(mask, N);
  const { layers, stats } = computeReach(mask, N, state.L);
  current = { mask, avgEdges, layers, stats };

  renderMatrixBase(
    maskBase.getContext('2d'),
    N,
    (i, j) => ((mask[i][j >> 5] >>> (j & 31)) & 1) === 1,
    (i, j) => maskColor(i, j, N)
  );
  drawGrid(maskBase.getContext('2d'), N);

  renderReach(state.L);
  paintMask();
  paintReach();
  renderChart();
  renderStrip();
  updateStats();
  syncURL();
  $('reachLayerLabel').textContent = String(state.L);
}

/* ------------------------------------------------------------------ *
 *  controls
 * ------------------------------------------------------------------ */

function bindRange(id, key) {
  const el = $(id);
  const out = $(id + 'Val');
  el.value = state[key];
  out.textContent = el.value;
  el.addEventListener('input', () => {
    state[key] = +el.value;
    out.textContent = el.value;
    if (key === 'N') state.selected = clamp(state.selected, 0, state.N - 1);
    rebuild();
  });
}

function syncControlsToState() {
  for (const key of ['N', 'w', 's', 'k', 'g', 'b', 'L']) {
    $(key).value = state[key];
    $(key + 'Val').textContent = String(state[key]);
  }
  $('mode').value = state.mode;
  $('causal').checked = state.causal;
}

function updateControlVisibility() {
  const rows = {
    'row-w': ['local', 'strided', 'bigbird'],
    'row-s': ['strided', 'bigbird'],
    'row-k': ['random', 'global', 'bigbird'],
    'row-g': ['global', 'bigbird'],
    'row-b': ['block'],
  };
  for (const [id, modes] of Object.entries(rows)) {
    $(id).hidden = !modes.includes(state.mode);
  }
}

function canvasCell(canvas, ev) {
  const rect = canvas.getBoundingClientRect();
  const x = (ev.clientX - rect.left) * canvas.width / rect.width;
  const y = (ev.clientY - rect.top) * canvas.height / rect.height;
  const N = state.N;
  return {
    i: clamp(Math.floor(y * N / canvas.height), 0, N - 1),
    j: clamp(Math.floor(x * N / canvas.width), 0, N - 1),
  };
}

function selectToken(i) {
  state.selected = i;
  paintMask();
  paintReach();
  renderStrip();
  syncURL();
}

/* ------------------------------------------------------------------ *
 *  init
 * ------------------------------------------------------------------ */

function init() {
  loadURL();
  syncControlsToState();

  bindRange('N', 'N');
  bindRange('w', 'w');
  bindRange('s', 's');
  bindRange('k', 'k');
  bindRange('g', 'g');
  bindRange('b', 'b');
  bindRange('L', 'L');

  const modeEl = $('mode');
  modeEl.value = state.mode;
  modeEl.addEventListener('change', () => {
    state.mode = modeEl.value;
    updateControlVisibility();
    rebuild();
  });

  $('causal').addEventListener('change', (ev) => {
    state.causal = ev.target.checked;
    rebuild();
  });

  $('play').addEventListener('click', playLayers);

  maskCanvas.addEventListener('mousemove', (ev) => {
    hover = canvasCell(maskCanvas, ev);
    paintMask();
  });
  maskCanvas.addEventListener('mouseleave', () => {
    hover = null;
    paintMask();
  });
  maskCanvas.addEventListener('click', (ev) => selectToken(canvasCell(maskCanvas, ev).i));
  reachCanvas.addEventListener('click', (ev) => selectToken(canvasCell(reachCanvas, ev).i));

  updateControlVisibility();
  rebuild();

  window.addEventListener('hashchange', () => {
    loadURL();
    syncControlsToState();
    updateControlVisibility();
    rebuild();
  });
}

init();
