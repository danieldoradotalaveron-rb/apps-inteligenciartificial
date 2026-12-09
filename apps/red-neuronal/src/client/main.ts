// Laboratorio a pantalla completa.
import { DATASETS, DATASET_NAMES, DOMAIN, FEATURES, FEATURE_LABELS, generate } from '../core/data.ts';
import type { DatasetId, FeatureId, Point } from '../core/data.ts';
import { ACTIVATIONS } from '../core/nn.ts';
import type { Activation, Regularization } from '../core/nn.ts';
import { BATCHES, DEFAULT_CONFIG, LEARNING_RATES, MAX_LAYERS, MAX_NEURONS, REG_RATES, Trainer } from '../core/lab.ts';
import type { LabConfig } from '../core/lab.ts';
import { MAX_EPOCHS, applyChallenge, challengeFor, hiddenCount } from '../core/challenge.ts';
import type { Challenge } from '../core/challenge.ts';
import { Fields } from './field.ts';
import { C, FONT, LUT_FIELD, LUT_FOCUS, LUT_NODE, contour, fmt, glyphRing, paintGrid, setupCanvas } from './theme.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const G = 56;

// ───────────────────────── estado

let trainer = new Trainer(DEFAULT_CONFIG);
let cfg: LabConfig = trainer.config;
const fields = new Fields(G);
let playing = false;
const SPEEDS = [0.5, 1, 4];
const SPEED_LABELS = ['×½', '×1', '×4'];
let speedIdx = 1;
let stepAcc = 0;
let focus: { l: number; j: number } | null = null;
let drawClass: 0 | 1 = 1;
let customPoints: Point[] = [];
let showTest = false;
let dirty = true; // hay que recalcular los mapas
let lastStepAt = 0; // para la vibración de las conexiones
let savedConfig: LabConfig | null = null;

interface ChallengeState {
  ch: Challenge;
  date: string;
  active: boolean;
  hit: number | null;
  hitConfig: LabConfig | null;
  sent: boolean;
}
const chState: ChallengeState = { ...challengeFor(new Date()), ch: challengeFor(new Date()).challenge, active: false, hit: null, hitConfig: null, sent: false };

// Energía de cada conexión (para que vibren al entrenar) y fase propia.
let edgeEnergy: Float32Array[] = [];
let edgePhase: Float32Array[] = [];

// Anillos que se expanden al pasar el listón del reto.
const bursts: { t0: number }[] = [];

const newSeed = () => (Math.random() * 2 ** 32) >>> 0;

function rebuild(keepSeed = false): void {
  if (!keepSeed) cfg = { ...cfg, seed: newSeed() };
  trainer.config = cfg;
  if (cfg.dataset === 'dibujo') trainer.setData(customPoints);
  else trainer.reset();
  afterReset();
}
function regenerate(): void {
  trainer.config = cfg;
  trainer.setData(cfg.dataset === 'dibujo' ? customPoints : undefined);
  afterReset();
}
function afterReset(): void {
  const net = trainer.net;
  edgeEnergy = net.W.map((w) => new Float32Array(w.length));
  edgePhase = net.W.map((w) => Float32Array.from({ length: w.length }, () => Math.random() * Math.PI * 2));
  if (focus && (focus.l >= net.sizes.length || focus.j >= net.sizes[focus.l])) focus = null;
  fields.compute(net, cfg.features, true);
  chState.hit = null;
  chState.hitConfig = null;
  chState.sent = false;
  dirty = false;
  layoutNet();
  syncUi();
  updateReadout();
  renderChallengeStatus();
}

/** Un cambio de ajuste. En el reto, cualquier cambio empieza un intento nuevo. */
function changed(kind: 'live' | 'net' | 'data'): void {
  if (kind === 'data') regenerate();
  else if (kind === 'net' || chState.active) rebuild();
  else {
    trainer.config = cfg;
    syncUi();
  }
}

// ───────────────────────── entrenamiento

function stepOnce(): void {
  trainer.step();
  const net = trainer.net;
  for (let l = 0; l < net.dW.length; l++) {
    const d = net.dW[l];
    const e = edgeEnergy[l];
    for (let k = 0; k < d.length; k++) {
      const v = Math.min(1, Math.sqrt(Math.abs(d[k])) * 6);
      e[k] = Math.max(e[k] * 0.9, v);
    }
  }
  lastStepAt = performance.now();
  dirty = true;
  if (net.broken()) {
    setPlaying(false);
    toast('La red se ha desbocado: la tasa de aprendizaje es demasiado alta. Bájala y reinicia.');
    return;
  }
  if (chState.active && chState.hit === null) {
    if (trainer.lossTest < chState.ch.target) {
      chState.hit = trainer.epoch;
      chState.hitConfig = { ...cfg, features: [...cfg.features], hidden: [...cfg.hidden] };
      setPlaying(false);
      bursts.push({ t0: performance.now() });
      renderChallengeStatus();
    } else if (trainer.epoch >= MAX_EPOCHS) {
      setPlaying(false);
      renderChallengeStatus(`${MAX_EPOCHS} épocas sin pasar el listón. Cambia la red o reinicia para probar otros pesos iniciales.`);
    }
  }
}

function setPlaying(on: boolean): void {
  if (on && trainer.train.length === 0) {
    toast('Pon algunos puntos de los dos colores antes de entrenar.');
    on = false;
  }
  if (on && chState.active && (chState.hit !== null || trainer.epoch >= MAX_EPOCHS)) {
    rebuild();
  }
  playing = on;
  $('btnPlay').classList.toggle('on', on);
  $('btnPlay').setAttribute('aria-label', on ? 'Pausa' : 'Entrenar');
}

// ───────────────────────── lienzos

const fieldCv = $<HTMLCanvasElement>('field');
const netCv = $<HTMLCanvasElement>('net');
const lossCv = $<HTMLCanvasElement>('loss');
const playCv = $<HTMLCanvasElement>('playRing');
const pipCv = $<HTMLCanvasElement>('pipCanvas');
let fctx: CanvasRenderingContext2D;
let nctx: CanvasRenderingContext2D;
let lctx: CanvasRenderingContext2D;
let pctx: CanvasRenderingContext2D;
let pipCtx: CanvasRenderingContext2D;
let fieldSize = 300;
let netW = 300;
let netH = 280;
let lossW = 300;
const LOSS_H = 78;
const scratch = document.createElement('canvas');
scratch.width = G;
scratch.height = G;
const sctx = scratch.getContext('2d')!;
const scratchImg = sctx.createImageData(G, G);
const contourBuf: number[] = [];
const tmpGrid = new Float32Array(G * G);

// Márgenes del mapa (reglas a la izquierda y abajo).
const FM = { l: 28, r: 10, t: 10, b: 26 };

function layout(): void {
  const w = Math.min(Math.min(document.getElementById('lab')!.clientWidth, document.documentElement.clientWidth) - 32, 528);
  fieldSize = Math.max(240, w);
  fctx = setupCanvas(fieldCv, fieldSize, fieldSize);
  lossW = w;
  lctx = setupCanvas(lossCv, lossW, LOSS_H);
  pctx = setupCanvas(playCv, 84, 84);
  pipCtx = setupCanvas(pipCv, 92, 92);
  netW = w;
  layoutNet();
}

// Geometría de la red
interface NodePos {
  x: number;
  y: number;
  r: number;
}
let cols: NodePos[][] = []; // cols[0]: las 7 entradas posibles; luego capas ocultas; luego salida
let ROW = 34;

function layoutNet(): void {
  const hidden = cfg.hidden;
  const rows = Math.max(FEATURES.length, ...hidden, 1);
  ROW = netW < 360 ? 31 : 34;
  netH = rows * ROW + 18;
  nctx = setupCanvas(netCv, netW, netH);
  const left = 66;
  const right = 24;
  const ncols = hidden.length + 2;
  const span = (netW - left - right) / (ncols - 1);
  const r = Math.max(9, Math.min(13, span * 0.28));
  cols = [];
  const colY = (n: number, k: number) => netH / 2 + (k - (n - 1) / 2) * ROW;
  cols.push(FEATURES.map((_, k) => ({ x: left, y: colY(FEATURES.length, k), r: r - 1 })));
  hidden.forEach((n, i) => cols.push(Array.from({ length: n }, (_, k) => ({ x: left + span * (i + 1), y: colY(n, k), r }))));
  cols.push([{ x: left + span * (ncols - 1), y: netH / 2, r: r + 3 }]);
  // Botones + y − encima de cada capa oculta.
  const cc = $('colCtrls');
  cc.innerHTML = '';
  hidden.forEach((n, i) => {
    const d = document.createElement('div');
    d.className = 'cc';
    d.style.left = `${left + span * (i + 1)}px`;
    d.innerHTML = `<button data-l="${i}" data-d="1" aria-label="Más neuronas en la capa ${i + 1}" ${n >= MAX_NEURONS ? 'disabled' : ''}>+</button><button data-l="${i}" data-d="-1" aria-label="Menos neuronas en la capa ${i + 1}" ${n <= 1 ? 'disabled' : ''}>−</button>`;
    cc.appendChild(d);
  });
}

/** Posición en la red de una neurona (capa l de la red, índice j) en el dibujo. */
function nodeAt(l: number, j: number): NodePos {
  if (l === 0) return cols[0][FEATURES.indexOf(cfg.features[j])];
  return cols[l][j];
}

function drawGridInto(ctx: CanvasRenderingContext2D, grid: Float32Array, lut: Uint8ClampedArray, x: number, y: number, w: number, h: number): void {
  paintGrid(scratchImg, grid, lut);
  sctx.putImageData(scratchImg, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(scratch, x, y, w, h);
}

function focusGrid(): { grid: Float32Array; level: number } {
  const L = trainer.net.sizes.length;
  const f = focus ?? { l: L - 1, j: 0 };
  const grid = fields.shown[f.l]?.[f.j] ?? fields.shown[L - 1][0];
  // Donde «se enciende» una ReLU (o cruza el cero una tanh) se dibuja la línea.
  const level = f.l > 0 && f.l < L - 1 && (cfg.activation === 'relu') ? 0.02 : 0;
  return { grid, level };
}

function drawField(now: number): void {
  const ctx = fctx;
  const S = fieldSize;
  const P = S - FM.l - FM.r;
  const x0 = FM.l;
  const y0 = FM.t;
  ctx.clearRect(0, 0, S, S);
  const { grid, level } = focusGrid();
  drawGridInto(ctx, grid, focus && focus.l < trainer.net.sizes.length - 1 ? LUT_FOCUS : LUT_FIELD, x0, y0, P, P);

  // Ejes por el origen.
  ctx.save();
  ctx.strokeStyle = 'rgba(236,235,227,0.10)';
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 4]);
  ctx.beginPath();
  ctx.moveTo(x0 + P / 2, y0);
  ctx.lineTo(x0 + P / 2, y0 + P);
  ctx.moveTo(x0, y0 + P / 2);
  ctx.lineTo(x0 + P, y0 + P / 2);
  ctx.stroke();
  ctx.restore();

  const cs = P / G;
  // Curvas de nivel tenues a cada lado, como un mapa topográfico de la confianza.
  ctx.save();
  ctx.lineWidth = 0.7;
  for (const lv of [-0.85, -0.55, 0.55, 0.85]) {
    for (let k = 0; k < grid.length; k++) tmpGrid[k] = grid[k] - lv;
    contour(tmpGrid, G, contourBuf);
    ctx.strokeStyle = lv > 0 ? 'rgba(166,217,228,0.20)' : 'rgba(236,191,124,0.18)';
    ctx.beginPath();
    for (let i = 0; i < contourBuf.length; i += 4) {
      ctx.moveTo(x0 + (contourBuf[i] + 0.5) * cs, y0 + (contourBuf[i + 1] + 0.5) * cs);
      ctx.lineTo(x0 + (contourBuf[i + 2] + 0.5) * cs, y0 + (contourBuf[i + 3] + 0.5) * cs);
    }
    ctx.stroke();
  }
  ctx.restore();
  // Frontera.
  for (let k = 0; k < grid.length; k++) tmpGrid[k] = grid[k] - level;
  contour(tmpGrid, G, contourBuf);
  ctx.save();
  ctx.strokeStyle = 'rgba(236,235,227,0.92)';
  ctx.lineWidth = 1.15;
  ctx.lineCap = 'round';
  ctx.beginPath();
  for (let i = 0; i < contourBuf.length; i += 4) {
    ctx.moveTo(x0 + (contourBuf[i] + 0.5) * cs, y0 + (contourBuf[i + 1] + 0.5) * cs);
    ctx.lineTo(x0 + (contourBuf[i + 2] + 0.5) * cs, y0 + (contourBuf[i + 3] + 0.5) * cs);
  }
  ctx.stroke();
  ctx.restore();

  // Puntos.
  const toX = (v: number) => x0 + ((v + DOMAIN) / (2 * DOMAIN)) * P;
  const toY = (v: number) => y0 + ((DOMAIN - v) / (2 * DOMAIN)) * P;
  const pr = P > 380 ? 3 : 2.6;
  ctx.lineWidth = 1;
  for (const p of trainer.trainPts) {
    ctx.beginPath();
    ctx.arc(toX(p.x), toY(p.y), pr, 0, Math.PI * 2);
    ctx.fillStyle = p.c === 1 ? C.cyanPt : C.amberPt;
    ctx.fill();
    ctx.strokeStyle = 'rgba(0,0,0,0.85)';
    ctx.stroke();
  }
  if (showTest) {
    ctx.lineWidth = 1.2;
    for (const p of trainer.testPts) {
      ctx.beginPath();
      ctx.arc(toX(p.x), toY(p.y), pr + 0.6, 0, Math.PI * 2);
      ctx.strokeStyle = p.c === 1 ? C.cyanPt : C.amberPt;
      ctx.stroke();
    }
  }

  // Reglas: marcas por unidad, mayores cada 3.
  ctx.save();
  ctx.strokeStyle = C.faint;
  ctx.fillStyle = C.dim;
  ctx.lineWidth = 1;
  ctx.font = `400 9.5px ${FONT}`;
  ctx.beginPath();
  for (let v = -DOMAIN; v <= DOMAIN; v++) {
    const major = v % 3 === 0;
    const len = major ? 6 : 3;
    const px = Math.round(toX(v)) + 0.5;
    const py = Math.round(toY(v)) + 0.5;
    ctx.moveTo(px, y0 + P + 4);
    ctx.lineTo(px, y0 + P + 4 + len);
    ctx.moveTo(x0 - 4, py);
    ctx.lineTo(x0 - 4 - len, py);
    // Marcas finas por dentro arriba y a la derecha, como papel milimetrado.
    ctx.moveTo(px, y0);
    ctx.lineTo(px, y0 + (major ? 3 : 1.5));
    ctx.moveTo(x0 + P, py);
    ctx.lineTo(x0 + P - (major ? 3 : 1.5), py);
  }
  ctx.stroke();
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const v of [-6, -3, 0, 3]) ctx.fillText(v < 0 ? `−${-v}` : `${v}`, toX(v), y0 + P + 12);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const v of [-3, 0, 3]) ctx.fillText(v < 0 ? `−${-v}` : `${v}`, x0 - 12, toY(v));
  // Los nombres de los ejes ocupan el sitio del 6.
  ctx.fillStyle = C.ink;
  ctx.fillText('x₂', x0 - 12, toY(6));
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText('x₁', toX(6), y0 + P + 12);
  // Cruces de registro en las esquinas, fuera del mapa.
  ctx.strokeStyle = C.dim;
  ctx.beginPath();
  for (const [cx, cy] of [
    [x0 - 4, y0 - 4],
    [x0 + P + 4, y0 - 4],
    [x0 - 4, y0 + P + 4],
    [x0 + P + 4, y0 + P + 4],
  ]) {
    ctx.moveTo(cx - 3, cy);
    ctx.lineTo(cx + 3, cy);
    ctx.moveTo(cx, cy - 3);
    ctx.lineTo(cx, cy + 3);
  }
  ctx.stroke();
  ctx.restore();

  // Acierto, abajo a la derecha dentro del mapa.
  const acc = trainer.test.length ? trainer.net.accuracy(trainer.test) : trainer.net.accuracy(trainer.train);
  if (trainer.train.length) {
    ctx.save();
    ctx.font = `400 10.5px ${FONT}`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    const txt = `acierto ${Math.round(acc * 100)} %`;
    const tw = ctx.measureText(txt).width;
    ctx.fillStyle = 'rgba(0,0,0,0.62)';
    ctx.fillRect(x0 + P - tw - 14, y0 + P - 22, tw + 10, 16);
    ctx.fillStyle = C.ink;
    ctx.fillText(txt, x0 + P - 9, y0 + P - 8);
    ctx.restore();
  } else if (cfg.dataset === 'dibujo') {
    ctx.save();
    ctx.font = `400 12px ${FONT}`;
    ctx.textAlign = 'center';
    ctx.fillStyle = C.dim;
    ctx.fillText('toca aquí para poner puntos', x0 + P / 2, y0 + P / 2 - 24);
    ctx.restore();
  }

  // Anillos del reto conseguido.
  for (let i = bursts.length - 1; i >= 0; i--) {
    const t = (now - bursts[i].t0) / 1400;
    if (t > 1) {
      bursts.splice(i, 1);
      continue;
    }
    const e = 1 - Math.pow(1 - t, 3);
    ctx.save();
    ctx.globalAlpha = 1 - t;
    glyphRing(ctx, x0 + P / 2, y0 + P / 2, 20 + e * P * 0.42, 48, e * 0.8, C.cyan, 0.12);
    glyphRing(ctx, x0 + P / 2, y0 + P / 2, 10 + e * P * 0.25, 24, -e * 1.2, C.ink, 0.2);
    ctx.restore();
  }
}

function drawNet(now: number): void {
  const ctx = nctx;
  const net = trainer.net;
  ctx.clearRect(0, 0, netW, netH);
  const t = now / 1000;
  const sinceStep = (now - lastStepAt) / 1000;
  const calm = Math.max(0, 1 - sinceStep * 1.5); // la vibración se apaga sola al parar
  const waveX = playing ? ((t * 0.9) % 1.4) * netW * 1.1 - netW * 0.1 : -1e9;

  // Conexiones.
  ctx.lineCap = 'round';
  for (let l = 0; l < net.W.length; l++) {
    const nIn = net.sizes[l];
    const nOut = net.sizes[l + 1];
    const w = net.W[l];
    const en = edgeEnergy[l];
    const ph = edgePhase[l];
    for (let j = 0; j < nOut; j++) {
      const b = nodeAt(l + 1, j);
      for (let i = 0; i < nIn; i++) {
        const a = nodeAt(l, i);
        const k = j * nIn + i;
        const v = w[k];
        const av = Math.abs(v);
        if (av < 1e-4) continue;
        const x1 = a.x + a.r;
        const x2 = b.x - b.r;
        const dx = x2 - x1;
        const amp = en[k] * calm * 2.4;
        const off = amp * Math.sin(t * 11 + ph[k]);
        const mx = (x1 + x2) / 2;
        const wave = Math.exp(-(((mx - waveX) / 40) ** 2)) * 0.35;
        const base = 0.18 + 0.62 * Math.min(1, av / 1.8);
        ctx.strokeStyle = v > 0 ? C.cyan : C.amber;
        ctx.globalAlpha = Math.min(1, base + wave);
        ctx.lineWidth = 0.5 + Math.min(3.2, av * 1.25);
        ctx.beginPath();
        ctx.moveTo(x1, a.y);
        ctx.bezierCurveTo(x1 + dx * 0.45, a.y + off, x2 - dx * 0.45, b.y - off, x2, b.y);
        ctx.stroke();
      }
    }
  }
  ctx.globalAlpha = 1;

  // Neuronas.
  const L = net.sizes.length;
  ctx.font = `400 11px ${FONT}`;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  FEATURES.forEach((f, k) => {
    const p = cols[0][k];
    const idx = cfg.features.indexOf(f);
    const on = idx >= 0;
    const allowed = !chState.active || chState.ch.features.includes(f);
    ctx.fillStyle = on ? C.ink : allowed ? C.dim : 'rgba(236,235,227,0.15)';
    ctx.fillText(FEATURE_LABELS[f], p.x - p.r - 8, p.y);
    if (on) drawNode(ctx, p, fields.shown[0][idx], LUT_NODE, focus?.l === 0 && focus.j === idx, now, false);
    else {
      ctx.save();
      ctx.setLineDash([2, 3]);
      ctx.strokeStyle = allowed ? C.faint : C.hair;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  });
  for (let l = 1; l < L; l++) {
    for (let j = 0; j < net.sizes[l]; j++) {
      const out = l === L - 1;
      drawNode(ctx, nodeAt(l, j), fields.shown[l][j], out ? LUT_FIELD : LUT_NODE, (focus === null && out) || (focus?.l === l && focus.j === j), now, out);
    }
  }
  // Rótulo de la salida.
  const o = cols[cols.length - 1][0];
  ctx.textAlign = 'center';
  ctx.fillStyle = C.dim;
  ctx.font = `400 10px ${FONT}`;
  ctx.fillText('salida', o.x, o.y + o.r + 18);
}

function drawNode(ctx: CanvasRenderingContext2D, p: NodePos, grid: Float32Array | undefined, lut: Uint8ClampedArray, selected: boolean, now: number, out: boolean): void {
  if (grid) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
    ctx.clip();
    drawGridInto(ctx, grid, lut, p.x - p.r, p.y - p.r, p.r * 2, p.r * 2);
    ctx.restore();
  }
  ctx.lineWidth = 0.9;
  ctx.strokeStyle = selected ? C.cyan : 'rgba(236,235,227,0.55)';
  ctx.beginPath();
  ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
  ctx.stroke();
  if (out || selected) {
    const spin = playing ? now / 2600 : 0;
    glyphRing(ctx, p.x, p.y, p.r + 3, out ? 24 : 16, spin, selected ? C.cyan : C.faint, 0.28);
  }
}

function drawLoss(): void {
  const ctx = lctx;
  const W = lossW;
  const H = LOSS_H;
  ctx.clearRect(0, 0, W, H);
  const h = trainer.history;
  const right = 44;
  const pw = W - right;
  const top = 6;
  const ph = H - 18;
  const lo = Math.log10(0.005);
  const hi = Math.log10(1.2);
  const yOf = (v: number) => top + ((hi - Math.log10(Math.max(0.005, Math.min(1.2, v)))) / (hi - lo)) * ph;
  ctx.font = `400 9.5px ${FONT}`;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.lineWidth = 1;
  for (const [v, label] of [
    [1, '1'],
    [0.1, '0,1'],
    [0.01, '0,01'],
  ] as const) {
    const y = Math.round(yOf(v)) + 0.5;
    ctx.strokeStyle = C.hair;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(pw, y);
    ctx.stroke();
    ctx.fillStyle = C.dim;
    ctx.fillText(label, pw + 8, y);
  }
  // Escala de épocas.
  const n = Math.max(100, h.length);
  const first = trainer.epoch - h.length;
  ctx.strokeStyle = C.faint;
  ctx.beginPath();
  const stepE = n > 400 ? 100 : 50;
  for (let e = Math.ceil(Math.max(0, first) / stepE) * stepE; e <= first + n; e += stepE) {
    const x = Math.round(((e - first) / n) * pw) + 0.5;
    ctx.moveTo(x, H - 10);
    ctx.lineTo(x, H - (e % (stepE * 2) === 0 ? 4 : 7));
  }
  ctx.moveTo(0, H - 10.5);
  ctx.lineTo(pw, H - 10.5);
  ctx.stroke();
  if (chState.active) {
    const y = yOf(chState.ch.target);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(120,184,199,0.6)';
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(pw, y);
    ctx.stroke();
    ctx.restore();
  }
  const line = (key: 'train' | 'test', color: string, w: number) => {
    if (h.length < 2) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = w;
    ctx.beginPath();
    for (let i = 0; i < h.length; i++) {
      const x = (i / n) * pw;
      const y = yOf(h[i][key]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    const lx = ((h.length - 1) / n) * pw;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(lx, yOf(h[h.length - 1][key]), 2, 0, Math.PI * 2);
    ctx.fill();
  };
  line('train', C.ink, 1);
  line('test', C.cyan, 1.3);
  if (h.length < 2) {
    ctx.fillStyle = C.dim;
    ctx.textAlign = 'center';
    ctx.fillText('aquí verás bajar la pérdida', pw / 2, H / 2 - 6);
  }
}

function drawPlay(now: number): void {
  const ctx = pctx;
  ctx.clearRect(0, 0, 84, 84);
  const spin = playing ? now / 3000 : 0;
  ctx.save();
  ctx.strokeStyle = playing ? C.cyan : C.ink;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(42, 42, 30, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
  ctx.save();
  ctx.translate(42, 42);
  ctx.rotate(spin);
  ctx.strokeStyle = playing ? 'rgba(120,184,199,0.7)' : C.faint;
  ctx.beginPath();
  for (let i = 0; i < 60; i++) {
    const a = (i / 60) * Math.PI * 2;
    const l = i % 5 === 0 ? 6 : 3;
    ctx.moveTo(Math.cos(a) * 34, Math.sin(a) * 34);
    ctx.lineTo(Math.cos(a) * (34 + l), Math.sin(a) * (34 + l));
  }
  ctx.stroke();
  ctx.restore();
  // Arco de progreso: cada vuelta son 100 épocas.
  const frac = (trainer.epoch % 100) / 100;
  if (trainer.epoch > 0) {
    ctx.strokeStyle = C.ink;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(42, 42, 26, -Math.PI / 2, -Math.PI / 2 + frac * Math.PI * 2);
    ctx.stroke();
  }
}

function drawPip(): void {
  const ctx = pipCtx;
  ctx.clearRect(0, 0, 92, 92);
  ctx.save();
  ctx.beginPath();
  ctx.arc(46, 46, 46, 0, Math.PI * 2);
  ctx.clip();
  const L = trainer.net.sizes.length;
  drawGridInto(ctx, fields.shown[L - 1][0], LUT_FIELD, 0, 0, 92, 92);
  contour(fields.shown[L - 1][0], G, contourBuf);
  const cs = 92 / G;
  ctx.strokeStyle = 'rgba(236,235,227,0.9)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i < contourBuf.length; i += 4) {
    ctx.moveTo((contourBuf[i] + 0.5) * cs, (contourBuf[i + 1] + 0.5) * cs);
    ctx.lineTo((contourBuf[i + 2] + 0.5) * cs, (contourBuf[i + 3] + 0.5) * cs);
  }
  ctx.stroke();
  ctx.restore();
  $('pipEpoch').textContent = `época ${trainer.epoch}`;
}

// ───────────────────────── lectura y controles

const epochEl = $('epoch');
const lossTrainEl = $('lossTrain');
const lossTestEl = $('lossTest');
function updateReadout(): void {
  const e = String(trainer.epoch).padStart(6, '0');
  epochEl.textContent = `${e.slice(0, 3)} ${e.slice(3)}`;
  lossTrainEl.textContent = trainer.train.length ? fmt(trainer.lossTrain) : '—';
  lossTestEl.textContent = trainer.test.length ? fmt(trainer.lossTest) : '—';
}

const fmtNum = (v: number) => String(v).replace('.', ',');

function syncUi(): void {
  document.body.classList.toggle('challenge', chState.active);
  $('layerCount').textContent = String(cfg.hidden.length);
  $<HTMLButtonElement>('layerMinus').disabled = cfg.hidden.length === 0;
  $<HTMLButtonElement>('layerPlus').disabled = cfg.hidden.length >= MAX_LAYERS;
  const n = hiddenCount(cfg);
  $('netSummary').textContent = `${n} ${n === 1 ? 'neurona' : 'neuronas'}`;
  document.querySelectorAll<HTMLButtonElement>('.ds').forEach((b) => b.classList.toggle('on', b.dataset.id === cfg.dataset));
  document.querySelectorAll<HTMLButtonElement>('#features .chip').forEach((b) => {
    const f = b.dataset.f as FeatureId;
    b.classList.toggle('on', cfg.features.includes(f));
    b.setAttribute('aria-pressed', String(cfg.features.includes(f)));
    b.disabled = chState.active && !chState.ch.features.includes(f);
  });
  document.querySelectorAll<HTMLButtonElement>('#activation button').forEach((b) => b.classList.toggle('on', b.dataset.v === cfg.activation));
  document.querySelectorAll<HTMLButtonElement>('#reg button').forEach((b) => b.classList.toggle('on', b.dataset.v === cfg.reg));
  for (const st of document.querySelectorAll<HTMLElement>('.stepper')) {
    const key = st.dataset.key as 'lr' | 'batch' | 'regRate';
    st.querySelector('b')!.textContent = fmtNum(cfg[key]);
    const list = key === 'lr' ? LEARNING_RATES : key === 'batch' ? BATCHES : REG_RATES;
    const i = list.indexOf(cfg[key]);
    const [minus, plus] = st.querySelectorAll('button');
    minus.disabled = i <= 0 || (key === 'regRate' && cfg.reg === 'none');
    plus.disabled = i >= list.length - 1 || (key === 'regRate' && cfg.reg === 'none');
    st.classList.toggle('off', key === 'regRate' && cfg.reg === 'none');
  }
  $<HTMLInputElement>('noise').value = String(Math.round(cfg.noise * 100));
  $('noiseVal').textContent = `${Math.round(cfg.noise * 100)} %`;
  $<HTMLInputElement>('ratio').value = String(Math.round(cfg.ratio * 100));
  $('ratioVal').textContent = `${Math.round(cfg.ratio * 100)} %`;
  $('drawBar').hidden = cfg.dataset !== 'dibujo';
  document.querySelectorAll<HTMLButtonElement>('.dot-pick').forEach((b) => b.classList.toggle('on', Number(b.dataset.class) === drawClass));
  const L = trainer.net.sizes.length;
  if (focus && focus.l < L - 1) {
    $('focusChip').hidden = false;
    $('focusLabel').textContent = focus.l === 0 ? `entrada ${FEATURE_LABELS[cfg.features[focus.j]]}` : `capa ${focus.l} · neurona ${focus.j + 1}`;
  } else $('focusChip').hidden = true;
  $('speedLabel').textContent = SPEED_LABELS[speedIdx];
  $('retoStart').hidden = chState.active;
  $('retoLeave').hidden = !chState.active;
  for (const el of document.querySelectorAll('#datasets, #noise, #ratio, #regen')) el.classList.toggle('locked', chState.active);
}

function buildControls(): void {
  // Miniaturas de los conjuntos.
  const dsWrap = $('datasets');
  for (const id of DATASETS) {
    const b = document.createElement('button');
    b.className = 'ds';
    b.dataset.id = id;
    b.setAttribute('aria-label', `Datos: ${DATASET_NAMES[id]}`);
    const cv = document.createElement('canvas');
    b.appendChild(cv);
    const s = document.createElement('span');
    s.textContent = DATASET_NAMES[id];
    b.appendChild(s);
    dsWrap.appendChild(b);
    b.addEventListener('click', () => {
      if (cfg.dataset === id) return;
      cfg = { ...cfg, dataset: id };
      if (id === 'dibujo' && customPoints.length === 0) customPoints = [];
      changed('data');
    });
  }
  const feats = $('features');
  for (const f of FEATURES) {
    const b = document.createElement('button');
    b.className = 'chip';
    b.dataset.f = f;
    b.textContent = FEATURE_LABELS[f];
    feats.appendChild(b);
    b.addEventListener('click', () => toggleFeature(f));
  }
  const act = $('activation');
  const actNames: Record<Activation, string> = { relu: 'ReLU', tanh: 'tanh', sigmoid: 'sigmoide', linear: 'lineal' };
  for (const a of ACTIVATIONS) {
    const b = document.createElement('button');
    b.dataset.v = a;
    b.textContent = actNames[a];
    act.appendChild(b);
    b.addEventListener('click', () => {
      cfg = { ...cfg, activation: a };
      changed('net');
    });
  }
  const reg = $('reg');
  for (const [v, label] of [
    ['none', 'sin regularizar'],
    ['L1', 'L1'],
    ['L2', 'L2'],
  ] as [Regularization, string][]) {
    const b = document.createElement('button');
    b.dataset.v = v;
    b.textContent = label;
    reg.appendChild(b);
    b.addEventListener('click', () => {
      cfg = { ...cfg, reg: v, regRate: v === 'none' ? 0 : cfg.regRate || 0.001 };
      changed('live');
    });
  }
  for (const st of document.querySelectorAll<HTMLElement>('.stepper')) {
    const key = st.dataset.key as 'lr' | 'batch' | 'regRate';
    const list = key === 'lr' ? LEARNING_RATES : key === 'batch' ? BATCHES : REG_RATES;
    st.querySelectorAll<HTMLButtonElement>('button').forEach((b) =>
      b.addEventListener('click', () => {
        const i = Math.max(0, Math.min(list.length - 1, list.indexOf(cfg[key]) + Number(b.dataset.d)));
        cfg = { ...cfg, [key]: list[i] };
        changed('live');
      }),
    );
  }
  $('noise').addEventListener('input', (e) => {
    cfg = { ...cfg, noise: Number((e.target as HTMLInputElement).value) / 100 };
    changed('data');
  });
  $('ratio').addEventListener('input', (e) => {
    cfg = { ...cfg, ratio: Number((e.target as HTMLInputElement).value) / 100 };
    changed('data');
  });
  $('regen').addEventListener('click', () => {
    cfg = { ...cfg, dataSeed: newSeed() };
    changed('data');
  });
  $('showTest').addEventListener('click', () => {
    showTest = !showTest;
    $('showTest').setAttribute('aria-pressed', String(showTest));
  });
  $('layerPlus').addEventListener('click', () => {
    if (cfg.hidden.length >= MAX_LAYERS) return;
    cfg = { ...cfg, hidden: [...cfg.hidden, 2] };
    changed('net');
  });
  $('layerMinus').addEventListener('click', () => {
    if (!cfg.hidden.length) return;
    cfg = { ...cfg, hidden: cfg.hidden.slice(0, -1) };
    changed('net');
  });
  $('colCtrls').addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest('button');
    if (!b) return;
    const l = Number(b.dataset.l);
    const hidden = [...cfg.hidden];
    hidden[l] = Math.max(1, Math.min(MAX_NEURONS, hidden[l] + Number(b.dataset.d)));
    if (hidden[l] === cfg.hidden[l]) return;
    cfg = { ...cfg, hidden };
    changed('net');
  });
  $('btnPlay').addEventListener('click', () => setPlaying(!playing));
  $('btnStep').addEventListener('click', () => {
    setPlaying(false);
    if (chState.active && chState.hit !== null) return;
    stepOnce();
  });
  $('btnReset').addEventListener('click', () => {
    setPlaying(false);
    rebuild();
  });
  $('btnSpeed').addEventListener('click', () => {
    speedIdx = (speedIdx + 1) % SPEEDS.length;
    syncUi();
  });
  $('explainToggle').addEventListener('click', () => {
    const on = !document.body.classList.contains('explain');
    document.body.classList.toggle('explain', on);
    $('explainToggle').setAttribute('aria-pressed', String(on));
    try {
      localStorage.setItem('rn-explica', on ? '1' : '0');
    } catch {
      /* sin almacenamiento */
    }
  });
  $('focusBack').addEventListener('click', () => {
    focus = null;
    syncUi();
  });
  document.querySelectorAll<HTMLButtonElement>('.dot-pick').forEach((b) =>
    b.addEventListener('click', () => {
      drawClass = Number(b.dataset.class) as 0 | 1;
      syncUi();
    }),
  );
  $('drawClear').addEventListener('click', () => {
    customPoints = [];
    setPlaying(false);
    changed('data');
  });
  $('pip').addEventListener('click', () => $('stage').scrollIntoView({ behavior: 'smooth', block: 'center' }));

  fieldCv.addEventListener('pointerdown', (e) => {
    if (cfg.dataset !== 'dibujo') return;
    const r = fieldCv.getBoundingClientRect();
    const P = fieldSize - FM.l - FM.r;
    const px = (e.clientX - r.left - FM.l) / P;
    const py = (e.clientY - r.top - FM.t) / P;
    if (px < 0 || px > 1 || py < 0 || py > 1) return;
    const x = px * 2 * DOMAIN - DOMAIN;
    const y = DOMAIN - py * 2 * DOMAIN;
    const pt: Point = { x, y, c: drawClass };
    customPoints.push(pt);
    // Cada punto nuevo va a prueba según la proporción elegida; la red no se reinicia.
    const toTest = trainer.testPts.length < Math.floor(customPoints.length * (1 - cfg.ratio));
    trainer.addPoint(pt, toTest);
    dirty = true;
    updateReadout();
  });

  netCv.addEventListener('pointerdown', (e) => {
    const r = netCv.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    const hit = (p: NodePos) => Math.hypot(p.x - x, p.y - y) <= p.r + 9;
    // Entradas: tocar enciende o apaga.
    for (let k = 0; k < FEATURES.length; k++) {
      const p = cols[0][k];
      if (hit(p) || (x < p.x && x > p.x - 66 && Math.abs(y - p.y) < ROW / 2)) {
        const f = FEATURES[k];
        const idx = cfg.features.indexOf(f);
        // Entrada encendida: el primer toque la muestra en grande; el segundo la apaga.
        if (idx >= 0 && focus && focus.l === 0 && focus.j === idx) {
          focus = null;
          toggleFeature(f);
        } else if (idx >= 0) {
          focus = { l: 0, j: idx };
          syncUi();
        } else toggleFeature(f);
        return;
      }
    }
    const L = trainer.net.sizes.length;
    for (let l = 1; l < L; l++) {
      for (let j = 0; j < trainer.net.sizes[l]; j++) {
        if (hit(nodeAt(l, j))) {
          focus = l === L - 1 || (focus && focus.l === l && focus.j === j) ? null : { l, j };
          syncUi();
          return;
        }
      }
    }
  });
}

function toggleFeature(f: FeatureId): void {
  if (chState.active && !chState.ch.features.includes(f)) return;
  const on = cfg.features.includes(f);
  if (on && cfg.features.length === 1) {
    toast('La red necesita al menos una entrada.');
    return;
  }
  cfg = { ...cfg, features: on ? cfg.features.filter((x) => x !== f) : FEATURES.filter((x) => x === f || cfg.features.includes(x)) };
  focus = null;
  changed('net');
}

function drawThumbs(): void {
  document.querySelectorAll<HTMLButtonElement>('.ds').forEach((b) => {
    const cv = b.querySelector('canvas')!;
    const s = Math.max(40, cv.clientWidth || 56);
    const ctx = setupCanvas(cv, s, s);
    cv.style.width = '100%';
    cv.style.height = 'auto';
    const id = b.dataset.id as DatasetId;
    const on = id === cfg.dataset;
    ctx.fillStyle = '#060707';
    ctx.beginPath();
    ctx.arc(s / 2, s / 2, s / 2 - 1, 0, Math.PI * 2);
    ctx.fill();
    const pts = id === 'dibujo' ? [] : generate(id, 140, 0, 3);
    for (const p of pts) {
      const x = s / 2 + (p.x / DOMAIN) * (s / 2 - 5);
      const y = s / 2 - (p.y / DOMAIN) * (s / 2 - 5);
      if (Math.hypot(x - s / 2, y - s / 2) > s / 2 - 3) continue;
      ctx.fillStyle = p.c ? C.cyanPt : C.amberPt;
      ctx.fillRect(x - 0.9, y - 0.9, 1.8, 1.8);
    }
    if (id === 'dibujo') {
      // Un lápiz de líneas finas.
      ctx.strokeStyle = C.dim;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(s * 0.32, s * 0.68);
      ctx.lineTo(s * 0.62, s * 0.38);
      ctx.lineTo(s * 0.68, s * 0.44);
      ctx.lineTo(s * 0.38, s * 0.74);
      ctx.closePath();
      ctx.moveTo(s * 0.32, s * 0.68);
      ctx.lineTo(s * 0.29, s * 0.77);
      ctx.lineTo(s * 0.38, s * 0.74);
      ctx.stroke();
    }
    ctx.lineWidth = 1;
    ctx.strokeStyle = on ? C.cyan : C.faint;
    ctx.beginPath();
    ctx.arc(s / 2, s / 2, s / 2 - 1, 0, Math.PI * 2);
    ctx.stroke();
  });
}

// ───────────────────────── reto

interface BoardEntry {
  user: string;
  neurons: number;
  epochs: number;
  shape: number[];
  activation: string;
  rank?: number;
}
let boardOnline = false;

function renderBoard(top: BoardEntry[], mine: BoardEntry | null, total: number, user: string | null): void {
  const ol = $('board');
  ol.innerHTML = '';
  if (!boardOnline) {
    ol.innerHTML = '<li class="empty">El ranking solo funciona dentro de Reddit.</li>';
    return;
  }
  if (!top.length) {
    ol.innerHTML = '<li class="empty">Nadie lo ha conseguido todavía hoy.</li>';
    return;
  }
  const row = (e: BoardEntry, rank: number, me: boolean) => {
    const li = document.createElement('li');
    if (me) li.className = 'me';
    const shape = e.shape.length ? e.shape.join('·') : 'sin capas';
    li.innerHTML = `<span class="n">${rank}</span><span class="u"></span><span class="shape">${shape} ${e.activation}</span><span>${e.neurons} n · ${e.epochs} ép.</span>`;
    li.querySelector('.u')!.textContent = `u/${e.user}`;
    ol.appendChild(li);
  };
  top.forEach((e, i) => row(e, i + 1, e.user === user));
  if (mine && mine.rank && mine.rank > top.length) row(mine, mine.rank, true);
  if (total > top.length) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = `${total} personas lo han conseguido hoy`;
    ol.appendChild(li);
  }
}

function renderChallengeStatus(msg?: string): void {
  const el = $('retoStatus');
  el.classList.remove('ok');
  if (msg) {
    el.textContent = msg;
    return;
  }
  if (!chState.active) {
    el.textContent = '';
    return;
  }
  if (chState.hit !== null) {
    el.classList.add('ok');
    const n = hiddenCount(chState.hitConfig!);
    el.innerHTML = '';
    const p = document.createElement('span');
    p.textContent = `Conseguido: ${n} ${n === 1 ? 'neurona' : 'neuronas'}, época ${chState.hit}. `;
    el.appendChild(p);
    if (boardOnline && !chState.sent) {
      const b = document.createElement('button');
      b.className = 'pill accent';
      b.textContent = 'apuntarme al ranking';
      b.style.marginTop = '10px';
      b.addEventListener('click', submitAttempt);
      el.appendChild(document.createElement('br'));
      el.appendChild(b);
    }
    return;
  }
  el.textContent = `Objetivo: pérdida de prueba por debajo de ${fmtNum(chState.ch.target)}. Ajusta la red y pulsa entrenar; cualquier cambio empieza un intento nuevo.`;
}

async function loadBoard(): Promise<void> {
  try {
    const r = await fetch('/api/reto');
    if (!r.ok) throw new Error(String(r.status));
    const d = (await r.json()) as { date: string; challenge: Challenge; user: string | null; top: BoardEntry[]; mine: BoardEntry | null; total: number };
    boardOnline = true;
    chState.date = d.date;
    if (!chState.active) chState.ch = d.challenge;
    renderBoard(d.top, d.mine, d.total, d.user);
  } catch {
    boardOnline = false;
    renderBoard([], null, 0, null);
  }
  renderChallengeInfo();
}

function renderChallengeInfo(): void {
  $('retoTitle').textContent = chState.ch.title;
  $('retoText').textContent = chState.ch.text;
  const [y, m, d] = chState.date.split('-');
  $('retoDate').textContent = `${d}.${m}.${y}`;
}

async function submitAttempt(): Promise<void> {
  if (chState.hit === null || !chState.hitConfig) return;
  renderChallengeStatus('Comprobando: el servidor repite tu entrenamiento…');
  try {
    const r = await fetch('/api/reto', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ date: chState.date, challengeId: chState.ch.id, config: chState.hitConfig, epochs: chState.hit }),
    });
    const d = (await r.json()) as { ok: boolean; reason?: string; improved?: boolean; top?: BoardEntry[]; mine?: BoardEntry | null; total?: number; neurons?: number };
    if (!d.ok) {
      renderChallengeStatus(d.reason ?? 'No se ha podido apuntar.');
      return;
    }
    chState.sent = true;
    renderChallengeStatus(d.improved ? `Apuntado. Vas el ${d.mine?.rank ?? '?'}º de hoy.` : `Comprobado, pero ya tenías una marca mejor (vas el ${d.mine?.rank ?? '?'}º).`);
    const user = d.mine?.user ?? null;
    renderBoard(d.top ?? [], d.mine ?? null, d.total ?? 0, user);
  } catch {
    renderChallengeStatus('Sin conexión con el servidor. Prueba otra vez en un momento.');
  }
}

function startChallenge(): void {
  savedConfig = cfg;
  chState.active = true;
  cfg = applyChallenge(cfg, chState.ch);
  focus = null;
  setPlaying(false);
  regenerate();
  $('stage').scrollIntoView({ behavior: 'smooth', block: 'start' });
}
function leaveChallenge(): void {
  chState.active = false;
  if (savedConfig) cfg = savedConfig;
  setPlaying(false);
  regenerate();
}

// ───────────────────────── avisos

let toastTimer = 0;
function toast(text: string): void {
  const t = $('toast');
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (t.hidden = true), 3200);
}

// ───────────────────────── bucle

let pipShown = false;
function frame(now: number): void {
  if (playing) {
    stepAcc += SPEEDS[speedIdx];
    while (stepAcc >= 1 && playing) {
      stepAcc -= 1;
      stepOnce();
    }
  }
  if (dirty) {
    fields.compute(trainer.net, cfg.features);
    dirty = false;
    updateReadout();
  }
  fields.ease(playing ? 0.3 : 0.22);
  drawField(now);
  drawNet(now);
  drawLoss();
  drawPlay(now);
  if (pipShown) drawPip();
  requestAnimationFrame(frame);
}

// ───────────────────────── arranque

// Estado inicial por el fragmento de la URL (#ds=espiral&n=300&play): sirve
// para capturas y para enlazar un montaje concreto.
const hash = new URLSearchParams(location.hash.slice(1));
function applyHash(): void {
  const ds = hash.get('ds') as DatasetId | null;
  if (ds && DATASETS.includes(ds) && ds !== 'dibujo') cfg = { ...cfg, dataset: ds };
  const h = hash.get('capas');
  if (h) {
    const hidden = h.split('.').map(Number).filter((n) => n >= 1 && n <= MAX_NEURONS).slice(0, MAX_LAYERS);
    cfg = { ...cfg, hidden };
  }
  const f = hash.get('entradas');
  if (f) {
    const feats = FEATURES.filter((x) => f.split('.').includes(x));
    if (feats.length) cfg = { ...cfg, features: feats };
  }
  const a = hash.get('act') as Activation | null;
  if (a && ACTIVATIONS.includes(a)) cfg = { ...cfg, activation: a };
  const lr = Number(hash.get('lr'));
  if (LEARNING_RATES.includes(lr)) cfg = { ...cfg, lr };
  if (hash.has('explica')) {
    document.body.classList.add('explain');
    $('explainToggle').setAttribute('aria-pressed', 'true');
  }
  trainer.config = cfg;
  trainer.setData();
}
function preTrain(): void {
  const n = Math.min(3000, Number(hash.get('n')) || 0);
  for (let i = 0; i < n; i++) stepOnce();
  const foco = hash.get('foco');
  if (foco) {
    const [l, j] = foco.split('.').map(Number);
    if (l >= 0 && l < trainer.net.sizes.length - 1 && j >= 0 && j < trainer.net.sizes[l]) focus = { l, j };
  }
  dirty = true;
  syncUi();
  if (hash.has('play')) setPlaying(true);
}

async function init(): Promise<void> {
  try {
    await document.fonts.load('400 12px "Plex Mono"');
  } catch {
    /* sigue con la de sistema */
  }
  try {
    if (localStorage.getItem('rn-explica') === '1') {
      document.body.classList.add('explain');
      $('explainToggle').setAttribute('aria-pressed', 'true');
    }
  } catch {
    /* sin almacenamiento */
  }
  buildControls();
  layout();
  applyHash();
  afterReset();
  preTrain();
  drawThumbs();
  renderChallengeInfo();
  $('retoStart').addEventListener('click', startChallenge);
  $('retoLeave').addEventListener('click', leaveChallenge);
  new IntersectionObserver(
    ([e]) => {
      pipShown = !e.isIntersecting;
      $('pip').hidden = !pipShown;
    },
    { threshold: 0.15 },
  ).observe(fieldCv);
  // Si cambia el ancho (giro de pantalla, modal que se agranda), se recoloca todo.
  let lastW = $('lab').clientWidth;
  new ResizeObserver(() => {
    const w = $('lab').clientWidth;
    if (w === lastW) return;
    lastW = w;
    layout();
    drawThumbs();
  }).observe($('lab'));
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) setPlaying(false);
  });
  requestAnimationFrame(frame);
  void loadBoard();
}

void init();
