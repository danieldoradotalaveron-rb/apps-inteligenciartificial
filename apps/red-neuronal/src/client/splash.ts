// Avance que se ve en el feed: una red pequeña entrenando de verdad, en bucle,
// y el botón que abre el laboratorio a pantalla completa.
import { requestExpandedMode } from '@devvit/web/client';
import { DOMAIN } from '../core/data.ts';
import { DEFAULT_CONFIG, Trainer } from '../core/lab.ts';
import type { LabConfig } from '../core/lab.ts';
import { Fields } from './field.ts';
import { C, FONT, LUT_FIELD, contour, glyphRing, paintGrid, setupCanvas } from './theme.ts';

const G = 40;
const SCENES: { label: string; cfg: Partial<LabConfig> }[] = [
  { label: 'círculo · 4·2 tanh', cfg: { dataset: 'circulo', hidden: [4, 2], activation: 'tanh', lr: 0.03, features: ['x1', 'x2'] } },
  { label: 'xor · 4 relu', cfg: { dataset: 'xor', hidden: [4], activation: 'relu', lr: 0.03, features: ['x1', 'x2'] } },
  { label: 'espiral · 6·4 tanh', cfg: { dataset: 'espiral', hidden: [6, 4], activation: 'tanh', lr: 0.1, features: ['x1', 'x2', 'x1sq', 'x2sq', 'x1x2', 'sinx1', 'sinx2'] } },
];
const SCENE_EPOCHS = [160, 160, 420];

let scene = 0;
let trainer = makeTrainer(0);
const fields = new Fields(G);
fields.compute(trainer.net, trainer.config.features, true);
let fade = 0;

function makeTrainer(i: number): Trainer {
  return new Trainer({ ...DEFAULT_CONFIG, ...SCENES[i].cfg, seed: 3 + i, dataSeed: 2 + i } as LabConfig);
}

const cv = document.getElementById('sc') as HTMLCanvasElement;
let ctx: CanvasRenderingContext2D;
let W = 300;
let H = 300;
const scratch = document.createElement('canvas');
scratch.width = G;
scratch.height = G;
const sctx = scratch.getContext('2d')!;
const img = sctx.createImageData(G, G);
const seg: number[] = [];

function layout(): void {
  const box = cv.parentElement!.getBoundingClientRect();
  const other = [...cv.parentElement!.children].filter((c) => c !== cv).reduce((a, c) => a + (c as HTMLElement).offsetHeight, 0);
  H = Math.max(120, box.height - other - 50);
  W = Math.min(box.width - 32, 520);
  ctx = setupCanvas(cv, W, H);
}

function draw(now: number): void {
  const t = now / 1000;
  // Varias épocas por fotograma al principio de cada escena; luego más despacio.
  const ep = trainer.epoch;
  if (ep < SCENE_EPOCHS[scene]) {
    trainer.step(false);
    fields.compute(trainer.net, trainer.config.features);
  } else {
    fade += 0.02;
    if (fade >= 1) {
      scene = (scene + 1) % SCENES.length;
      trainer = makeTrainer(scene);
      fields.compute(trainer.net, trainer.config.features, true);
      fade = 0;
    }
  }
  fields.ease(0.25);
  ctx.clearRect(0, 0, W, H);
  const cx = W / 2;
  const cy = H / 2;
  const R = Math.min(W, H) / 2 - 22;
  const alpha = fade > 0 ? 1 - fade : Math.min(1, ep / 12 + 0.25);

  // Mapa de la salida, recortado en círculo.
  const L = trainer.net.sizes.length;
  const grid = fields.shown[L - 1][0];
  paintGrid(img, grid, LUT_FIELD);
  sctx.putImageData(img, 0, 0);
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.clip();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(scratch, cx - R, cy - R, 2 * R, 2 * R);
  // Frontera.
  contour(grid, G, seg);
  const cs = (2 * R) / G;
  ctx.strokeStyle = 'rgba(236,235,227,0.9)';
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  for (let i = 0; i < seg.length; i += 4) {
    ctx.moveTo(cx - R + (seg[i] + 0.5) * cs, cy - R + (seg[i + 1] + 0.5) * cs);
    ctx.lineTo(cx - R + (seg[i + 2] + 0.5) * cs, cy - R + (seg[i + 3] + 0.5) * cs);
  }
  ctx.stroke();
  // Puntos.
  for (const p of trainer.trainPts) {
    const x = cx + (p.x / DOMAIN) * R * 0.95;
    const y = cy - (p.y / DOMAIN) * R * 0.95;
    ctx.fillStyle = p.c ? C.cyanPt : C.amberPt;
    ctx.beginPath();
    ctx.arc(x, y, 1.9, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // Esfera graduada alrededor.
  ctx.save();
  ctx.strokeStyle = C.faint;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  for (let i = 0; i < 120; i++) {
    const a = (i / 120) * Math.PI * 2;
    const l = i % 10 === 0 ? 8 : i % 5 === 0 ? 5 : 2.5;
    ctx.moveTo(cx + Math.cos(a) * (R + 5), cy + Math.sin(a) * (R + 5));
    ctx.lineTo(cx + Math.cos(a) * (R + 5 + l), cy + Math.sin(a) * (R + 5 + l));
  }
  ctx.stroke();
  ctx.restore();
  // Marca de progreso girando por fuera.
  const prog = Math.min(1, ep / SCENE_EPOCHS[scene]);
  ctx.strokeStyle = C.cyan;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.arc(cx, cy, R + 17, -Math.PI / 2, -Math.PI / 2 + prog * Math.PI * 2);
  ctx.stroke();
  glyphRing(ctx, cx, cy - R - 17, 3, 8, t * 0.8, C.dim, 0.9);

  // Lecturas laterales.
  ctx.font = `400 10px ${FONT}`;
  ctx.fillStyle = C.dim;
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
  ctx.fillText(SCENES[scene].label, 4, H - 26);
  ctx.textAlign = 'right';
  ctx.fillText(`época ${String(ep).padStart(3, '0')}`, W - 4, H - 26);
  ctx.fillStyle = C.ink;
  ctx.fillText(`pérdida ${trainer.lossTest.toFixed(3).replace('.', ',')}`, W - 4, H - 13);
  requestAnimationFrame(draw);
}

const open = (e: MouseEvent) => {
  try {
    requestExpandedMode(e, 'lab');
  } catch {
    // Fuera de Reddit (vista previa local): abrir la página directamente.
    location.href = 'index.html';
  }
};
document.getElementById('open')!.addEventListener('click', open);
cv.addEventListener('click', open);

async function init(): Promise<void> {
  try {
    await document.fonts.load('400 12px "Plex Mono"');
  } catch {
    /* fuente del sistema */
  }
  layout();
  window.addEventListener('resize', layout);
  requestAnimationFrame(draw);
}
void init();
