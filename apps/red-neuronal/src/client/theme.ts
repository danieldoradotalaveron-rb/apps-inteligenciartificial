// Paleta y utilidades de dibujo compartidas por el avance y el laboratorio.

export const C = {
  bg: '#000000',
  ink: '#ecebe3',
  dim: 'rgba(236,235,227,0.42)',
  faint: 'rgba(236,235,227,0.14)',
  hair: 'rgba(236,235,227,0.07)',
  cyan: '#78b8c7',
  amber: '#d0a060',
  cyanPt: '#a6d9e4',
  amberPt: '#ecbf7c',
};

export const FONT = '"Plex Mono", ui-monospace, "SF Mono", Menlo, "Roboto Mono", monospace';

const hex = (h: string): [number, number, number] => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
const BG: [number, number, number] = [7, 8, 9];
const POS = hex(C.cyan);
const NEG = hex(C.amber);

/**
 * Tabla de color para valores en [-1, 1]: ámbar en negativo, cian en positivo,
 * casi negro cerca de cero. Apagada a propósito para que los puntos se lean encima.
 */
function buildLut(gain: number): Uint8ClampedArray {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * 2 - 1;
    // Sube rápido cerca de la frontera y luego se queda tenue.
    const k = (1 - Math.pow(1 - Math.abs(t), 2.2)) * gain;
    const col = t >= 0 ? POS : NEG;
    lut[i * 3] = BG[0] + (col[0] - BG[0]) * k;
    lut[i * 3 + 1] = BG[1] + (col[1] - BG[1]) * k;
    lut[i * 3 + 2] = BG[2] + (col[2] - BG[2]) * k;
  }
  return lut;
}
export const LUT_FIELD = buildLut(0.3);
export const LUT_NODE = buildLut(0.75);
/** Para ver una neurona en grande: más tenue que la miniatura. */
export const LUT_FOCUS = buildLut(0.42);

/** Pinta una rejilla de valores [-1, 1] (fila 0 arriba) en un ImageData. */
export function paintGrid(img: ImageData, grid: Float32Array, lut: Uint8ClampedArray): void {
  const d = img.data;
  for (let k = 0; k < grid.length; k++) {
    let v = grid[k];
    if (!(v === v)) v = 0; // NaN
    const i = Math.max(0, Math.min(255, Math.round((v + 1) * 127.5))) * 3;
    const o = k * 4;
    d[o] = lut[i];
    d[o + 1] = lut[i + 1];
    d[o + 2] = lut[i + 2];
    d[o + 3] = 255;
  }
}

/**
 * Curva de nivel 0 por cuadrados en marcha, con interpolación lineal.
 * Devuelve segmentos en coordenadas de rejilla (0..G-1).
 */
export function contour(grid: Float32Array, G: number, out: number[] = []): number[] {
  out.length = 0;
  for (let r = 0; r < G - 1; r++) {
    for (let c = 0; c < G - 1; c++) {
      const a = grid[r * G + c];
      const b = grid[r * G + c + 1];
      const d = grid[(r + 1) * G + c];
      const e = grid[(r + 1) * G + c + 1];
      const pts: number[] = [];
      // Bordes: arriba (a-b), derecha (b-e), abajo (d-e), izquierda (a-d).
      if (a > 0 !== b > 0) pts.push(c + a / (a - b), r);
      if (b > 0 !== e > 0) pts.push(c + 1, r + b / (b - e));
      if (d > 0 !== e > 0) pts.push(c + d / (d - e), r + 1);
      if (a > 0 !== d > 0) pts.push(c, r + a / (a - d));
      if (pts.length === 4) out.push(pts[0], pts[1], pts[2], pts[3]);
      else if (pts.length === 8) out.push(pts[0], pts[1], pts[2], pts[3], pts[4], pts[5], pts[6], pts[7]);
    }
  }
  return out;
}

export function setupCanvas(cv: HTMLCanvasElement, w: number, h: number): CanvasRenderingContext2D {
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  cv.style.width = `${w}px`;
  cv.style.height = `${h}px`;
  const ctx = cv.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

/** Glifo de autómata: anillo con marcas radiales, girando con `spin`. */
export function glyphRing(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, ticks: number, spin: number, color: string, long = 0.35): void {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 0.75;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  for (let i = 0; i < ticks; i++) {
    const a = spin + (i / ticks) * Math.PI * 2;
    const l = i % 4 === 0 ? r * long : r * long * 0.45;
    ctx.moveTo(x + Math.cos(a) * (r + 2), y + Math.sin(a) * (r + 2));
    ctx.lineTo(x + Math.cos(a) * (r + 2 + l), y + Math.sin(a) * (r + 2 + l));
  }
  ctx.stroke();
  ctx.restore();
}

export const fmt = (v: number, d = 3): string => (Number.isFinite(v) ? v.toFixed(d).replace('.', ',') : '—');
