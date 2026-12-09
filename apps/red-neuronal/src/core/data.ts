// Conjuntos de datos 2D y entradas derivadas (x1², sin x1…).
// Los puntos viven en el cuadrado [-6, 6]²; la clase 1 se pinta en cian y la 0 en ámbar.

import { gauss, mulberry32 } from './rng.ts';
import type { Sample } from './nn.ts';

export type DatasetId = 'circulo' | 'xor' | 'espiral' | 'nubes' | 'dibujo';
export const DATASETS: DatasetId[] = ['circulo', 'xor', 'espiral', 'nubes', 'dibujo'];
export const DATASET_NAMES: Record<DatasetId, string> = {
  circulo: 'círculo',
  xor: 'xor',
  espiral: 'espiral',
  nubes: 'dos nubes',
  dibujo: 'a mano',
};

export const DOMAIN = 6;

export interface Point {
  x: number;
  y: number;
  c: 0 | 1;
}

export type FeatureId = 'x1' | 'x2' | 'x1sq' | 'x2sq' | 'x1x2' | 'sinx1' | 'sinx2';
export const FEATURES: FeatureId[] = ['x1', 'x2', 'x1sq', 'x2sq', 'x1x2', 'sinx1', 'sinx2'];
export const FEATURE_LABELS: Record<FeatureId, string> = {
  x1: 'x₁',
  x2: 'x₂',
  x1sq: 'x₁²',
  x2sq: 'x₂²',
  x1x2: 'x₁·x₂',
  sinx1: 'sin x₁',
  sinx2: 'sin x₂',
};
/** Rótulos solo con ASCII y Latin-1 para la fuente subconjunto del lienzo. */
export const FEATURE_ASCII: Record<FeatureId, string> = {
  x1: 'x1',
  x2: 'x2',
  x1sq: 'x1²',
  x2sq: 'x2²',
  x1x2: 'x1·x2',
  sinx1: 'sin x1',
  sinx2: 'sin x2',
};

// Escalas pensadas para que todas las entradas queden en un rango parecido (±3 aprox.).
const S = 1 / 2;
export function featureValue(f: FeatureId, x: number, y: number): number {
  switch (f) {
    case 'x1':
      return x * S;
    case 'x2':
      return y * S;
    case 'x1sq':
      return (x * S) ** 2 / 3;
    case 'x2sq':
      return (y * S) ** 2 / 3;
    case 'x1x2':
      return (x * S * y * S) / 3;
    case 'sinx1':
      return Math.sin(x * S * 2);
    case 'sinx2':
      return Math.sin(y * S * 2);
  }
}

export function featurize(features: FeatureId[], x: number, y: number, out: number[] = new Array(features.length)): number[] {
  for (let i = 0; i < features.length; i++) out[i] = featureValue(features[i], x, y);
  return out;
}

export function toSamples(points: Point[], features: FeatureId[]): Sample[] {
  return points.map((p) => ({ x: featurize(features, p.x, p.y), y: p.c }));
}

const clampD = (v: number) => Math.max(-DOMAIN, Math.min(DOMAIN, v));

/**
 * Genera n puntos. noise va de 0 a 0.5 (la interfaz lo muestra como 0–50 %).
 * Misma semilla, mismos puntos.
 */
export function generate(id: DatasetId, n: number, noise: number, seed: number): Point[] {
  const rnd = mulberry32(seed);
  const pts: Point[] = [];
  if (id === 'circulo') {
    const R = 5;
    for (let i = 0; i < n; i++) {
      const inner = i < n / 2;
      const r = inner ? rnd() * R * 0.5 : R * 0.7 + rnd() * R * 0.3;
      const t = rnd() * Math.PI * 2;
      const nx = (rnd() * 2 - 1) * R * noise;
      const ny = (rnd() * 2 - 1) * R * noise;
      const x = r * Math.cos(t) + nx;
      const y = r * Math.sin(t) + ny;
      // Con ruido, la etiqueta la decide la distancia real al centro, como en el original.
      const c: 0 | 1 = Math.hypot(x, y) < R * 0.6 ? 1 : 0;
      pts.push({ x: clampD(x), y: clampD(y), c });
    }
  } else if (id === 'xor') {
    const pad = 0.3;
    for (let i = 0; i < n; i++) {
      let x = (rnd() * 2 - 1) * (DOMAIN - 1);
      let y = (rnd() * 2 - 1) * (DOMAIN - 1);
      x += x > 0 ? pad : -pad;
      y += y > 0 ? pad : -pad;
      const c: 0 | 1 = x * y >= 0 ? 1 : 0;
      x += (rnd() * 2 - 1) * DOMAIN * noise;
      y += (rnd() * 2 - 1) * DOMAIN * noise;
      pts.push({ x: clampD(x), y: clampD(y), c });
    }
  } else if (id === 'espiral') {
    const half = Math.floor(n / 2);
    for (let arm = 0; arm < 2; arm++) {
      const delta = arm === 0 ? 0 : Math.PI;
      const count = arm === 0 ? half : n - half;
      for (let i = 0; i < count; i++) {
        const r = (i / count) * 5;
        const t = 1.75 * (i / count) * 2 * Math.PI + delta;
        const x = r * Math.sin(t) + (rnd() * 2 - 1) * noise * 5;
        const y = r * Math.cos(t) + (rnd() * 2 - 1) * noise * 5;
        pts.push({ x: clampD(x), y: clampD(y), c: arm === 0 ? 1 : 0 });
      }
    }
  } else if (id === 'nubes') {
    const spread = 0.5 + noise * 5;
    for (let i = 0; i < n; i++) {
      const c: 0 | 1 = i % 2 === 0 ? 1 : 0;
      const cx = c === 1 ? 2 : -2;
      pts.push({ x: clampD(cx + gauss(rnd) * spread), y: clampD(cx + gauss(rnd) * spread), c });
    }
  }
  return pts;
}

/** Parte los puntos en entrenamiento y prueba tras barajarlos con la semilla. ratio = fracción de entrenamiento. */
export function split(points: Point[], ratio: number, seed: number): { train: Point[]; test: Point[] } {
  const rnd = mulberry32(seed ^ 0x9e3779b9);
  const idx = points.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  const nTrain = Math.max(1, Math.round(points.length * ratio));
  return { train: idx.slice(0, nTrain).map((i) => points[i]), test: idx.slice(nTrain).map((i) => points[i]) };
}
