// Reto del día: un conjunto fijo, un listón de pérdida y gana quien lo pase
// con menos neuronas ocultas (y, si empatan, en menos épocas).
// El servidor repite el entrenamiento con la misma semilla para comprobarlo.

import type { DatasetId, FeatureId } from './data.ts';
import { FEATURES } from './data.ts';
import { Trainer, sanitizeConfig } from './lab.ts';
import type { LabConfig } from './lab.ts';

export interface Challenge {
  id: string;
  title: string;
  text: string;
  dataset: DatasetId;
  noise: number;
  ratio: number;
  dataSeed: number;
  features: FeatureId[]; // entradas permitidas
  target: number; // pérdida de prueba que hay que bajar
}

export const MAX_EPOCHS = 2000;

export const CHALLENGES: Challenge[] = [
  {
    id: 'espiral-libre',
    title: 'Espiral',
    text: 'Pérdida de prueba por debajo de 0,05 en la espiral. Puedes usar todas las entradas.',
    dataset: 'espiral',
    noise: 0,
    ratio: 0.5,
    dataSeed: 11,
    features: [...FEATURES],
    target: 0.05,
  },
  {
    id: 'espiral-xy',
    title: 'Espiral a pelo',
    text: 'Pérdida de prueba por debajo de 0,1 en la espiral, solo con x₁ y x₂.',
    dataset: 'espiral',
    noise: 0,
    ratio: 0.5,
    dataSeed: 12,
    features: ['x1', 'x2'],
    target: 0.1,
  },
  {
    id: 'circulo-ruido',
    title: 'Círculo con ruido',
    text: 'Pérdida de prueba por debajo de 0,06 en el círculo con un 20 % de ruido, solo con x₁ y x₂.',
    dataset: 'circulo',
    noise: 0.2,
    ratio: 0.5,
    dataSeed: 13,
    features: ['x1', 'x2'],
    target: 0.06,
  },
  {
    id: 'xor-ruido',
    title: 'XOR con ruido',
    text: 'Pérdida de prueba por debajo de 0,05 en XOR con un 10 % de ruido, solo con x₁ y x₂.',
    dataset: 'xor',
    noise: 0.1,
    ratio: 0.5,
    dataSeed: 14,
    features: ['x1', 'x2'],
    target: 0.05,
  },
];

/** Fecha UTC (AAAA-MM-DD) y el reto que toca ese día. */
export function challengeFor(now: Date): { date: string; challenge: Challenge } {
  const date = now.toISOString().slice(0, 10);
  const day = Math.floor(now.getTime() / 86_400_000);
  return { date, challenge: CHALLENGES[day % CHALLENGES.length] };
}

export function hiddenCount(c: Pick<LabConfig, 'hidden'>): number {
  return c.hidden.reduce((a, b) => a + b, 0);
}

/** ¿La configuración respeta las reglas del reto (datos fijos y entradas permitidas)? */
export function fitsChallenge(c: LabConfig, ch: Challenge): boolean {
  return c.dataset === ch.dataset && c.noise === ch.noise && c.ratio === ch.ratio && c.dataSeed === ch.dataSeed && c.features.every((f) => ch.features.includes(f));
}

export function applyChallenge(c: LabConfig, ch: Challenge): LabConfig {
  const features = c.features.filter((f) => ch.features.includes(f));
  return { ...c, dataset: ch.dataset, noise: ch.noise, ratio: ch.ratio, dataSeed: ch.dataSeed, features: features.length ? features : ['x1', 'x2'], hidden: [...c.hidden] };
}

export type Verdict = { ok: true; neurons: number; epochs: number } | { ok: false; reason: string };

/**
 * Repite el intento. Los motores de JavaScript pueden diferir en el último
 * decimal de exp o tanh, así que se da algo de margen en épocas y en pérdida.
 */
export function verifyAttempt(rawConfig: unknown, claimedEpochs: unknown, ch: Challenge): Verdict {
  const c = sanitizeConfig(rawConfig);
  if (!c) return { ok: false, reason: 'configuración no válida' };
  if (!fitsChallenge(c, ch)) return { ok: false, reason: 'no son los datos o las entradas del reto' };
  if (typeof claimedEpochs !== 'number' || !Number.isInteger(claimedEpochs) || claimedEpochs < 1 || claimedEpochs > MAX_EPOCHS) return { ok: false, reason: 'épocas fuera de rango' };
  const t = new Trainer(c);
  const limit = Math.min(MAX_EPOCHS, Math.ceil(claimedEpochs * 1.25) + 50);
  let loose = -1;
  for (let e = 1; e <= limit; e++) {
    t.step(false);
    if (!Number.isFinite(t.lossTest)) break;
    if (t.lossTest < ch.target) return { ok: true, neurons: hiddenCount(c), epochs: Math.max(e, claimedEpochs) };
    if (loose < 0 && t.lossTest < ch.target * 1.1) loose = e;
  }
  if (loose > 0) return { ok: true, neurons: hiddenCount(c), epochs: claimedEpochs };
  return { ok: false, reason: 'al repetirlo no baja del listón' };
}

/** Puntuación para el ranking (menos es mejor). */
export function scoreOf(neurons: number, epochs: number): number {
  return neurons * 10_000 + epochs;
}
