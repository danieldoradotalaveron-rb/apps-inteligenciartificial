// Estado del laboratorio: configuración, datos y entrenamiento.
// Lo comparten el cliente y el servidor (que repite los intentos del reto).

import { DATASETS, FEATURES, featurize, generate, split, toSamples } from './data.ts';
import type { DatasetId, FeatureId, Point } from './data.ts';
import { ACTIVATIONS, Network, trainEpoch } from './nn.ts';
import type { Activation, Regularization, Sample, TrainParams } from './nn.ts';
import { mulberry32 } from './rng.ts';

export const LEARNING_RATES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3];
export const REG_RATES = [0, 0.0001, 0.001, 0.003, 0.01, 0.03, 0.1];
export const BATCHES = [1, 2, 5, 10, 20, 30];
export const MAX_LAYERS = 6;
export const MAX_NEURONS = 8;
export const POINTS = 300;

export interface LabConfig {
  dataset: DatasetId;
  noise: number; // 0..0.5
  ratio: number; // 0.1..0.9, fracción de entrenamiento
  dataSeed: number;
  features: FeatureId[];
  hidden: number[];
  activation: Activation;
  lr: number;
  reg: Regularization;
  regRate: number;
  batch: number;
  seed: number; // pesos iniciales y orden de las muestras
}

export const DEFAULT_CONFIG: LabConfig = {
  dataset: 'circulo',
  noise: 0,
  ratio: 0.5,
  dataSeed: 1,
  features: ['x1', 'x2'],
  hidden: [4, 2],
  activation: 'tanh',
  lr: 0.03,
  reg: 'none',
  regRate: 0,
  batch: 10,
  seed: 7,
};

export function trainParams(c: LabConfig): TrainParams {
  return { lr: c.lr, reg: c.reg, regRate: c.regRate, batch: c.batch };
}

/** Comprueba y limpia una configuración que llega de fuera (del cliente al servidor). */
export function sanitizeConfig(raw: unknown): LabConfig | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  const num = (v: unknown, lo: number, hi: number): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi ? v : null);
  const dataset = DATASETS.includes(r.dataset as DatasetId) && r.dataset !== 'dibujo' ? (r.dataset as DatasetId) : null;
  const activation = ACTIVATIONS.includes(r.activation as Activation) ? (r.activation as Activation) : null;
  const reg = r.reg === 'none' || r.reg === 'L1' || r.reg === 'L2' ? r.reg : null;
  const features = Array.isArray(r.features) && r.features.length > 0 && r.features.length <= FEATURES.length && r.features.every((f) => FEATURES.includes(f as FeatureId)) && new Set(r.features).size === r.features.length ? (r.features as FeatureId[]) : null;
  const hidden = Array.isArray(r.hidden) && r.hidden.length <= MAX_LAYERS && r.hidden.every((h) => Number.isInteger(h) && (h as number) >= 1 && (h as number) <= MAX_NEURONS) ? (r.hidden as number[]) : null;
  const noise = num(r.noise, 0, 0.5);
  const ratio = num(r.ratio, 0.1, 0.9);
  const lr = num(r.lr, 0.0001, 10);
  const regRate = num(r.regRate, 0, 1);
  const batch = num(r.batch, 1, 30);
  const seed = num(r.seed, 0, 2 ** 32);
  const dataSeed = num(r.dataSeed, 0, 2 ** 32);
  if (!dataset || !activation || !reg || !features || !hidden || noise === null || ratio === null || lr === null || regRate === null || batch === null || seed === null || dataSeed === null) return null;
  return { dataset, noise, ratio, dataSeed: Math.floor(dataSeed), features: [...features], hidden: [...hidden], activation, lr, reg, regRate, batch: Math.round(batch), seed: Math.floor(seed) };
}

export class Trainer {
  config: LabConfig;
  points: Point[] = [];
  trainPts: Point[] = [];
  testPts: Point[] = [];
  train: Sample[] = [];
  test: Sample[] = [];
  net!: Network;
  epoch = 0;
  lossTrain = 0;
  lossTest = 0;
  history: { train: number; test: number }[] = [];
  private rnd: () => number = Math.random;
  private order = new Int32Array(0);

  constructor(config: LabConfig, customPoints?: Point[]) {
    this.config = { ...config, features: [...config.features], hidden: [...config.hidden] };
    this.setData(customPoints);
  }

  /** Vuelve a generar los datos (o usa los dibujados) y reinicia la red. */
  setData(customPoints?: Point[]): void {
    const c = this.config;
    this.points = c.dataset === 'dibujo' ? [...(customPoints ?? [])] : generate(c.dataset, POINTS, c.noise, c.dataSeed);
    const s = split(this.points, c.ratio, c.dataSeed);
    this.trainPts = s.train;
    this.testPts = s.test;
    this.reset();
  }

  /** Red nueva con los pesos iniciales de la semilla; los datos no cambian. */
  reset(): void {
    const c = this.config;
    this.train = toSamples(this.trainPts, c.features);
    this.test = toSamples(this.testPts, c.features);
    this.net = new Network({ inputs: c.features.length, hidden: c.hidden, activation: c.activation, seed: c.seed });
    this.rnd = mulberry32(c.seed ^ 0x5bd1e995);
    this.order = new Int32Array(this.train.length);
    this.epoch = 0;
    this.history = [];
    this.measure();
  }

  /** Añade un punto dibujado sin reiniciar la red, para ver cómo reacciona. */
  addPoint(p: Point, toTest: boolean): void {
    this.points.push(p);
    const s = { x: featurize(this.config.features, p.x, p.y), y: p.c };
    if (toTest) {
      this.testPts.push(p);
      this.test.push(s);
    } else {
      this.trainPts.push(p);
      this.train.push(s);
      this.order = new Int32Array(this.train.length);
    }
    this.measure();
  }

  measure(): void {
    this.lossTrain = this.net.loss(this.train);
    this.lossTest = this.test.length ? this.net.loss(this.test) : this.lossTrain;
  }

  step(record = true): void {
    if (this.train.length === 0) return;
    trainEpoch(this.net, this.train, trainParams(this.config), this.rnd, this.order);
    this.epoch++;
    this.measure();
    if (record) {
      this.history.push({ train: this.lossTrain, test: this.lossTest });
      if (this.history.length > 600) this.history.splice(0, this.history.length - 600);
    }
  }
}
