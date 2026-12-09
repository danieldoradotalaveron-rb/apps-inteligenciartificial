// Perceptrón multicapa con retropropagación, escrito a mano.
// Sin dependencias: lo usan el cliente (entrenamiento en vivo), el servidor
// (comprobar los intentos del reto) y las pruebas.
//
// Salida: una neurona con sigmoide, pérdida de entropía cruzada binaria.
// Pesos en arrays planos para que el bucle de entrenamiento no cree objetos.

import { mulberry32 } from './rng.ts';

export type Activation = 'relu' | 'tanh' | 'sigmoid' | 'linear';
export type Regularization = 'none' | 'L1' | 'L2';

export const ACTIVATIONS: Activation[] = ['relu', 'tanh', 'sigmoid', 'linear'];

export interface NetSpec {
  inputs: number;
  hidden: number[];
  activation: Activation;
  seed: number;
}

export interface TrainParams {
  lr: number;
  reg: Regularization;
  regRate: number;
  batch: number;
}

export interface Sample {
  x: number[];
  y: number; // 0 o 1
}

const EPS = 1e-7;

export function act(kind: Activation, z: number): number {
  switch (kind) {
    case 'relu':
      return z > 0 ? z : 0;
    case 'tanh':
      return Math.tanh(z);
    case 'sigmoid':
      return 1 / (1 + Math.exp(-z));
    default:
      return z;
  }
}

/** Derivada de la activación expresada con la salida a (y z para ReLU). */
export function dact(kind: Activation, z: number, a: number): number {
  switch (kind) {
    case 'relu':
      return z > 0 ? 1 : 0;
    case 'tanh':
      return 1 - a * a;
    case 'sigmoid':
      return a * (1 - a);
    default:
      return 1;
  }
}

export class Network {
  readonly sizes: number[];
  readonly activation: Activation;
  /** W[l][j * nIn + i]: peso de la neurona i de la capa l a la j de la capa l+1. */
  readonly W: Float64Array[];
  readonly b: Float64Array[];
  /** Gradientes acumulados del lote. */
  readonly gW: Float64Array[];
  readonly gb: Float64Array[];
  /** Último cambio aplicado a cada peso (para que la vista los haga vibrar). */
  readonly dW: Float64Array[];
  /** Preactivaciones y salidas del último paso hacia delante. z[0] no se usa; a[0] son las entradas. */
  readonly z: Float64Array[];
  readonly a: Float64Array[];
  private readonly delta: Float64Array[];

  constructor(spec: NetSpec) {
    this.sizes = [spec.inputs, ...spec.hidden, 1];
    this.activation = spec.activation;
    const rnd = mulberry32(spec.seed);
    this.W = [];
    this.b = [];
    this.gW = [];
    this.gb = [];
    this.dW = [];
    this.z = [];
    this.a = [];
    this.delta = [];
    for (let l = 0; l < this.sizes.length; l++) {
      const n = this.sizes[l];
      this.z.push(new Float64Array(n));
      this.a.push(new Float64Array(n));
      this.delta.push(new Float64Array(n));
    }
    for (let l = 0; l < this.sizes.length - 1; l++) {
      const nIn = this.sizes[l];
      const nOut = this.sizes[l + 1];
      const w = new Float64Array(nIn * nOut);
      // Inicialización de Xavier (uniforme); la escala tiene en cuenta entrada y salida.
      const lim = Math.sqrt(6 / (nIn + nOut));
      for (let k = 0; k < w.length; k++) w[k] = (rnd() * 2 - 1) * lim;
      this.W.push(w);
      const bias = new Float64Array(nOut);
      for (let k = 0; k < nOut; k++) bias[k] = 0.1 * (rnd() * 2 - 1);
      this.b.push(bias);
      this.gW.push(new Float64Array(nIn * nOut));
      this.gb.push(new Float64Array(nOut));
      this.dW.push(new Float64Array(nIn * nOut));
    }
  }

  get layers(): number {
    return this.sizes.length;
  }

  /** Paso hacia delante. Devuelve la probabilidad de la clase 1. */
  forward(x: ArrayLike<number>): number {
    const L = this.sizes.length;
    const a0 = this.a[0];
    for (let i = 0; i < a0.length; i++) a0[i] = x[i];
    for (let l = 0; l < L - 1; l++) {
      const nIn = this.sizes[l];
      const nOut = this.sizes[l + 1];
      const w = this.W[l];
      const bias = this.b[l];
      const ain = this.a[l];
      const zout = this.z[l + 1];
      const aout = this.a[l + 1];
      const last = l === L - 2;
      for (let j = 0; j < nOut; j++) {
        let s = bias[j];
        const off = j * nIn;
        for (let i = 0; i < nIn; i++) s += w[off + i] * ain[i];
        zout[j] = s;
        aout[j] = last ? 1 / (1 + Math.exp(-s)) : act(this.activation, s);
      }
    }
    return this.a[L - 1][0];
  }

  /** Paso hacia atrás para una muestra; suma gradientes a gW y gb. Devuelve su pérdida. */
  backward(x: ArrayLike<number>, y: number): number {
    const p = this.forward(x);
    const L = this.sizes.length;
    // Con sigmoide y entropía cruzada, dL/dz de la salida es p - y.
    this.delta[L - 1][0] = p - y;
    for (let l = L - 2; l >= 0; l--) {
      const nIn = this.sizes[l];
      const nOut = this.sizes[l + 1];
      const w = this.W[l];
      const g = this.gW[l];
      const gbias = this.gb[l];
      const dout = this.delta[l + 1];
      const ain = this.a[l];
      for (let j = 0; j < nOut; j++) {
        const d = dout[j];
        gbias[j] += d;
        const off = j * nIn;
        for (let i = 0; i < nIn; i++) g[off + i] += d * ain[i];
      }
      if (l > 0) {
        const din = this.delta[l];
        const zin = this.z[l];
        for (let i = 0; i < nIn; i++) {
          let s = 0;
          for (let j = 0; j < nOut; j++) s += w[j * nIn + i] * dout[j];
          din[i] = s * dact(this.activation, zin[i], ain[i]);
        }
      }
    }
    const pc = Math.min(1 - EPS, Math.max(EPS, p));
    return -(y * Math.log(pc) + (1 - y) * Math.log(1 - pc));
  }

  zeroGrad(): void {
    for (const g of this.gW) g.fill(0);
    for (const g of this.gb) g.fill(0);
  }

  /** Aplica el gradiente medio del lote más la regularización (solo a pesos, no a sesgos). */
  apply(count: number, p: TrainParams): void {
    const inv = 1 / count;
    for (let l = 0; l < this.W.length; l++) {
      const w = this.W[l];
      const g = this.gW[l];
      const d = this.dW[l];
      for (let k = 0; k < w.length; k++) {
        let grad = g[k] * inv;
        if (p.reg === 'L2') grad += p.regRate * w[k];
        else if (p.reg === 'L1') grad += p.regRate * Math.sign(w[k]);
        const before = w[k];
        let next = before - p.lr * grad;
        // L1 lleva a cero de verdad: si cruza el cero por la penalización, se queda en cero.
        if (p.reg === 'L1' && before !== 0 && Math.sign(next) !== Math.sign(before)) next = 0;
        w[k] = next;
        d[k] = next - before;
      }
      const bias = this.b[l];
      const gb = this.gb[l];
      for (let k = 0; k < bias.length; k++) bias[k] -= p.lr * gb[k] * inv;
    }
  }

  /** Pérdida media (entropía cruzada) sobre un conjunto, sin tocar gradientes. */
  loss(data: Sample[]): number {
    if (data.length === 0) return 0;
    let s = 0;
    for (const d of data) {
      const p = Math.min(1 - EPS, Math.max(EPS, this.forward(d.x)));
      s += -(d.y * Math.log(p) + (1 - d.y) * Math.log(1 - p));
    }
    return s / data.length;
  }

  accuracy(data: Sample[]): number {
    if (data.length === 0) return 0;
    let ok = 0;
    for (const d of data) if (this.forward(d.x) >= 0.5 === (d.y === 1)) ok++;
    return ok / data.length;
  }

  /** ¿Se ha desbocado? (pesos infinitos o NaN por una tasa demasiado alta) */
  broken(): boolean {
    for (const w of this.W) for (let k = 0; k < w.length; k++) if (!Number.isFinite(w[k])) return true;
    return false;
  }

  hiddenNeurons(): number {
    let n = 0;
    for (let l = 1; l < this.sizes.length - 1; l++) n += this.sizes[l];
    return n;
  }
}

/**
 * Entrena una época: baraja el conjunto con el generador dado y recorre lotes.
 * El orden depende solo del generador, así que una misma semilla da el mismo
 * resultado en el cliente y en el servidor.
 */
export function trainEpoch(net: Network, train: Sample[], p: TrainParams, rnd: () => number, order: Int32Array = new Int32Array(train.length)): void {
  const n = train.length;
  if (n === 0) return;
  if (order.length !== n) order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    const t = order[i];
    order[i] = order[j];
    order[j] = t;
  }
  const bs = Math.max(1, Math.min(n, Math.round(p.batch)));
  for (let start = 0; start < n; start += bs) {
    const end = Math.min(n, start + bs);
    net.zeroGrad();
    for (let k = start; k < end; k++) {
      const s = train[order[k]];
      net.backward(s.x, s.y);
    }
    net.apply(end - start, p);
  }
}
