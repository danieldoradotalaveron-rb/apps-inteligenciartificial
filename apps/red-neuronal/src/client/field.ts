// Lo que «ve» cada neurona: su salida en cada punto de una rejilla G×G.
// Se calcula de una pasada para toda la red y luego se suaviza hacia el valor
// nuevo, para que la frontera cambie sin saltos.

import { DOMAIN, featureValue } from '../core/data.ts';
import type { FeatureId } from '../core/data.ts';
import type { Network } from '../core/nn.ts';

export class Fields {
  readonly G: number;
  /** target[l][j] y shown[l][j]: rejillas con valores en [-1, 1]. l = 0 son las entradas. */
  target: Float32Array[][] = [];
  shown: Float32Array[][] = [];
  private shapeKey = '';
  private xs: Float32Array;
  private feat: number[] = [];
  /** Máximo absoluto por neurona (para normalizar ReLU y lineal). */
  private scale: number[][] = [];

  constructor(G: number) {
    this.G = G;
    this.xs = new Float32Array(G);
    for (let i = 0; i < G; i++) this.xs[i] = -DOMAIN + ((i + 0.5) / G) * 2 * DOMAIN;
  }

  /** Recalcula los objetivos. snap = true copia sin suavizar (tras un reinicio). */
  compute(net: Network, features: FeatureId[], snap = false): void {
    const G = this.G;
    const sizes = net.sizes;
    const key = sizes.join(',') + '|' + features.join(',');
    if (key !== this.shapeKey) {
      this.shapeKey = key;
      this.target = sizes.map((n) => Array.from({ length: n }, () => new Float32Array(G * G)));
      this.shown = sizes.map((n) => Array.from({ length: n }, () => new Float32Array(G * G)));
      this.scale = sizes.map((n) => new Array(n).fill(1));
      snap = true;
    }
    const L = sizes.length;
    const raw = net.a;
    const maxAbs = sizes.map((n) => new Float64Array(n));
    for (let r = 0; r < G; r++) {
      const y = -this.xs[r]; // fila 0 arriba = y alto
      for (let c = 0; c < G; c++) {
        const x = this.xs[c];
        for (let i = 0; i < features.length; i++) this.feat[i] = featureValue(features[i], x, y);
        net.forward(this.feat);
        const k = r * G + c;
        for (let l = 0; l < L; l++) {
          const a = raw[l];
          const t = this.target[l];
          const m = maxAbs[l];
          for (let j = 0; j < a.length; j++) {
            const v = a[j];
            t[j][k] = v;
            const av = Math.abs(v);
            if (av > m[j]) m[j] = av;
          }
        }
      }
    }
    // Pasar todo a [-1, 1] según la activación de cada capa.
    for (let l = 0; l < L; l++) {
      const out = l === L - 1;
      for (let j = 0; j < sizes[l]; j++) {
        const t = this.target[l][j];
        if (out || (l > 0 && net.activation === 'sigmoid')) {
          for (let k = 0; k < t.length; k++) t[k] = t[k] * 2 - 1;
        } else if (l === 0 || net.activation === 'relu' || net.activation === 'linear') {
          // Escala suavizada en el tiempo para que no parpadee.
          const s = this.scale[l][j];
          const want = Math.max(1e-6, maxAbs[l][j]);
          const sc = snap ? want : s + (want - s) * 0.2;
          this.scale[l][j] = sc;
          const inv = 1 / sc;
          // ReLU queda en [0, 1]: apagada es negro, encendida es cian.
          for (let k = 0; k < t.length; k++) t[k] = Math.max(-1, Math.min(1, t[k] * inv));
        }
      }
    }
    if (snap) for (let l = 0; l < L; l++) for (let j = 0; j < sizes[l]; j++) this.shown[l][j].set(this.target[l][j]);
  }

  /** Acerca lo mostrado al objetivo. Devuelve cuánto se ha movido (para saber si hace falta repintar). */
  ease(rate: number): number {
    let moved = 0;
    for (let l = 0; l < this.shown.length; l++) {
      for (let j = 0; j < this.shown[l].length; j++) {
        const s = this.shown[l][j];
        const t = this.target[l][j];
        for (let k = 0; k < s.length; k++) {
          const d = t[k] - s[k];
          s[k] += d * rate;
          const ad = d < 0 ? -d : d;
          if (ad > moved) moved = ad;
        }
      }
    }
    return moved;
  }
}
