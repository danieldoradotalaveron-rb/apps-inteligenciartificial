import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Network, ACTIVATIONS } from '../src/core/nn.ts';
import type { Sample } from '../src/core/nn.ts';
import { DEFAULT_CONFIG, Trainer } from '../src/core/lab.ts';
import { generate, split } from '../src/core/data.ts';

// Pérdida de una muestra sin tocar gradientes.
function lossOf(net: Network, s: Sample): number {
  const p = Math.min(1 - 1e-7, Math.max(1e-7, net.forward(s.x)));
  return -(s.y * Math.log(p) + (1 - s.y) * Math.log(1 - p));
}

for (const activation of ACTIVATIONS) {
  test(`gradientes analíticos = numéricos (${activation})`, () => {
    const net = new Network({ inputs: 3, hidden: [5, 4, 3], activation, seed: 42 });
    const batch: Sample[] = [
      { x: [0.3, -1.2, 0.8], y: 1 },
      { x: [-0.7, 0.4, 1.5], y: 0 },
      { x: [1.1, 0.9, -0.2], y: 1 },
    ];
    net.zeroGrad();
    for (const s of batch) net.backward(s.x, s.y);
    const total = () => batch.reduce((acc, s) => acc + lossOf(net, s), 0);
    const h = 1e-6;
    let checked = 0;
    for (let l = 0; l < net.W.length; l++) {
      for (let k = 0; k < net.W[l].length; k++) {
        const orig = net.W[l][k];
        net.W[l][k] = orig + h;
        const up = total();
        net.W[l][k] = orig - h;
        const down = total();
        net.W[l][k] = orig;
        const num = (up - down) / (2 * h);
        const ana = net.gW[l][k];
        // ReLU no es derivable en 0: con estos valores ninguna z cae justo ahí.
        assert.ok(Math.abs(num - ana) <= 1e-5 + 1e-4 * Math.abs(num), `W[${l}][${k}] num ${num} ana ${ana}`);
        checked++;
      }
      for (let k = 0; k < net.b[l].length; k++) {
        const orig = net.b[l][k];
        net.b[l][k] = orig + h;
        const up = total();
        net.b[l][k] = orig - h;
        const down = total();
        net.b[l][k] = orig;
        const num = (up - down) / (2 * h);
        assert.ok(Math.abs(num - net.gb[l][k]) <= 1e-5 + 1e-4 * Math.abs(num), `b[${l}][${k}]`);
        checked++;
      }
    }
    assert.ok(checked > 50);
  });
}

test('XOR de cuatro puntos: una capa de 4 tanh lo aprende', () => {
  const data: Sample[] = [
    { x: [0, 0], y: 0 },
    { x: [0, 1], y: 1 },
    { x: [1, 0], y: 1 },
    { x: [1, 1], y: 0 },
  ];
  const net = new Network({ inputs: 2, hidden: [4], activation: 'tanh', seed: 3 });
  for (let e = 0; e < 3000; e++) {
    net.zeroGrad();
    for (const s of data) net.backward(s.x, s.y);
    net.apply(4, { lr: 0.5, reg: 'none', regRate: 0, batch: 4 });
  }
  assert.equal(net.accuracy(data), 1);
  assert.ok(net.loss(data) < 0.05, `pérdida ${net.loss(data)}`);
});

test('conjunto XOR del laboratorio converge con x1, x2 y una capa', () => {
  const t = new Trainer({ ...DEFAULT_CONFIG, dataset: 'xor', hidden: [6], activation: 'tanh', lr: 0.1 });
  for (let e = 0; e < 300; e++) t.step();
  assert.ok(t.net.accuracy(t.test) > 0.95, `acierto ${t.net.accuracy(t.test)}`);
  assert.ok(t.lossTest < 0.15, `pérdida ${t.lossTest}`);
});

test('el círculo converge con la red por defecto', () => {
  const t = new Trainer({ ...DEFAULT_CONFIG, lr: 0.1 });
  for (let e = 0; e < 300; e++) t.step();
  assert.ok(t.net.accuracy(t.test) > 0.97, `acierto ${t.net.accuracy(t.test)}`);
  assert.ok(t.lossTest < 0.1, `pérdida ${t.lossTest}`);
});

test('el círculo con x1² y x2² se resuelve sin capas ocultas', () => {
  const t = new Trainer({ ...DEFAULT_CONFIG, features: ['x1sq', 'x2sq'], hidden: [], lr: 0.3 });
  for (let e = 0; e < 300; e++) t.step();
  assert.ok(t.net.accuracy(t.test) > 0.97);
});

test('una red lineal no puede con XOR', () => {
  const t = new Trainer({ ...DEFAULT_CONFIG, dataset: 'xor', hidden: [8, 8], activation: 'linear', lr: 0.03 });
  for (let e = 0; e < 200; e++) t.step();
  assert.ok(t.net.accuracy(t.test) < 0.75);
});

test('misma semilla, mismo entrenamiento', () => {
  const a = new Trainer({ ...DEFAULT_CONFIG, dataset: 'espiral' });
  const b = new Trainer({ ...DEFAULT_CONFIG, dataset: 'espiral' });
  for (let e = 0; e < 20; e++) {
    a.step();
    b.step();
  }
  assert.equal(a.lossTest, b.lossTest);
});

test('L1 deja pesos exactamente a cero', () => {
  const t = new Trainer({ ...DEFAULT_CONFIG, features: ['x1', 'x2', 'x1sq', 'x2sq', 'x1x2', 'sinx1', 'sinx2'], hidden: [8], reg: 'L1', regRate: 0.01, lr: 0.03 });
  for (let e = 0; e < 200; e++) t.step();
  const zeros = t.net.W[0].filter((w) => w === 0).length;
  assert.ok(zeros > 5, `ceros ${zeros}`);
});

test('datos: tamaños, dominio y reparto', () => {
  for (const id of ['circulo', 'xor', 'espiral', 'nubes'] as const) {
    const pts = generate(id, 300, 0.2, 5);
    assert.equal(pts.length, 300);
    assert.ok(pts.every((p) => Math.abs(p.x) <= 6 && Math.abs(p.y) <= 6));
    const ones = pts.filter((p) => p.c === 1).length;
    assert.ok(ones > 90 && ones < 210, `${id} clase 1: ${ones}`);
    const s = split(pts, 0.7, 5);
    assert.equal(s.train.length, 210);
    assert.equal(s.test.length, 90);
  }
});
