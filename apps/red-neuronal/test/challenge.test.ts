import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CHALLENGES, applyChallenge, challengeFor, verifyAttempt } from '../src/core/challenge.ts';
import { DEFAULT_CONFIG, Trainer } from '../src/core/lab.ts';

const espiral = CHALLENGES.find((c) => c.id === 'espiral-libre')!;

test('cada día toca un reto y la fecha va en UTC', () => {
  const a = challengeFor(new Date('2026-12-09T23:30:00Z'));
  const b = challengeFor(new Date('2026-12-10T00:30:00Z'));
  assert.equal(a.date, '2026-12-09');
  assert.equal(b.date, '2026-12-10');
  assert.notEqual(a.challenge.id, b.challenge.id);
});

test('un intento real de la espiral se acepta al repetirlo', () => {
  const config = applyChallenge({ ...DEFAULT_CONFIG, features: ['x1', 'x2', 'x1sq', 'x2sq', 'x1x2', 'sinx1', 'sinx2'], hidden: [6], activation: 'relu', lr: 0.3, seed: 7 }, espiral);
  const t = new Trainer(config);
  let hit = -1;
  for (let e = 1; e <= 2000; e++) {
    t.step(false);
    if (t.lossTest < espiral.target) {
      hit = e;
      break;
    }
  }
  assert.ok(hit > 0, 'la configuración de referencia debería pasar el listón');
  const v = verifyAttempt(JSON.parse(JSON.stringify(config)), hit, espiral);
  assert.deepEqual(v, { ok: true, neurons: 6, epochs: hit });
});

test('se rechaza un intento que no llega', () => {
  const config = applyChallenge({ ...DEFAULT_CONFIG, hidden: [1], activation: 'linear' }, espiral);
  const v = verifyAttempt(config, 50, espiral);
  assert.equal(v.ok, false);
});

test('se rechazan datos cambiados, entradas no permitidas y basura', () => {
  const xy = CHALLENGES.find((c) => c.id === 'espiral-xy')!;
  const base = applyChallenge({ ...DEFAULT_CONFIG }, xy);
  assert.equal(verifyAttempt({ ...base, noise: 0.3 }, 10, xy).ok, false);
  assert.equal(verifyAttempt({ ...base, features: ['x1', 'x2', 'sinx1'] }, 10, xy).ok, false);
  assert.equal(verifyAttempt({ ...base, hidden: [9] }, 10, xy).ok, false);
  assert.equal(verifyAttempt({ ...base, hidden: [1, 1, 1, 1, 1, 1, 1] }, 10, xy).ok, false);
  assert.equal(verifyAttempt(null, 10, xy).ok, false);
  assert.equal(verifyAttempt(base, 99999, xy).ok, false);
  assert.equal(verifyAttempt({ ...base, dataset: 'dibujo' }, 10, xy).ok, false);
});
