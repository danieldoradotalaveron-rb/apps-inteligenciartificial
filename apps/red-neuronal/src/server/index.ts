// Servidor del laboratorio. Dos cosas:
// - crear el post interactivo (menú de moderación; y, solo en el subreddit de
//   pruebas, al instalar);
// - el reto del día: devuelve el ranking y comprueba cada intento repitiendo el
//   entrenamiento antes de apuntarlo.
//
// En Redis solo se guarda, por reto y día, el nombre de usuario con sus
// neuronas, épocas y la forma de la red. Caduca a los 30 días.
import { getRequestListener } from '@hono/node-server';
import { Hono } from 'hono';
import { context, createServer, getServerPort, reddit, redis } from '@devvit/web/server';
import type { TriggerResponse, UiResponse } from '@devvit/web/shared';
import { challengeFor, scoreOf, verifyAttempt } from '../core/challenge.ts';
import type { Challenge } from '../core/challenge.ts';

const TEST_SUB = 'ai_harness_dev';
const KEEP_SECONDS = 30 * 86_400;

const app = new Hono();

const boardKey = (date: string, ch: Challenge) => `reto:${date}:${ch.id}`;
const detailKey = (date: string, ch: Challenge) => `retod:${date}:${ch.id}`;

interface Entry {
  user: string;
  neurons: number;
  epochs: number;
  shape: number[];
  activation: string;
}

async function board(date: string, ch: Challenge, user: string | undefined) {
  const rows = await redis.zRange(boardKey(date, ch), 0, 9, { by: 'rank' });
  const top: Entry[] = [];
  for (const r of rows) {
    const raw = await redis.hGet(detailKey(date, ch), r.member);
    if (!raw) continue;
    try {
      top.push({ user: r.member, ...(JSON.parse(raw) as Omit<Entry, 'user'>) });
    } catch {
      // Una fila rota no tumba el ranking.
    }
  }
  let mine: (Entry & { rank: number }) | null = null;
  if (user) {
    const rank = await redis.zRank(boardKey(date, ch), user);
    const raw = rank !== undefined ? await redis.hGet(detailKey(date, ch), user) : undefined;
    if (rank !== undefined && raw) mine = { user, rank: rank + 1, ...(JSON.parse(raw) as Omit<Entry, 'user'>) };
  }
  const total = await redis.zCard(boardKey(date, ch));
  return { top, mine, total };
}

app.get('/api/reto', async (c) => {
  const { date, challenge } = challengeFor(new Date());
  const user = await reddit.getCurrentUsername().catch(() => undefined);
  try {
    return c.json({ date, challenge, user: user ?? null, ...(await board(date, challenge, user)) });
  } catch (err) {
    console.error(`[reto] ${String(err).slice(0, 200)}`);
    return c.json({ date, challenge, user: user ?? null, top: [], mine: null, total: 0 });
  }
});

app.post('/api/reto', async (c) => {
  const user = await reddit.getCurrentUsername().catch(() => undefined);
  if (!user) return c.json({ ok: false, reason: 'Entra con tu cuenta de Reddit para apuntarte.' }, 401);
  const body = await c.req.json<{ date?: string; challengeId?: string; config?: unknown; epochs?: unknown }>().catch(() => null);
  const { date, challenge } = challengeFor(new Date());
  if (!body || body.challengeId !== challenge.id || body.date !== date) return c.json({ ok: false, reason: 'El reto ha cambiado de día. Recarga y vuelve a probar.' }, 409);
  // Un intento cada 8 segundos por persona: repetirlo cuesta tiempo de servidor.
  if (await redis.get(`rl:${user}`)) return c.json({ ok: false, reason: 'Espera unos segundos entre intentos.' }, 429);
  await redis.set(`rl:${user}`, '1', { expiration: new Date(Date.now() + 8000) });
  const v = verifyAttempt(body.config, body.epochs, challenge);
  if (!v.ok) return c.json({ ok: false, reason: `No se ha podido comprobar: ${v.reason}.` }, 422);
  const cfg = body.config as { hidden: number[]; activation: string };
  const score = scoreOf(v.neurons, v.epochs);
  const prev = await redis.zScore(boardKey(date, challenge), user);
  let improved = false;
  if (prev === undefined || score < prev) {
    improved = true;
    await redis.zAdd(boardKey(date, challenge), { member: user, score });
    await redis.hSet(detailKey(date, challenge), { [user]: JSON.stringify({ neurons: v.neurons, epochs: v.epochs, shape: cfg.hidden, activation: cfg.activation }) });
    await redis.expire(boardKey(date, challenge), KEEP_SECONDS);
    await redis.expire(detailKey(date, challenge), KEEP_SECONDS);
  }
  return c.json({ ok: true, improved, neurons: v.neurons, epochs: v.epochs, ...(await board(date, challenge, user)) });
});

async function createPost(): Promise<string> {
  const sub = context.subredditName;
  if (!sub) throw new Error('sin subreddit');
  const post = await reddit.submitCustomPost({
    subredditName: sub,
    title: `Os presentamos el simulador oficial de redes neuronales de la comunidad de r/${sub}`,
    entry: 'default',
    textFallback: { text: 'Simulador interactivo de redes neuronales. Ábrelo en la app de Reddit o en reddit.com para usarlo.' },
  });
  return post.permalink;
}

app.post('/internal/menu/crear', async (c) => {
  try {
    const permalink = await createPost();
    return c.json<UiResponse>({ showToast: { text: 'Post del laboratorio creado.', appearance: 'success' }, navigateTo: `https://www.reddit.com${permalink}` });
  } catch (err) {
    return c.json<UiResponse>({ showToast: { text: `No se pudo crear: ${String(err).slice(0, 120)}`, appearance: 'neutral' } });
  }
});

// Solo en el subreddit de pruebas: al instalar, deja un post listo para probar.
app.post('/internal/triggers/install', async (c) => {
  try {
    if (context.subredditName?.toLowerCase() === TEST_SUB) await createPost();
  } catch (err) {
    console.error(`[install] ${String(err).slice(0, 200)}`);
  }
  return c.json<TriggerResponse>({ status: 'ok' });
});

const server = createServer(getRequestListener(app.fetch));
server.on('error', (err) => console.error(`server error; ${err.stack}`));
server.listen(getServerPort());
