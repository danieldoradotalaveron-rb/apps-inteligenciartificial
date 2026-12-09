// Servidor mínimo: un contador compartido en Redis y el menú de moderación que crea el post.
import { getRequestListener } from '@hono/node-server';
import { Hono } from 'hono';
import { context, createServer, getServerPort, reddit, redis } from '@devvit/web/server';
import type { UiResponse } from '@devvit/web/shared';

const app = new Hono();

app.get('/api/contador', async (c) => c.json({ total: Number((await redis.get('contador')) ?? 0) }));
app.post('/api/contador', async (c) => c.json({ total: await redis.incrBy('contador', 1) }));

app.post('/internal/menu/crear', async (c) => {
  const sub = context.subredditName;
  if (!sub) return c.json<UiResponse>({ showToast: { text: 'Sin subreddit', appearance: 'neutral' } });
  const post = await reddit.submitCustomPost({ subredditName: sub, title: 'Mi app de la comunidad', entry: 'default' });
  return c.json<UiResponse>({ showToast: { text: 'Post creado', appearance: 'success' }, navigateTo: `https://www.reddit.com${post.permalink}` });
});

const server = createServer(getRequestListener(app.fetch));
server.listen(getServerPort());
