// Construye el servidor (CommonJS para Devvit) y el cliente (dos páginas: el
// avance que se ve en el feed y el laboratorio a pantalla completa).
import { build } from 'esbuild';
import { cpSync, mkdirSync, rmSync } from 'node:fs';

rmSync('dist', { recursive: true, force: true });
mkdirSync('dist/client', { recursive: true });
cpSync('public', 'dist/client', { recursive: true });

await build({
  entryPoints: ['src/server/index.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  target: 'node22',
  outfile: 'dist/server/index.cjs',
  logLevel: 'warning',
});

await build({
  entryPoints: { lab: 'src/client/main.ts', splash: 'src/client/splash.ts' },
  bundle: true,
  platform: 'browser',
  format: 'esm',
  target: 'es2020',
  minify: true,
  outdir: 'dist/client',
  logLevel: 'warning',
});
console.log('build ok');
