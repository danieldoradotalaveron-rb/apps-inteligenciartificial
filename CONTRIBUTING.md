# Cómo contribuir

## 1. La idea
Antes de programar, cuenta la idea en **#apps-de-la-comunidad** del Discord: qué hace, para quién y por qué encaja en una comunidad de IA. Así no se duplica trabajo y se puede ayudar desde el principio.

## 2. Prepararte
- Node.js 22 o superior y una cuenta de Reddit.
- Instala la herramienta de Reddit: `npm install -g devvit` y entra con `devvit login`.
- Crea un subreddit privado de pruebas para ti (por ejemplo `r/tu_nombre_dev`): ahí puedes instalar versiones sin revisión.

## 3. Programar
```
cp -r plantilla apps/mi-app
cd apps/mi-app
npm install
# cambia "name" en devvit.json por uno único (3–20 caracteres: minúsculas, números y guiones)
npm run check
npx devvit upload                 # la primera vez te pide crear la app en developers.reddit.com
npx devvit install tu_nombre_dev  # instálala en tu subreddit de pruebas
```
La plantilla trae un cliente (lo que se ve en el post), un servidor mínimo con un contador en Redis y un menú de moderación para crear el post. Mira `apps/red-neuronal` como ejemplo completo.

## 4. Reglas para que se pueda instalar
- **Datos**: guarda lo mínimo. Si guardas nombres de usuario, que caduquen (la red neuronal los borra a los 30 días) y dilo en el README de tu app.
- **Sin servicios externos** salvo que se hable antes; nada de rastreo ni anuncios.
- **Permisos**: pide solo los que uses.
- **README.md** en la carpeta de tu app, en inglés y explicado en llano (Reddit lo exige para revisar): qué hace, cómo se instala, cómo se usa y qué datos guarda.
- **Pruebas**: `npm run check` tiene que pasar. Si tu app tiene lógica (cálculos, puntuaciones), añade tests.
- **En español** la interfaz, y que funcione bien en el móvil, que es donde se abre Reddit.

## 5. Pull request
Abre la pull request con:
- qué hace la app y una captura o un vídeo corto;
- el enlace a un post de prueba en tu subreddit, si puedes;
- qué datos guarda y qué permisos pide.

La revisamos en abierto. Cuando esté lista, un moderador de r/InteligenciArtificial la publica desde su cuenta (Reddit revisa cada app que crea posts antes de dejarla instalar) y la instala en el subreddit, con tu nombre en el post y en el README.
