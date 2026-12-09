// Cliente: lo que se ve dentro del post. Aquí va tu app (canvas, simulador, herramienta…).
// El contador se guarda en el servidor (Redis) para todo el subreddit, como ejemplo de datos compartidos.
const cuenta = document.getElementById('cuenta')!;
const boton = document.getElementById('boton')!;
async function pide(metodo: 'GET' | 'POST') {
  const r = await fetch('/api/contador', { method: metodo });
  cuenta.textContent = String((await r.json()).total);
}
boton.addEventListener('click', () => void pide('POST'));
void pide('GET');
