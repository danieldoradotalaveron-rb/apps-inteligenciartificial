#!/bin/sh
# Capturas en móvil (390 px de ancho, pantalla de 2x) con Chromium sin ventana.
# Uso: scripts/capturas.sh nombre "fragmento" [alto]
out="$(pwd)/capturas/$1.png"
timeout 60 nice -n 19 chromium --headless=new --disable-gpu --hide-scrollbars --window-size=390,${3:-844} --force-device-scale-factor=2 --virtual-time-budget=${4:-3000} --screenshot="$out" "http://localhost:5178/${5:-index.html}#$2" >/dev/null 2>&1
echo "$out"
