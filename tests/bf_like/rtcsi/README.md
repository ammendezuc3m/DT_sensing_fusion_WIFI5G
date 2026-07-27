# BF-like round-trip CSI Doppler

Este experimento combina dos ideas:

- **RTCSI:** PC2 envía una petición, PC3 estima `H_AB` y responde tras un
  retardo fijo medido con el reloj del B210. PC2 estima `H_BA`. Spark empareja
  ambas medidas por el índice de ronda y calcula `H_RT = H_AB * H_BA`. La fase
  debida al CFO aparece con signo opuesto y se cancela aproximadamente.
- **CARM:** sobre las 52 subportadoras de `H_RT` se calcula potencia, se elimina
  la componente estática, se combinan las variaciones correlacionadas mediante
  PCA y se obtiene un espectrograma. También se mantiene el espectrograma
  complejo RTCSI, que ofrece información de signo que CARM no tenía.

No se modifica el transmisor/receptor de beacon ni el BF Doppler
unidireccional.

## Conexiones

Cada B210 utiliza una sola antena para transmitir y recibir. Por tanto, la
antena debe estar físicamente conectada al puerto **TX/RX** en ambos equipos.

- PC2, serial `CHANGE_ME_USRP_SERIAL`: iniciador.
- PC3, serial `CHANGE_ME_USRP_SERIAL`: respondedor.
- Frecuencia: 2.462 GHz.
- Separación inicial: 2 m, misma altura y polarización.

Es un enlace biestático de dos nodos, no un radar monostático. La salida
`path_length_speed_mps = lambda * |f_D|` es geométricamente correcta. La salida
`monostatic_equivalent_speed_mps = lambda * |f_D| / 2` solo es una referencia;
para convertirla en velocidad corporal real hay que introducir la geometría
TX-persona-RX.

## Secuencia recomendada

Primero, con la zona totalmente quieta:

```bash
cd <modulos_rx_tx-checkout>

PYTHONPATH=. /usr/bin/python3 \
  tests/bf_like/rtcsi/run_bf_rtcsi_capture.py \
  --purpose empty-calibration \
  --duration-s 30 \
  --round-period-ms 20 \
  --response-delay-ms 15
```

El comando imprime el directorio de captura. La calibración queda en:

```text
<CAPTURE>/analysis/empty-calibration.json
```

Después, caminar entre las antenas durante una segunda captura:

```bash
cd <modulos_rx_tx-checkout>

CAL="/srv/sync-experiments/bf-rtcsi-captures/<CAPTURA_VACIA>/analysis/empty-calibration.json"

PYTHONPATH=. /usr/bin/python3 \
  tests/bf_like/rtcsi/run_bf_rtcsi_capture.py \
  --purpose motion-check \
  --duration-s 30 \
  --round-period-ms 20 \
  --response-delay-ms 15 \
  --calibration "$CAL"
```

Resultados principales:

- `analysis/time-doppler.png`: arriba RTCSI complejo; abajo potencia+PCA CARM.
- `analysis/summary.json`: recepción, pares válidos y estabilidad de fase.
- `analysis/motion-decisions.jsonl`: decisión por ventana.
- `analysis/spectrogram.jsonl`: espectros y velocidades por ventana.
- `forward-decoded.jsonl` y `reverse-decoded.jsonl`: CSI direccional
  decodificado.
- `forward.cf32`, `reverse.cf32` y sus JSONL homónimos: ventanas IQ y metadatos
  originales, conservados para poder repetir el procesado offline.

## Implementación aislada

El lanzador anterior usa únicamente la ruta experimental:

- `tests/bf_like/rtcsi_cpp/alb_bf_rtcsi_tdd.cpp`;
- `src/python/bf_sensing/rtcsi_waveform_bank.py`;
- `src/python/bf_sensing/rtcsi_decode_cpp_capture.py`;
- `src/python/bf_sensing/rtcsi_analysis.py`;
- `src/python/bf_sensing/rtcsi_analyze.py`.

No llama ni modifica el TX/RX de beacon ni el BF unidireccional. Genera un
banco de tramas propio dentro de cada captura. PC2 inicia cada ronda y PC3
responde en half-duplex únicamente cuando detecta una petición real. Spark
espera a que ambos procesos indiquen `READY`, arma ambos nodos mediante
archivos locales en `/tmp` y les entrega un inicio UTC común. Esa referencia
solo limita la búsqueda a la ronda correcta; las ventanas finales se abren
con el evento detectado por RF. Antes de aceptar una petición, PC3 comprueba
la coherencia de canal entre sus ocho BF-LTF. El umbral validado (0.75)
separa las tramas propias del tráfico legacy ambiental; este último puede
compartir L-STF/L-LTF, pero no los ocho training fields Golay coherentes.
En PC3 cada burst de respuesta contiene 200 us de
ceros antes de la trama y 50 us después: esa guarda permite que el conmutador
del puerto `TX/RX` se estabilice antes del STF.

El decodificador infiere el desfase global de rondas a partir de los códigos
BF-LTF fiables y aplica ese consenso a las demás capturas que tienen un
preámbulo completo válido. El código auxiliar queda registrado como
`round_code_verified`; un código auxiliar ruidoso no elimina una CSI válida.
El espectro se calcula directamente sobre las rondas recibidas y sus tiempos;
no se inventan muestras para los paquetes perdidos. El valor por defecto de
`minimum_received_fraction` es 0.55 y queda guardado en cada ventana.

La validación completa de 30 s dejó 1500 peticiones, 1340 respuestas BF
verificadas, 1293 CSI de ida, 1182 CSI de vuelta y 1134 pares (75.6 %).
El verificador rechazó además 470 candidatos ambientales. Las 138 ventanas
del espectrograma fueron analizables. Esto comprueba la integridad de la
cadena; la sensibilidad se valida comparando una captura vacía independiente
con otra en la que una persona camina.

## Criterio antes de interpretar Doppler

Una captura solo demuestra RTCSI útil si:

1. hay suficientes rondas emparejadas;
2. el respondedor informa cero `tx_time_errors` y cero `tx_underflows`;
3. la dispersión de los incrementos de fase de `H_RT` mejora respecto a
   `H_AB` y `H_BA` en la captura vacía;
4. el espectrograma vacío no contiene una cresta estable que también aparezca
   cuando nadie se mueve.

La configuración validada en hardware es periodo de 20 ms, respuesta nominal
a 15 ms, TX 76 dB, RX PC3 60 dB y RX PC2 35 dB. No se debe reducir a 10 ms
hasta medir de nuevo la guarda, el turnaround y la densidad de pares.
