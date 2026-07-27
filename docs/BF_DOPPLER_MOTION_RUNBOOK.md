# BF-like Doppler: detector de movimiento v1

## Objetivo y límite semántico

Esta primera versión produce únicamente:

- `NO_MOTION`: no hay movimiento RF detectable.
- `MOTION`: la energía dinámica supera el suelo calibrado.
- `INVALID`: faltan demasiadas tramas para analizar la ventana.

No es un detector de presencia. Una sala vacía y una persona perfectamente
quieta deben producir `NO_MOTION`. La detección de una persona inmóvil exige
fingerprinting, respiración u otra modalidad y queda fuera de esta versión.

No hay un modelo ML. El resultado se obtiene de forma explicable comparando
energía Doppler con una calibración vacía/estática.

## Perfil RF separado

El perfil original BF-like no se modifica. Doppler usa:

```text
configs/pipelines/bf_like_golay52_doppler_online.json
periodo TX                   10 ms
frecuencia de tiempo lento   100 Hz
Nyquist Doppler              +/-50 Hz
banda analizada              1..40 Hz
ventana                      128 tramas = 1,28 s
salto entre decisiones       25 tramas = 250 ms
CSI por trama                8 x 52 complex64
```

El transmisor Doppler genera y envía chunks con memoria acotada. No construye
un buffer de varios GB. La captura conserva:

- `features.jsonl`: CSI y metadatos por trama.
- `csi.cf32`: los 416 complejos de cada trama en binario.
- `frame-timings.jsonl` y `block-timings.jsonl`.
- contadores, `sample_offset`, CFO, SNR, potencia y tiempos RX.
- logs TX/RX, configuración efectiva y manifiesto.

## 1. Calibración vacía

Ejecutar en Spark:

```bash
cd <modulos_rx_tx-checkout>

PYTHONPATH=. /usr/bin/python3 \
  tests/bf_like/doppler/run_bf_doppler_capture.py \
  --purpose empty-calibration \
  --duration-s 30 \
  --period-ms 10 \
  --detector-threshold 0.70
```

El proceso termina solo. Los resultados quedan en:

```text
/srv/sync-experiments/bf-doppler-captures/<capture-id>/
```

La primera parte de la captura calcula el suelo vacío. El 30% final se reserva
como holdout y comprueba que la calibración no marque movimiento sobre los
mismos datos usados para construir el umbral.

El fichero reutilizable es:

```text
empty-calibration.json
```

## 2. Comprobación con una persona

Usar una calibración vacía anterior:

```bash
CAL=/srv/sync-experiments/bf-doppler-captures/<empty-id>/empty-calibration.json

cd <modulos_rx_tx-checkout>

PYTHONPATH=. /usr/bin/python3 \
  tests/bf_like/doppler/run_bf_doppler_capture.py \
  --purpose motion-check \
  --duration-s 30 \
  --period-ms 10 \
  --detector-threshold 0.70 \
  --calibration "$CAL" \
  --motion-interval 10:20 \
  --motion-interval 30:40 \
  --motion-interval 50:60
```

El comando se ejecuta desde Spark, pero el analizador se lanza por SSH en
`pc3pc4`, el mismo equipo que escribe el CSI. Así sigue
`/mnt/sync-experiments/.../features.jsonl` desde el cliente NFS escritor y no
depende de la caché de la vista Spark. No se modifica el RX C++ ni el stack de
beacons.

Las decisiones aparecen directamente en la terminal de Spark:

```text
DOPPLER | t= 12.50s | instant=MOTION    | state=MOTION    | score= +2.31 dB | peak= 7.81 Hz | loss=  8.6%
DOPPLER | t= 12.75s | instant=MOTION    | state=MOTION    | score= +3.04 dB | peak= 8.59 Hz | loss=  7.8%
DOPPLER | t= 13.00s | instant=NO_MOTION | state=MOTION    | score= -1.42 dB | peak= 1.56 Hz | loss=  9.4%
SPECTRUM | t= 13.00s | -40 Hz ▁▂▅█▃▁ +40 Hz | peak=-8.59 Hz | rel=+9.4 dB | quality=HIGH
```

Hay una actualización aproximadamente cada 250 ms. La primera necesita 128
tramas, por lo que aparece después de unos 1,28 s. Se requieren dos ventanas
válidas consecutivas para cambiar el estado confirmado. Una ventana `INVALID`
rompe la consecutividad, pero no inventa un cambio de estado.

El estado en vivo usa `amplitude_shape_energy_db`: variación Doppler de la
forma de amplitud entre las 52 subportadoras. Las otras dos métricas se siguen
guardando como diagnóstico. Esta selección se basa en la prueba real del
2026-07-23: la fase residual originó los tres falsos positivos del holdout
vacío, mientras que `amplitude_shape` produjo 0/29 positivos en vacío y 7/47
al moverse entre TX y RX.

La línea `SPECTRUM` es independiente de ese clasificador inicial. Representa
la potencia relativa del canal dinámico sobre Doppler con signo, desde
`-40 Hz` hasta `+40 Hz`, excluyendo `-2..+2 Hz` para quitar canal estático y
deriva lenta. Cada carácter es una agrupación de bins; cuanto más
alto sea, mayor energía tiempo-Doppler existe. El espectro completo se guarda
sin reducir en:

```text
doppler-spectrogram.jsonl
doppler-spectrogram.png
```

Cada fila conserva el eje `frequencies_hz`, espectros de amplitud y fase
diferencial, combinación, pico, calidad, pérdidas y subportadoras elegidas.
El lanzador genera automáticamente el PNG al terminar. Los intervalos
`--motion-interval` solo documentan y sombrean la verdad de referencia; no
alteran el cálculo Doppler ni la decisión.

Para generar el mapa completo al terminar una ejecución:

```bash
RUN=/srv/sync-experiments/bf-doppler-captures/<capture-id>

PYTHONPATH=. /usr/bin/python3 -m \
  src.python.bf_sensing.plot_time_doppler \
  --input "$RUN/doppler-spectrogram.jsonl" \
  --output "$RUN/doppler-spectrogram.png"
```

En una prueba controlada se pueden sombrear los intervalos conocidos:

```bash
PYTHONPATH=. /usr/bin/python3 -m \
  src.python.bf_sensing.plot_time_doppler \
  --input "$RUN/doppler-spectrogram.jsonl" \
  --output "$RUN/doppler-spectrogram-labelled.png" \
  --motion-interval 10:20 \
  --motion-interval 30:40 \
  --motion-interval 50:60
```

Resultados importantes:

```text
motion-decisions.jsonl
online-analysis.log
manifest.json
features.jsonl
csi.cf32
```

Cada decisión contiene:

- `instant_decision` y `decision` confirmada.
- `decision_metric` y `decision_score_db`: métrica y margen usados por el
  estado en vivo; positivo implica movimiento.
- `aggregate_motion_score_db` y `aggregate_instant_decision`: resultado
  diagnóstico del máximo de las tres métricas.
- energía Doppler de amplitud común, forma espectral y fase residual.
- frecuencia del pico, solo como diagnóstico; un pico de ruido no implica
  movimiento si su energía está bajo el umbral.
- porcentaje de tramas perdidas e interpoladas.
- periodo observado, SNR y CFO.

## 3. Análisis offline

Calibrar un JSONL vacío existente:

```bash
PYTHONPATH=. /usr/bin/python3 -m \
  src.python.bf_sensing.bf_doppler_offline \
  calibrate-empty \
  --input /ruta/features.jsonl \
  --output-calibration /ruta/empty-calibration.json \
  --output-decisions /ruta/empty-holdout-decisions.jsonl \
  --period-ms 10
```

Analizar otra captura:

```bash
PYTHONPATH=. /usr/bin/python3 -m \
  src.python.bf_sensing.bf_doppler_offline \
  analyze \
  --input /ruta/features.jsonl \
  --calibration /ruta/empty-calibration.json \
  --output-decisions /ruta/motion-decisions.jsonl \
  --period-ms 10
```

## Procesamiento

Por cada paquete se promedian los ocho BF-LTF, cuya fase común ya alinea el
receptor. Sobre cada ventana temporal se calculan tres observables:

1. Variación Doppler de la amplitud común de las 52 subportadoras.
2. Variación Doppler de la forma de amplitud entre subportadoras.
3. Variación Doppler de la fase residual tras quitar fase común y pendiente
   lineal por paquete, contaminadas por CFO/SFO y sincronización.

Se elimina la media temporal, se aplica Hann y se calcula una FFT sobre el
tiempo lento. La decisión usa la energía de 1 a 40 Hz, no el bin de frecuencia
con mayor valor por sí solo.

Para el estado mostrado en directo se emplea la energía de forma de amplitud.
La fase residual permanece en el JSONL para investigación, pero no activa por
sí sola `MOTION`, porque los osciladores independientes y la sincronización
pueden producir impulsos de fase que no corresponden a movimiento humano.

## Monitor tiempo-Doppler v1

La FFT OFDM y la transformada Doppler son operaciones diferentes:

```text
FFT dentro de una trama       muestras IQ -> 52 subportadoras H[n,k]
Transformada de tiempo lento  H[n,k] sobre n -> frecuencia Doppler
```

El monitor trabaja con ventanas de 128 contadores, pero no rellena los paquetes
perdidos. Evalúa directamente una DFT no uniforme en los instantes realmente
recibidos. Por eso la ausencia exacta del primer o último contador ya no
invalida una ventana. La calidad se informa como `HIGH`, `MEDIUM` o `LOW`.
Antes de la DFT se elimina también una tendencia temporal afín para que una
deriva de AGC, temperatura o sincronización no aparezca como falso pico en el
primer bin.

El procesamiento tiene dos ramas:

1. Potencia/amplitud:
   - elimina la amplitud común de cada paquete;
   - mide correlación entre subportadoras;
   - selecciona las 20 con dinámica más coherente;
   - aplica PCA y conserva tres componentes;
   - calcula su espectro de tiempo lento.
2. Fase diferencial:
   - calcula `H[k+1] * conj(H[k])`;
   - normaliza su módulo;
   - elimina la pendiente media de fase entre subportadoras por paquete;
   - aplica PCA y transformada de tiempo lento.

La multiplicación conjugada entre subportadoras es una adaptación experimental
para un único canal RX. No debe confundirse con la multiplicación conjugada
entre dos antenas del mismo receptor empleada por Widar3.0, que cancela mejor
los errores de fase comunes. Se guardan ambas ramas separadas para poder
comprobar cuál contiene señal humana real.

## Fundamento en literatura

- WiSee demuestra que el Doppler humano es de pocos hercios y queda oculto
  dentro de los 20 MHz de WiFi; su receptor transforma la observación en una
  representación estrecha para resolver esos desplazamientos.
- Widar filtra componentes estáticas y ruido, selecciona subportadoras por el
  aumento de correlación durante movimiento, aplica PCA y finalmente STFT para
  obtener el espectrograma de cambio de longitud de camino.
- Widar2.0 modela CSI en tiempo, frecuencia y antena, y subraya que CFO y
  offset temporal introducen errores de fase que deben limpiarse antes de
  estimar Doppler.
- Widar3.0 aplica multiplicación conjugada entre dos antenas RX y STFT para
  formar perfiles DFS. Después proyecta varios enlaces a velocidades
  corporales. Nuestro sistema tiene un solo canal RX y un solo enlace, por lo
  que puede mostrar Doppler biestático y detectar dinámica, pero no recuperar
  por sí solo un vector de velocidad 2D inequívoco.

Referencias primarias:

```text
Pu et al., "Whole-Home Gesture Recognition Using Wireless Signals",
ACM MobiCom 2013.

Qian et al., "Widar: Decimeter-Level Passive Tracking via Velocity
Monitoring with Commodity Wi-Fi", ACM MobiHoc 2017.

Qian et al., "Widar2.0: Passive Human Tracking with a Single Wi-Fi Link",
ACM MobiSys 2018.

Zheng et al., "Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi",
ACM MobiSys 2019.
```

La calibración calcula mediana, MAD robusta y percentil 99 para cada métrica.
El umbral es el máximo entre `p99 + 3 dB` y `mediana + 3 sigma robustas`.

Los huecos se reconstruyen con el `packet_counter`, no con el instante de
escritura del JSONL. Una ventana se invalida si pierde más del 20% o no queda
acotada por observaciones reales.

## Primera verificación real (sala vacía)

Captura:

```text
/srv/sync-experiments/bf-doppler-captures/
  bf-doppler-empty-calibration-20260722T132449Z
```

Resultados:

```text
TX                           3000/3000 tramas, 0 envíos vacíos
RX                           2688/3000 = 89,6%
overflows/timeouts           0/0
procesamiento medio bloque   7,75 ms
periodo RX medio             9,999997 ms
holdout válido               20 ventanas
NO_MOTION                    20/20
MOTION                       0/20
```

El primer lanzador interrumpió el proceso SSH externo y registró `rx=255`,
aunque el receptor había escrito correctamente las 2688 tramas. La gestión de
cierre se corrigió para dejar que el helper acotado cierre el receptor y para
esperar a que la vista NFS se estabilice antes de contar y analizar.

## Verificación software

```bash
PYTHONPATH=. python3 -m unittest -v \
  tests.bf_like.python.test_bf_like_phy \
  tests.bf_like.python.test_bf_doppler_motion
```

Los tests sintéticos comprueban:

- separación de canal estático y movimiento sinusoidal conocido;
- recuperación de la frecuencia Doppler;
- interpolación de pérdidas aisladas mediante contadores;
- rechazo de ventanas con demasiadas pérdidas;
- no regresión de la PHY BF-like Golay52.

## Siguiente validación necesaria

La sala vacía demuestra ausencia de falsos positivos en esa captura, pero no
demuestra sensibilidad humana. La siguiente prueba debe contener segmentos
anotados de persona quieta y persona caminando, usando exactamente la misma
calibración vacía. Solo después se fijará el umbral definitivo.
