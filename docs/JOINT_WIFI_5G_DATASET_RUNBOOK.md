# Dataset conjunto WiFi + 5G

## Objetivo

Cada ejecución captura, sin afirmar sincronización RF:

- 1000 beacons WiFi propios y su CSI de 52 subportadoras;
- SSB 5G durante la ventana conjunta y un margen 5G acotado;
- `rxGridSSB` recibido, conservado como CF32;
- `H_SSB` estimado con PSS, SSS y PBCH-DMRS conocidos;
- tiempos de evento convertidos desde el reloj monotónico de cada host a una
  base Unix común;
- un índice no destructivo que asocia cada beacon con el SSB válido más
  cercano.

## Topología de testbed1

La campaña se orquesta desde Spark:

- TX WiFi: `pc3pc4`, `nextnet@PC3PC4_HOST`, N310 por 10 GbE;
- RX WiFi: `pc2`, `USER@PC2_HOST`, B210 `CHANGE_ME_USRP_SERIAL`;
- RX 5G: `pc1`, `USER@PC1_HOST`, USRP `CHANGE_ME_USRP_SERIAL`;
- almacenamiento NFS y controlador: Spark,
  `/srv/sync-experiments/testbed1/`.

La dirección del N310 y el serial del B210 quedan fijados en el manifiesto de
cada ejecución. En este montaje, `enp1s0f0` de PC3 usa
`N310_HOST_ADDR/24`, MTU 9000, y el N310 usa `N310_DATA_ADDR`, serial
`CHANGE_ME_N310_SERIAL`.

El PHY WiFi se sigue construyendo a 20 Msps. Como el N310 no puede producir
20 Msps exactos con sus master clocks admitidos, el TX usa master clock
122,88 MHz, tasa UHD 20,48 Msps y remuestrea racionalmente 20→20,48 Msps
antes de transmitir. El RX B210 continúa capturando y decodificando a
20 Msps.

La ventana de ambos receptores incluye 45 s de presupuesto para la
inicialización y calibración de la placa Magnesium del N310. Este tiempo no
se contabiliza como transmisión de beacons.

Los datos originales nunca se descartan. El emparejado es derivado y se puede
regenerar con otra tolerancia o política.

## Ejecución desde Spark

```bash
cd <modulos_rx_tx-checkout>

PYTHONPATH=. /usr/bin/python3 \
  tests/fusion_dataset/run_joint_wifi_5g_capture.py \
  --testbed-id testbed1 \
  --position R5C6 \
  --condition occupied_static \
  --subject-id alberto \
  --num-beacons 1000 \
  --status-every-beacons 50 \
  --detector-threshold 0.70 \
  --n310-addr N310_DATA_ADDR \
  --wifi-tx-gain 50 \
  --wifi-rx-gain 35 \
  --notes "persona de pie en R5C6"
```

La ejecución termina sola. Su duración nominal de TX es:

```text
1000 * 102,4 ms = 102,4 s
```

Durante la ejecución, la terminal muestra cada 50 beacons los transmitidos,
las filas WiFi y 5G ya guardadas y si ambos receptores siguen activos. El
intervalo se puede cambiar con `--status-every-beacons`.

El lanzador:

1. verifica NTP y toma un ancla `CLOCK_MONOTONIC`/Unix en PC1 y Pablosito;
2. inicia el RX 5G y espera a que termine el warmup CFO;
3. inicia el RX WiFi y espera su estado `READY`;
4. espera el guard pre-TX;
5. transmite los 1000 beacons desde el N310 controlado por PC3;
6. conserva guard post-TX;
7. deja terminar de forma acotada ambos receptores; el RX 5G usa un margen
   adicional para alcanzar aproximadamente cinco SSB válidos por beacon;
8. normaliza tiempos y genera las parejas.

No usa ni modifica el framework padre.

La persona debe conservar la etiqueta, posición y postura indicadas hasta que
el comando termine, no solamente hasta que deje de transmitir WiFi.

## Etiquetas

En `testbed1`, `--position` es obligatoria y usa:

```text
R<fila>C<columna>
```

Las filas válidas son `2..8` y las columnas válidas `2..7`. Ejemplos:

```text
R2C7
R5C6
R8C2
```

Las posiciones bloqueadas del mapa se rechazan:

```text
R3C3 R3C4 R4C3 R4C4
```

Condiciones:

```text
empty
occupied_static
occupied_moving
other
```

Conviene usar siempre el mismo `--subject-id` para una persona y describir
orientación, postura o incidencias en `--notes`.

## Resultados

```text
/srv/sync-experiments/testbed1/joint-wifi-5g-dataset/<run-id>/
├── manifest.json
├── clock-anchors/
│   ├── wifi-rx.json
│   └── 5g-rx.json
├── clock-sync/
│   ├── wifi_rx.log
│   └── 5g_rx.log
├── wifi-effective-config.json
├── rx_wifi/
│   ├── features.jsonl
│   ├── features-common-time.jsonl
│   ├── csi.cf32
│   ├── frame-timings.jsonl
│   └── block-timings.jsonl
├── rx_5g/
│   ├── hssb.jsonl
│   ├── rxgrid.cf32
│   ├── hssb.cf32
│   └── process.log
├── tx_wifi/
│   ├── state.json
│   └── process.log
└── fusion/
    ├── pairs.jsonl
    └── summary.json
```

El RX 5G captura en un hilo y calcula `rxGridSSB`/`H_SSB` en dos trabajadores
acotados. Para 1000 beacons planifica unas 5000 observaciones 5G válidas usando
la tasa real medida en Milansito (aproximadamente 34 Hz), por lo que la parte
5G dura cerca de 147 s. El número final no es una garantía: depende del
warmup, overflows, tiempo DSP y filas inválidas.

`manifest.json` conserva etiquetas, comandos, configuración, códigos de
salida y contadores finales.

## Semántica temporal con receptores en hosts distintos

Los dos USRP no se consideran sincronizados en RF. RX WiFi y RX 5G están en
ordenadores diferentes, por lo que tampoco comparten `CLOCK_MONOTONIC`.
El lanzador exige que PC1 y PC3 indiquen `NTPSynchronized=yes` y toma un ancla
independiente `CLOCK_MONOTONIC`/Unix en cada host.

Para WiFi se reconstruye el comienzo estimado del paquete a partir de:

```text
json_finished_steady_ns - packet_start_to_json_us
```

Para 5G se estima el instante del PSS como:

```text
fin de recepción del bloque
- duración del bloque
+ timing_offset_samples / sample_rate
```

Cada evento se convierte a `event_unix_ns` usando el ancla de su propio host.
El emparejado se hace por `event_unix_ns`. Estos tiempos incluyen incertidumbre
NTP y de entrega USB/host y sirven para asociación aproximada, no para afirmar
sincronización RF de fase.

## Estimación de canal 5G

`rxGridSSB` es la cuadrícula recibida `Y`, de forma `[240,4]`.

La estimación usa solamente RE cuyo `X` es conocido:

- 127 PSS;
- 127 SSS;
- 144 PBCH-DMRS.

En esos RE:

```text
H_LS = Y / X
```

Después se interpola y suaviza en frecuencia para producir `H_SSB` de forma
`[240,4]`. El receptor detecta `NCellID` con SSS y permite detectar o fijar
`ibar_SSB`. En este laboratorio `config/target_ssb.json` indica de forma
estable `ibar_SSB=0`, que es el valor predeterminado del lanzador.

El JSONL 5G contiene tiempos, métricas, forma y offsets. `rxGridSSB` se conserva
sin pérdida en `rxgrid.cf32` y `H_SSB` en `hssb.cf32`. Evitar duplicar los 960
complejos en texto permite sostener una tasa de adquisición mayor; ambos
binarios son `complex64`, orden C, forma `[240,4]`.

## Emparejado

Por cada beacon se elige el SSB válido que minimiza:

```text
abs(event_unix_ns_wifi - event_unix_ns_5g)
```

La tolerancia predeterminada es 30 ms y se puede cambiar con:

```bash
--maximum-pair-delta-ms 20
```

`pairs.jsonl` solo contiene índices, tiempos, etiquetas y diferencia temporal.
No duplica los grandes vectores complejos.

## Regenerar el emparejado

```bash
cd <modulos_rx_tx-checkout>

PYTHONPATH=. /usr/bin/python3 -m \
  src.python.fusion_dataset.dataset_postprocess \
  --run-dir /srv/sync-experiments/testbed1/joint-wifi-5g-dataset/<run-id> \
  --maximum-delta-ms 30
```

## Dry-run

No toca hardware ni crea la ejecución:

```bash
PYTHONPATH=. /usr/bin/python3 \
  tests/fusion_dataset/run_joint_wifi_5g_capture.py \
  --testbed-id testbed1 \
  --position R5C6 \
  --num-beacons 1000 \
  --dry-run
```
