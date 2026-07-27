# ALB BF-like v1: construcción y uso

La implementación reutiliza el motor UHD del beacon y, en RX, detector L-STF,
sincronizador, L-LTF, L-SIG, extractor OFDM, Viterbi, colas, solapamiento,
FeatureFrame, JSONL y CF32. Solo son nuevos el formato de control, BF-STF,
BF-LTF y el procesador `bf_like`.

## Pruebas sin RF

```bash
PYTHONPATH=. python -m unittest -v tests.bf_like.python.test_bf_like_phy

# Generan las referencias legacy compartidas por beacon y BF-like cuando el
# checkout todavia no contiene artefactos de test generados.
PYTHONPATH=. python tests/wifi/python/export_wifi_nonht_reference.py
PYTHONPATH=. python tests/wifi/python/export_wifi_nonht_lltf.py

python tests/bf_like/python/export_bf_like_synthetic.py

cmake -S src/cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp --parallel
ctest --test-dir build/cpp --output-on-failure

./build/cpp/offline_waveform_pipeline \
  --config configs/pipelines/bf_like_offline.json
```

El resultado offline debe contener cuatro líneas y cada una debe declarar
`feature_shape=[8,52]`, `feature_count=416`, ambos CRC válidos y contadores
`0,1,2,3`.

## RX online

Revisar primero serial, ganancia y filtros en
`configs/pipelines/bf_like_online.json` y ejecutar:

```bash
./build/cpp/online_waveform_pipeline \
  --config configs/pipelines/bf_like_online.json
```

El RX debe estar listo antes de iniciar el TX.

## TX

El entry point específico llama al mismo motor UHD que los beacons:

```bash
python src/python/bf_sensing/tx_bf_like_usrp.py \
  --serial CHANGE_ME_USRP_SERIAL \
  --freq 2.462e9 \
  --rate 20e6 \
  --bandwidth 20e6 \
  --gain 76 \
  --amplitude 0.68 \
  --period-ms 100 \
  --num-packets 590 \
  --experiment-id 1 \
  --session-id 1 \
  --transmitter-id 1 \
  --receiver-group-id 0 \
  --num-bf-ltf 8 \
  --training-sequence-id 1 \
  --beam-id 0 \
  --save-first-npz results/bf_like/live/first_tx_packet.npz \
  --local-json results/bf_like/live/tx_state.json
```

BF-like usa por defecto `--tx-strategy continuous`: construye un único buffer
con las tramas separadas por ceros y abre una sola ráfaga UHD, igual que el TX
finito de beacons. `--tx-strategy timed` se conserva únicamente para pruebas;
las ráfagas independientes de 248 us degradaron el preámbulo en hardware real.
La amplitud 0.68 compensa el mayor pico de la trama BF y deja el RMS de L-STF
aproximadamente igual al beacon transmitido con amplitud 0.5.

Para comprobar argumentos y waveform sin abrir la USRP, añadir `--dry-run`.

## Comprobaciones de aceptación de la primera captura

- Contadores crecientes y pérdidas calculables con `packet_counter`.
- Exactamente 416 complejos por línea y 416 CF32 por frame.
- `header_crc_valid=1` y `frame_fcs_valid=1` siempre.
- Cero overflows, discontinuidades y transport drops.
- CFO, SNR y tiempo de proceso dentro del presupuesto de 100 ms.
- Los ocho perfiles BF-LTF deben conservarse sin promedio.
- No usar SVD para interpretar v1 como MIMO: con un TX y un RX no existe una
matriz espacial de rango superior a uno.

## Perfil Golay-52 sobre subportadoras (v2)

El perfil v2 conserva la trama de 4960 muestras y la feature `[8,52]`, pero
sustituye el LFSR de los ocho BF-LTF por cuatro parejas `Ga52/Gb52` exactas.
No modifica ni transmite beacons MAC estándar.

Prueba offline del generador:

```bash
PYTHONPATH=. python -m unittest -v tests.bf_like.python.test_bf_like_phy

PYTHONPATH=. python tests/bf_like/python/export_bf_like_synthetic.py \
  --profile-id 2 \
  --frames 4 \
  --output results/bf_like/golay52/test/bf_like_golay52_synthetic.sc16

./build/cpp/offline_waveform_pipeline \
  --config configs/pipelines/bf_like_golay52_offline.json
```

RX online:

```bash
./build/cpp/online_waveform_pipeline \
  --config configs/pipelines/bf_like_golay52_online.json
```

TX Golay-52 (después de que el RX esté listo):

```bash
python src/python/bf_sensing/tx_bf_like_golay52_usrp.py \
  --serial CHANGE_ME_USRP_SERIAL \
  --freq 2.462e9 \
  --rate 20e6 \
  --bandwidth 20e6 \
  --gain 76 \
  --amplitude 0.68 \
  --period-ms 100 \
  --num-packets 590 \
  --experiment-id 1 \
  --session-id 1 \
  --transmitter-id 1 \
  --receiver-group-id 0 \
  --save-first-npz results/bf_like/golay52/live/first_tx_packet.npz \
  --local-json results/bf_like/golay52/live/tx_state.json
```

El entry point añade de forma segura `--bf-profile-id 2` y
`--training-sequence-id 0x5201`. Añadir `--dry-run` comprueba toda la waveform
sin abrir la USRP.
