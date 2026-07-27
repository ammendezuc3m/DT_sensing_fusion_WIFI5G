# Campaña BF-like de recuperación y tiempos

Esta campaña es independiente del framework padre y no modifica la campaña
WiFi estable. Se ejecuta desde Spark y usa `pc2` como TX y `pc3pc4` como RX.

Primero validar el plan, sin RF ni escrituras de campaña:

```bash
cd <modulos_rx_tx-checkout>
python3 tests/bf_like/campaign/run_bf_timing_campaign.py \
  --cycles 1 --active-hours 1 --runs-per-hour 1 \
  --num-packets 10 --repetitions 1 --max-jitter-s 0 --dry-run
```

Smoke RF de una sola ejecución con 10 tramas:

```bash
python3 tests/bf_like/campaign/run_bf_timing_campaign.py \
  --cycles 1 --active-hours 1 --runs-per-hour 1 \
  --cycle-gap-minutes 0 --max-jitter-s 0 \
  --num-packets 10 --repetitions 1
```

Campaña comparable a la WiFi nocturna (120 ejecuciones, 590 tramas por
ejecución y periodo de 100 ms):

```bash
tmux new-session -d -s bf590-timing \
  'cd <modulos_rx_tx-checkout> && \
   python3 tests/bf_like/campaign/run_bf_timing_campaign.py \
     --detector-threshold 0.85 --num-packets 590 \
     --period-ms 100 --repetitions 1'
```

Para estudiar recuperación mediante redundancia, usar otra campaña con
`--repetitions 3`. No se debe comparar su porcentaje bruto con el de una sola
transmisión: el CSV separa `raw_reception_percent` de
`unique_recovery_percent`.

Los resultados quedan en:

```text
/srv/sync-experiments/bf-campaigns/<campaign_id>/
  campaign-plan.json
  results.tsv
  bf_timing_runs.csv
  runs/<label>/
    run-plan.json
    effective-config.json
    rx_bf/{features.jsonl,csi.cf32,frame-timings.jsonl,block-timings.jsonl,process.log}
    tx_bf/repetition-XX.log
```

`packet_end_to_json_us` y `packet_end_to_csi_us` son las comparaciones más
cercanas a "terminó la trama RF y quedó persistida". Son tiempos operacionales
estimados desde la entrega del bloque al host, no timestamps RF calibrados.
`json_write_us`, `csi_write_us` y `output_total_us` aíslan el coste de escritura.
