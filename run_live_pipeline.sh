#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "[ERROR] Run ./run.sh first to initialize .venv!"
  exit 1
fi

export PYTHONPATH=.
echo "=== Starting Full SEE DC Live Pipeline (MQTT -> DB -> AI -> DB) ==="
.venv/bin/python backend/mqtt_subscriber.py &
PID_SUB=$!
sleep 2
.venv/bin/python pipeline/orchestrator.py --poll --interval 10 --scenario-id sim_1d_live_001 &
PID_ORCH=$!
sleep 2
.venv/bin/python mqtt/publisher.py --input scenario_generator/scenarios/sim_1d_live_001.jsonl.gz --interval 2.0 &
PID_PUB=$!

trap "kill $PID_SUB $PID_ORCH $PID_PUB 2>/dev/null || true" EXIT
wait
