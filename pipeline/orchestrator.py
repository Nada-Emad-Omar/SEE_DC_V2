"""Pipeline Orchestrator CLI for SEE DC Integrated Digital Twin Platform.

Modes:
  1) --once --scenario-id <id>    : Process a scenario in Supabase once (idempotent!)
  2) --poll --scenario-id <id>    : Continuously poll Supabase for new unprocessed ticks
  3) --offline-jsonl <path>       : Run all 3 models locally on a JSONL scenario (no DB write)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from backend import supabase_client as db
from config.settings import PLATFORM_ROOT
from models.anomaly_detection.detector import AnomalyDetector
from models.hotspot_detection.predictor import HotspotDetector
from models.split_rl_optimization.controller import SplitCRACChillerRL
from pipeline.processing_service import (
    load_scenario_telemetry_from_jsonl,
    process_scenario_in_supabase,
    run_all_models_on_data,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("orchestrator")


def main() -> None:
    parser = argparse.ArgumentParser(description="SEE DC AI Processing Pipeline Orchestrator")
    parser.add_argument("--scenario-id", default="sim_1w_demo_001")
    parser.add_argument("--once", action="store_true", help="Run once against Supabase and exit.")
    parser.add_argument("--poll", action="store_true", help="Poll Supabase continuously.")
    parser.add_argument("--interval", type=int, default=15, help="Poll interval seconds.")
    parser.add_argument("--offline-jsonl", type=Path, default=None, help="Run all 3 models locally without DB.")
    args = parser.parse_args()

    if args.offline_jsonl:
        log.info("Running offline 3-model pipeline on %s ...", args.offline_jsonl)
        fac, wth, crac, chw, srv = load_scenario_telemetry_from_jsonl(str(args.offline_jsonl))
        out = run_all_models_on_data(
            args.scenario_id, fac, wth, crac, chw, srv,
            HotspotDetector(), AnomalyDetector(), SplitCRACChillerRL(),
        )
        out_dir = PLATFORM_ROOT / "evaluation" / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / f"{args.scenario_id}_summary.json"
        summary_path.write_text(json.dumps(out["summary"], indent=2), encoding="utf-8")
        log.info("Offline summary saved -> %s", summary_path)
        print(json.dumps({k: v for k, v in out["summary"].items() if k != "energy_accounting"}, indent=2))
        return

    if args.poll:
        log.info("Polling Supabase every %ds for scenario '%s'...", args.interval, args.scenario_id)
        while True:
            try:
                pending = db.fetch_unprocessed_timestamps(args.scenario_id, "split_rl_16_2", limit=10)
                if pending:
                    log.info("Detected %d+ unprocessed ticks -> running 3-model pipeline...", len(pending))
                    s = process_scenario_in_supabase(args.scenario_id)
                    log.info("Processed %d ticks | saved=%.2f kWh (%.2f%%)",
                             s["total_ticks_processed"], s["total_saved_kwh"], s["total_saving_pct"])
            except Exception as exc:
                log.exception("Poll cycle error (incoming telemetry preserved): %s", exc)
            time.sleep(args.interval)
        return

    s = process_scenario_in_supabase(args.scenario_id)
    print(json.dumps({k: v for k, v in s.items() if k != "energy_accounting"}, indent=2))


if __name__ == "__main__":
    main()
