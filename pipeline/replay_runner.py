"""SEE DC — Simple, Reliable Tick-by-Tick Streaming Replay Runner.

Flow:
  Selected Test Tick -> MQTT Broker (HiveMQ WSS or Local Mosquitto TCP)
  -> Subscriber (QoS 1, bounded queue + backpressure) -> Supabase Commit
  -> Model 1 (Hotspot) + Model 3 (T1 Server + T2 Plant w/ 6-tick real warm-up)
  -> Active A1 Split RL (16+2 + Safety Shield) -> Incremental Supabase Writes
  -> Grafana Live Updates (UTC simulation timestamp axis)

Supports:
  - Interactive 2-option menu (launched directly by SEE_DC_Platform.exe / run.bat)
  - Non-interactive CLI mode (for automated E2E streaming verification)
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

import pandas as pd

from backend import supabase_client as db
from config.settings import PLATFORM_ROOT, get_database_url, get_paths
from pipeline.streaming_service import StreamingCounters, run_streaming_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("replay_runner")

PUBLISH_INTERVAL_S = 0.05  # pacing delay between ticks (backpressure prevents overload)


def _primary_test_gz() -> Path:
    paths = get_paths()
    p5 = paths["test_multiseason_5m_gz"]
    return p5 if p5.exists() else paths["test_multiseason_gz"]


def load_ticks(gz_path: Path) -> list[dict[str, Any]]:
    ticks: list[dict[str, Any]] = []
    opener = gzip.open if gz_path.name.lower().endswith(".gz") else open
    with opener(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ticks.append(json.loads(line))
    return ticks


def load_manifest() -> dict[str, Any]:
    p = get_paths()["test_set_dir"] / "TEST_SET_MANIFEST.json"
    return json.loads(p.read_text(encoding="utf-8"))


def compute_timescale_stats(ticks: list[dict[str, Any]], publish_interval_s: float) -> dict[str, Any]:
    ts_ser = pd.Series(pd.to_datetime([t["ts"] for t in ticks], utc=True)).sort_values()
    diffs_min = (ts_ser.diff().dt.total_seconds() / 60.0).dropna()
    valid = diffs_min[(diffs_min > 0) & (diffs_min <= 60.0)]
    data_step_min = float(valid.median()) if len(valid) > 0 else 5.0
    data_hours = (len(ticks) * data_step_min) / 60.0
    speed_x = (data_step_min * 60.0) / max(publish_interval_s, 1e-3)
    return {
        "n_ticks": len(ticks),
        "start_ts": str(ts_ser.min()),
        "end_ts": str(ts_ser.max()),
        "data_step_min": data_step_min,
        "represented_hours": round(data_hours, 2),
        "publish_interval_s": publish_interval_s,
        "replay_speed_x": round(speed_x, 0),
        "servers_per_tick": len(ticks[0]["servers"]) if ticks else 0,
        "expected_server_rows": sum(len(t["servers"]) for t in ticks),
        "expected_crac_rows": sum(len(t["cooling_units"]) for t in ticks),
    }


def check_supabase_health() -> tuple[bool, str]:
    url = get_database_url()
    if not url:
        return False, "Missing DATABASE_URL (create .env from .env.example)."
    try:
        with db.db_conn(autocommit=True) as conn:
            conn.execute("SELECT 1;").fetchone()
        return True, "Connected to Supabase PostgreSQL."
    except Exception as exc:
        msg = str(exc).splitlines()[0]
        if "password authentication failed" in msg.lower():
            return False, (
                "Supabase password rejected ('password authentication failed'). "
                "Reset DB password in Supabase -> Settings -> Database, then save the new "
                "DATABASE_URL in .env."
            )
        return False, f"Cannot reach Supabase: {msg}"


def select_interactive() -> tuple[str, list[dict[str, Any]], str]:
    paths = get_paths()
    primary_gz = _primary_test_gz()
    all_ticks = load_ticks(primary_gz)
    stats = compute_timescale_stats(all_ticks, PUBLISH_INTERVAL_S)
    base_sid = str(all_ticks[0].get("scenario_id", "test_multiseason_4x12h_5m"))

    print()
    print("=" * 64)
    print("   SEE DC — Data Center Digital Twin (Live Streaming)")
    print("   Active Optimizer: Split RL 16+2 — ASHRAE A1 (11.55% sim)")
    print("=" * 64)
    print()
    print("Choose the replay duration:")
    print(f"  [1] Complete test set (4 seasons, {len(all_ticks)} ticks, {stats['represented_hours']:.0f} h @ {stats['data_step_min']:.0f} min/tick)")
    print("  [2] Selected part of the test set")
    print("  [0] Exit")
    print()
    choice = input("Enter choice [1, 2, or 0]: ").strip()
    if choice == "0":
        sys.exit(0)
    if choice == "1":
        return base_sid, all_ticks, f"Complete 4-Season Test ({stats['data_step_min']:.0f}-min native)"

    # Build seasonal options directly from the actual loaded ticks (never hardcoded!)
    print()
    print("Select a test segment (from bundled test data):")
    ts_all = pd.Series(pd.to_datetime([t["ts"] for t in all_ticks], utc=True))
    yms = sorted(ts_all.dt.strftime("%y-%m").unique().tolist())
    manifest = load_manifest()
    role_map = {
        "high_comp": "Warm / High DX Comp",
        "coldest": "Coldest Winter",
        "transition": "Mild Transition",
        "hottest": "Hottest Summer",
    }
    season_entries: list[tuple[str, list[dict[str, Any]], str]] = []
    for idx, ym in enumerate(yms, start=1):
        sel = [t for t, dt in zip(all_ticks, ts_all) if dt.strftime("%y-%m") == ym]
        info = manifest.get("seasonal_windows", {}).get(ym, {})
        role = role_map.get(info.get("season_role", ""), info.get("season_role", "Season"))
        s_h = (len(sel) * stats["data_step_min"]) / 60.0
        tout = float(info.get("t_out_mean_c", 0.0))
        print(f"  [{idx}] {ym} — {role} ({len(sel)} ticks, {s_h:.0f} h @ {stats['data_step_min']:.0f} min/tick, Tout={tout:.1f}°C)")
        season_entries.append((ym, sel, role))
    flt_idx = len(season_entries) + 1
    cust_idx = flt_idx + 1
    print(f"  [{flt_idx}] Real Hardware Fault Pack (20 ticks, Server-833 fan fault @ 5 min/tick)")
    print(f"  [{cust_idx}] Custom start & end time (UTC)")
    sub = input(f"Select [1-{cust_idx}]: ").strip()

    if sub.isdigit() and 1 <= int(sub) <= len(season_entries):
        ym, sel, role = season_entries[int(sub) - 1]
        sid = f"test_{ym.replace('-', '_')}_5m"
        out_ticks = [{**t, "scenario_id": sid} for t in sel]
        return sid, out_ticks, f"{ym} — {role}"

    if sub == str(flt_idx):
        flt = load_ticks(paths["test_fault_pack_gz"])
        return "fault_real_srv833", flt, "Real Hardware Fault Pack (Server 833 Fan Stall)"

    if sub == str(cust_idx):
        print(f"\nAvailable timestamps span {all_ticks[0]['ts']} -> {all_ticks[-1]['ts']}")
        s_raw = input("Start time (UTC, e.g. 2021-09-29 08:25): ").strip()
        e_raw = input("End time   (UTC, e.g. 2021-09-29 14:00): ").strip()
        t0 = pd.to_datetime(s_raw, utc=True)
        t1 = pd.to_datetime(e_raw, utc=True)
        sel = [t for t in all_ticks if t0 <= pd.Timestamp(t["ts"]) <= t1]
        if not sel:
            raise ValueError(f"No ticks found between {t0} and {t1}.")
        sid = f"test_custom_{t0.strftime('%Y%m%d_%H%M')}"
        out_ticks = [{**t, "scenario_id": sid} for t in sel]
        return sid, out_ticks, f"Custom Range ({t0.strftime('%Y-%m-%d %H:%M')} -> {t1.strftime('%Y-%m-%d %H:%M')} UTC)"

    raise ValueError(f"Invalid selection: {sub!r}")


def print_preflight(scenario_id: str, desc: str, stats: dict[str, Any], db_ok: bool, db_msg: str, src_name: str) -> None:
    print()
    print("-" * 64)
    print(f"  Scenario        : {scenario_id} ({desc})")
    print(f"  Dataset File    : {src_name}")
    print(f"  Data Range (UTC): {stats['start_ts']} -> {stats['end_ts']}")
    print(f"  Data Interval   : {stats['data_step_min']:.0f} min/tick  (Total represented: {stats['represented_hours']:.1f} h)")
    print(f"  Publish Pacing  : {stats['publish_interval_s']:.2f} s/tick  (~{stats['replay_speed_x']:,.0f}x real-time target)")
    print(f"  Expected Records: {stats['n_ticks']} ticks | {stats['expected_server_rows']:,} server rows | {stats['expected_crac_rows']:,} CRAC rows")
    print(f"  Supabase Status : {'OK' if db_ok else 'OFFLINE'} — {db_msg}")
    print("-" * 64)


class LiveProgressPrinter:
    """Compact live progress reporter printing throttled snapshots during streaming."""

    def __init__(self, scenario_id: str, desc: str, db_live: bool, every_n: int = 24) -> None:
        self.scenario_id = scenario_id
        self.desc = desc
        self.db_live = db_live
        self.every_n = max(1, every_n)
        self._last_printed = -1
        self._last_time = 0.0

    def __call__(self, c: StreamingCounters) -> None:
        now = time.monotonic()
        done = c.ai_processed + c.failed
        should = (
            done == 0 and self._last_printed == -1
            or done == 1
            or done == c.total_expected
            or (done - self._last_printed >= self.every_n)
            or (now - self._last_time >= 3.0 and done != self._last_printed)
            or c.current_status.startswith("Completed")
        )
        if not should:
            return
        self._last_printed = done
        self._last_time = now
        stored_str = f"{c.stored:3d} / {c.total_expected}" if self.db_live else "OFFLINE"
        print(
            f"\n--- SEE DC — LIVE REPLAY ({self.desc}) ---\n"
            f"  Simulation Time : {c.sim_time}\n"
            f"  Published       : {c.published:3d} / {c.total_expected}   | Received     : {c.received:3d} / {c.total_expected}\n"
            f"  Stored (DB)     : {stored_str:10s} | AI Processed : {c.ai_processed:3d} / {c.total_expected}\n"
            f"  RL Decisions    : {c.rl_decisions:3d} / {c.total_expected}   | Failed       : {c.failed} (q={c.queue_depth})\n"
            f"  Model 1: {c.model1_status} | M3-T1: {c.model3_t1_status} | M3-T2: {c.model3_t2_status} | Split RL: {c.split_rl_status}\n"
            f"  Status : {c.current_status}",
            flush=True,
        )


def build_grafana_url(scenario_id: str, start_ts: str, end_ts: str) -> str:
    t0 = (pd.to_datetime(start_ts, utc=True) - pd.Timedelta("30min")).strftime("%Y-%m-%dT%H:%M:%SZ")
    t1 = (pd.to_datetime(end_ts, utc=True) + pd.Timedelta("30min")).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"http://127.0.0.1:3000/d/see-dc-live-v1?from={urllib.parse.quote(t0)}&to={urllib.parse.quote(t1)}&var-scenario={urllib.parse.quote(scenario_id)}"


def maybe_launch_grafana(url: str) -> None:
    script = PLATFORM_ROOT / "grafana" / "start_grafana.ps1"
    if not (PLATFORM_ROOT / "tools").exists():
        return
    try:
        import urllib.request
        urllib.request.urlopen("http://127.0.0.1:3000/api/health", timeout=2)
    except Exception:
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0,
        )
        time.sleep(5)
    if sys.platform == "win32":
        import webbrowser
        webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="SEE DC Tick-by-Tick Streaming Replay Runner")
    parser.add_argument("--broker", choices=["hivemq", "local"], default="hivemq")
    parser.add_argument("--mode", choices=["interactive", "full", "season", "fault", "dry-run"], default="interactive")
    parser.add_argument("--season", default="21-09", help="Season key (21-09|22-01|22-02|22-06)")
    parser.add_argument("--limit", type=int, default=0, help="Optional max ticks limit")
    parser.add_argument("--interval", type=float, default=PUBLISH_INTERVAL_S, help="Publish pacing delay (s/tick)")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-mqtt", action="store_true", help="Direct local streaming (skip MQTT broker)")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt")
    parser.add_argument("--offline-only", action="store_true", help="Skip Supabase writes and run 3 models locally")
    args = parser.parse_args()

    paths = get_paths()
    primary_gz = _primary_test_gz()
    if args.mode == "interactive":
        scenario_id, ticks, desc = select_interactive()
        src_name = primary_gz.name if scenario_id != "fault_real_srv833" else paths["test_fault_pack_gz"].name
    elif args.mode == "full":
        ticks = load_ticks(primary_gz)
        scenario_id = str(ticks[0].get("scenario_id", "test_multiseason_4x12h_5m"))
        desc = "Complete 4-Season Unseen Test Set (native 5-min)"
        src_name = primary_gz.name
    elif args.mode == "season":
        all_t = load_ticks(primary_gz)
        ticks = [t for t in all_t if pd.to_datetime(t["ts"], utc=True).strftime("%y-%m") == args.season]
        if not ticks:
            raise ValueError(f"Season {args.season!r} not found in {primary_gz.name}")
        scenario_id = f"test_{args.season.replace('-', '_')}_5m"
        ticks = [{**t, "scenario_id": scenario_id} for t in ticks]
        desc = f"{args.season} (native 5-min window)"
        src_name = primary_gz.name
    elif args.mode == "fault":
        scenario_id, ticks, desc = "fault_real_srv833", load_ticks(paths["test_fault_pack_gz"]), "Real Hardware Fault Pack"
        src_name = paths["test_fault_pack_gz"].name
    else:
        ticks = load_ticks(primary_gz)[:12]
        scenario_id, desc, src_name = "dry_run_stream", "Dry-Run Streaming Check (12 ticks)", primary_gz.name

    if args.limit > 0:
        ticks = ticks[:args.limit]
    stats = compute_timescale_stats(ticks, args.interval)
    db_ok, db_msg = (False, "Offline mode requested") if args.offline_only else check_supabase_health()
    print_preflight(scenario_id, desc, stats, db_ok, db_msg, src_name)

    if not args.yes and args.mode == "interactive":
        ans = input("\nStart live streaming pipeline now? [Y/n]: ").strip().lower()
        if ans in {"n", "no"}:
            print("Cancelled.")
            return

    url = build_grafana_url(scenario_id, stats["start_ts"], stats["end_ts"])
    if db_ok and not args.no_browser:
        maybe_launch_grafana(url)

    printer = LiveProgressPrinter(scenario_id, desc, db_live=db_ok, every_n=max(1, len(ticks) // 10))
    summary = run_streaming_pipeline(
        scenario_id=scenario_id,
        ticks=ticks,
        broker=args.broker,
        publish_interval_s=args.interval,
        write_to_db=db_ok,
        use_mqtt=not args.no_mqtt,
        on_progress=printer,
    )

    # Save summary JSON locally
    out_dir = PLATFORM_ROOT / "evaluation" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{scenario_id}_streaming_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    c = summary["counters"]
    tm = summary["stage_timings"]
    print("\n" + "=" * 64)
    print(f"  FINAL STREAMING SUMMARY — {'LIVE SUPABASE' if db_ok else 'OFFLINE LOCAL'}")
    print("=" * 64)
    print(f"  Scenario ID          : {summary['scenario_id']}")
    print(f"  MQTT Broker          : {summary['broker']}")
    print(f"  Expected / Published : {c['expected']} / {c['published']}")
    print(f"  Received / Stored    : {c['received']} / {c['stored'] if db_ok else 'N/A (offline)'}")
    print(f"  AI Processed / RL    : {c['ai_processed']} / {c['rl_decisions']} | Failed: {c['failed']}")
    print(f"  Represented Time     : {summary['duration_hours']} h ({summary['nominal_step_minutes']:.0f} min/tick)")
    print(f"  Hotspot Warnings     : {summary['hotspot_count']:,} rows (≥ 27 °C ASHRAE Rec.)")
    print(f"  Anomalies Detected   : {summary['anomaly_count_server']} server | {summary['anomaly_count_plant']} plant")
    print(f"  Active RL Profile    : {summary['model_status']['split_rl_16_2']['profile']}")
    print(f"  Simulated Cooling    : {summary['baseline_cooling_kwh']:.1f} -> {summary['optimized_cooling_kwh']:.1f} kWh")
    print(f"  Simulated Saving     : {summary['total_saved_kwh']:.1f} kWh ({summary['total_saving_pct']:.2f}%) | thermal viols={summary['thermal_violations']}")
    print(f"  Wall-Clock Total     : {tm['total_wall_s']:.2f} s")
    print(f"  Per-Stage Avg (ms/tk): {tm['per_stage_avg_ms']}")
    print(f"  Summary JSON         : {out_file}")
    if db_ok:
        print(f"  Grafana Live URL     : {url}")
    elif not db_ok:
        print(f"  DB Blocker Note      : {db_msg}")
    print("=" * 64)


if __name__ == "__main__":
    main()
