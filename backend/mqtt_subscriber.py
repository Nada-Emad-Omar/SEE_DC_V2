"""MQTT -> Supabase Atomic Subscriber for SEE DC Platform.

Reuses the exact `iot_db/mqtt_subscriber.py` schema and idempotent ON CONFLICT
write pattern, extended additively with `scenario_id`, `is_simulated`, and
selectable broker profile (`hivemq` WSS or `local` Mosquitto TCP).
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import ssl
import sys
import uuid
from typing import Any

import paho.mqtt.client as mqtt
import psycopg

from backend.supabase_client import require_database_url
from config.settings import MQTTProfile, get_mqtt_profile

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("mqtt_subscriber")

INSERT_SCENARIO_SQL = """
INSERT INTO scenarios (scenario_id, name, description, is_simulated, status, updated_at)
VALUES (%s, %s, %s, %s, 'ingesting', now())
ON CONFLICT (scenario_id) DO NOTHING;
"""

INSERT_FACILITY_SQL = """
INSERT INTO facility_telemetry (
    ts, source, logics_tot_kw, logics_tot_ict_kw, logics_cooling_power_kw, logics_pue_calc,
    scenario_id, is_simulated
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (ts) DO UPDATE SET
    scenario_id = COALESCE(EXCLUDED.scenario_id, facility_telemetry.scenario_id),
    is_simulated = COALESCE(EXCLUDED.is_simulated, facility_telemetry.is_simulated);
"""

INSERT_WEATHER_SQL = """
INSERT INTO site_weather_telemetry (
    ts, weather_temp_c, weather_humidity_pct, weather_wind_speed_ms, scenario_id
)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (ts) DO UPDATE SET
    scenario_id = COALESCE(EXCLUDED.scenario_id, site_weather_telemetry.scenario_id);
"""

INSERT_CRAC_SQL = """
INSERT INTO cooling_unit_telemetry (
    ts, unit_id,
    vertiv_supply_air_temperature, vertiv_return_air_temperature,
    vertiv_supply_air_temperature_set_point, vertiv_return_humidity,
    vertiv_fan_speed, vertiv_compressor_utilization, vertiv_free_cooling_status,
    scenario_id
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (ts, unit_id) DO UPDATE SET
    scenario_id = COALESCE(EXCLUDED.scenario_id, cooling_unit_telemetry.scenario_id);
"""

INSERT_CHILLER_META_SQL = """
INSERT INTO chiller_units_meta (unit_id) VALUES (%s) ON CONFLICT (unit_id) DO NOTHING;
"""

INSERT_CHILLER_SQL = """
INSERT INTO chiller_plant_telemetry (
    ts, unit_id, schneider_temp_mandata_c, schneider_temp_ritorno_c, schneider_portata_1, scenario_id
)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (ts, unit_id) DO UPDATE SET
    scenario_id = COALESCE(EXCLUDED.scenario_id, chiller_plant_telemetry.scenario_id);
"""

INSERT_SERVER_SQL = """
INSERT INTO server_telemetry (
    ts, server_id, rack_id, z_slot,
    ipmi_ambient, ipmi_ps_input_power_w, ipmi_p_power_w, ipmi_p_mem_power_w,
    ipmi_fan_rpm_avg, ipmi_fan_rpm_min,
    ganglia_cpu_util_pct, ganglia_gpu_power_sum_w, ganglia_gpu_temp_max_c,
    nagios_state_max, fan_fault_flag, scenario_id
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (ts, server_id) DO UPDATE SET
    scenario_id = COALESCE(EXCLUDED.scenario_id, server_telemetry.scenario_id);
"""


def _to_smallint(v: Any) -> int | None:
    if v is None or v == "":
        return None
    return int(round(float(v)))


def parse_tick(payload: dict[str, Any]):
    ts = payload.get("ts")
    if not ts:
        raise ValueError("Tick payload missing required 'ts' field.")

    raw_source = str(payload.get("source") or "").strip()
    is_sim = bool(payload.get("is_simulated", raw_source.upper().startswith("SIM")))
    source = raw_source or ("SIMULATED" if is_sim else "historical_replay")
    # Support exact dc/gateway/tick payloads that omit scenario_id
    scenario_id = payload.get("scenario_id") or (
        "sim_live_stream" if is_sim else "historical_replay_live"
    )

    fac = payload.get("facility") or {}
    facility_row = (
        ts, source,
        fac.get("logics_Tot_kw"), fac.get("logics_Tot_ict_kw"),
        fac.get("logics_cooling_power_kw"), fac.get("logics_Pue_calc"),
        scenario_id, is_sim,
    )

    w = payload.get("site_weather")
    weather_row = None
    if isinstance(w, dict) and w:
        weather_row = (ts, w.get("weather_temp_c"), w.get("weather_humidity_pct"), w.get("weather_wind_speed_ms"), scenario_id)

    crac_rows = []
    for u in payload.get("cooling_units") or []:
        uid = u.get("unit_id")
        if not uid:
            continue
        crac_rows.append((
            ts, uid,
            u.get("vertiv_Supply_Air_Temperature"),
            u.get("vertiv_Return_Air_Temperature"),
            u.get("vertiv_Supply_Air_Temperature_Set_Point"),
            u.get("vertiv_Return_Humidity"),
            u.get("vertiv_Fan_Speed"),
            u.get("vertiv_Compressor_Utilization"),
            u.get("vertiv_Free_Cooling_Status"),
            scenario_id,
        ))

    chiller_rows = []
    for ch in payload.get("chiller_plant") or []:
        uid = ch.get("unit_id")
        if not uid:
            continue
        chiller_rows.append((
            ts, uid,
            ch.get("schneider_Temp_mandata_c"),
            ch.get("schneider_Temp_ritorno_c"),
            ch.get("schneider_Portata_1"),
            scenario_id,
        ))

    server_rows = []
    for srv in payload.get("servers") or []:
        sid, rid = srv.get("server_id"), srv.get("rack_id")
        if sid is None or rid is None:
            continue
        server_rows.append((
            ts, int(sid), int(rid), _to_smallint(srv.get("z_slot")),
            srv.get("ipmi_ambient"), srv.get("ipmi_ps_input_power_w"),
            srv.get("ipmi_p_power_w"), srv.get("ipmi_p_mem_power_w"),
            srv.get("ipmi_fan_rpm_avg"), srv.get("ipmi_fan_rpm_min"),
            srv.get("ganglia_cpu_util_pct"), srv.get("ganglia_gpu_power_sum_w"),
            srv.get("ganglia_gpu_temp_max_c"),
            _to_smallint(srv.get("nagios_state_max")), _to_smallint(srv.get("fan_fault_flag")),
            scenario_id,
        ))

    return scenario_id, is_sim, facility_row, weather_row, crac_rows, chiller_rows, server_rows


class TickIngestor:
    def __init__(self, database_url: str | None, dry_run: bool = False) -> None:
        self.database_url = database_url
        self.dry_run = dry_run
        self.conn: psycopg.Connection | None = None
        self.stored_count = 0
        self.seen_scenarios: set[str] = set()

    def _ensure_conn(self) -> psycopg.Connection:
        if self.conn is None or self.conn.closed:
            if not self.database_url:
                raise RuntimeError("Missing DATABASE_URL.")
            self.conn = psycopg.connect(self.database_url, autocommit=False, connect_timeout=15)
        return self.conn

    def write_tick(self, payload: dict[str, Any]) -> None:
        scenario_id, is_sim, facility_row, weather_row, crac_rows, chiller_rows, server_rows = parse_tick(payload)
        ts = facility_row[0]
        if self.dry_run:
            self.stored_count += 1
            if self.stored_count == 1 or self.stored_count % 100 == 0:
                log.info("[DRY-RUN #%d] scenario=%s ts=%s cracs=%d chillers=%d servers=%d",
                         self.stored_count, scenario_id, ts, len(crac_rows), len(chiller_rows), len(server_rows))
            return

        for attempt in (1, 2):
            try:
                conn = self._ensure_conn()
                with conn.cursor() as cur:
                    if scenario_id and scenario_id not in self.seen_scenarios:
                        cur.execute(INSERT_SCENARIO_SQL, (scenario_id, scenario_id, "Auto-registered via MQTT", is_sim))
                        self.seen_scenarios.add(scenario_id)
                    cur.execute(INSERT_FACILITY_SQL, facility_row)
                    if weather_row:
                        cur.execute(INSERT_WEATHER_SQL, weather_row)
                    if crac_rows:
                        cur.executemany(INSERT_CRAC_SQL, crac_rows)
                    if chiller_rows:
                        cur.executemany(INSERT_CHILLER_META_SQL, sorted({(r[1],) for r in chiller_rows}))
                        cur.executemany(INSERT_CHILLER_SQL, chiller_rows)
                    if server_rows:
                        cur.executemany(INSERT_SERVER_SQL, server_rows)
                conn.commit()
                self.stored_count += 1
                if self.stored_count == 1 or self.stored_count % 100 == 0:
                    log.info("Stored tick #%d | scenario=%s ts=%s cracs=%d chillers=%d servers=%d",
                             self.stored_count, scenario_id, ts, len(crac_rows), len(chiller_rows), len(server_rows))
                return
            except psycopg.OperationalError as exc:
                log.warning("DB reconnect needed (attempt %d): %s", attempt, exc)
                self.close()
                if attempt == 2:
                    raise
            except Exception:
                if self.conn and not self.conn.closed:
                    self.conn.rollback()
                raise

    def close(self) -> None:
        if self.conn is not None and not self.conn.closed:
            self.conn.close()
        self.conn = None


def build_mqtt_client(profile: MQTTProfile) -> mqtt.Client:
    cid = profile.client_id or f"see-dc-sub-{uuid.uuid4().hex[:8]}"
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=cid,
        clean_session=profile.clean_session,
        protocol=mqtt.MQTTv311,
        transport=profile.transport,
    )
    if profile.transport == "websockets":
        client.ws_set_options(path=profile.ws_path)
    if profile.username:
        client.username_pw_set(profile.username, profile.password)
    if profile.use_tls:
        client.tls_set(cert_reqs=ssl.CERT_REQUIRED)
    return client


def main() -> None:
    parser = argparse.ArgumentParser(description="SEE DC MQTT -> Supabase subscriber.")
    parser.add_argument("--broker", choices=["hivemq", "local"], default=None, help="MQTT broker profile.")
    parser.add_argument("--dry-run", action="store_true", help="Validate ticks without DB writes.")
    args = parser.parse_args()

    profile = get_mqtt_profile(broker=args.broker, prompt_if_missing=True)
    db_url = None if args.dry_run else require_database_url()
    ingestor = TickIngestor(database_url=db_url, dry_run=args.dry_run)
    client = build_mqtt_client(profile)
    client.reconnect_delay_set(min_delay=1, max_delay=30)

    def on_connect(c, userdata, flags, rc, props):
        if rc == 0:
            log.info("Connected to [%s] %s:%d — subscribing to '%s' (QoS %d)",
                     profile.name, profile.host, profile.port, profile.topic, profile.qos)
            c.subscribe(profile.topic, qos=profile.qos)
        else:
            log.error("MQTT connect failed rc=%s", rc)

    def on_message(c, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            if isinstance(payload, dict):
                ingestor.write_tick(payload)
            else:
                log.error("Expected JSON object on %s, got %s", msg.topic, type(payload).__name__)
        except Exception as exc:
            log.exception("Failed processing MQTT message: %s", exc)

    client.on_connect = on_connect
    client.on_message = on_message

    def _stop(signum, frame):
        log.info("Stopping subscriber (stored %d ticks)...", ingestor.stored_count)
        client.disconnect()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    try:
        client.connect(profile.host, profile.port, keepalive=profile.keepalive)
        client.loop_forever()
    finally:
        ingestor.close()
        log.info("Subscriber exited cleanly (stored %d ticks).", ingestor.stored_count)


if __name__ == "__main__":
    main()
