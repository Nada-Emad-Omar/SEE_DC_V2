-- =============================================================================
-- SEE DC Digital Twin (Marconi100) — Supabase / PostgreSQL Schema
-- Matches Aya's gateway MQTT tick payload on topic: `dc/gateway/tick`
--
-- Top-level tick sections:
--   ts, source, facility, site_weather, cooling_units, chiller_plant, servers
--
-- Run once in Supabase Dashboard -> SQL Editor -> New query -> Run
-- (If you already ran the old v2 schema, run `migrate_to_gateway_tick.sql` instead.)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Static / Metadata Tables (Relational)
-- -----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS servers_meta (
    server_id       SMALLINT PRIMARY KEY,
    rack_id         SMALLINT NOT NULL,
    z_slot          SMALLINT NOT NULL,
    grid_x          SMALLINT NOT NULL,
    grid_y          SMALLINT NOT NULL,
    role            TEXT,
    num_cpus        SMALLINT,
    num_gpus        SMALLINT,
    ram_gb          DOUBLE PRECISION,
    rated_idle_w    DOUBLE PRECISION,
    rated_max_w     DOUBLE PRECISION,
    z_norm          DOUBLE PRECISION,
    geometry_source TEXT
);

-- CRAC unit IDs only: raw Marconi100 metadata has NO verified x/y/z positions.
CREATE TABLE IF NOT EXISTS cooling_units_meta (
    unit_id         TEXT PRIMARY KEY,          -- 'cdz1' .. 'cdz6'
    x_m             DOUBLE PRECISION,          -- intentionally NULL (unverified)
    y_m             DOUBLE PRECISION,          -- intentionally NULL (unverified)
    z_m             DOUBLE PRECISION,          -- intentionally NULL (unverified)
    notes           TEXT
);

-- Chiller plant unit IDs (seeded with 'chiller_active'; auto-registered on ingest).
CREATE TABLE IF NOT EXISTS chiller_units_meta (
    unit_id         TEXT PRIMARY KEY,          -- e.g. 'chiller_active'
    notes           TEXT
);

-- -----------------------------------------------------------------------------
-- 2. Time-Series Telemetry Tables (Ingested from MQTT `dc/gateway/tick`)
--    One tick =
--      1 facility row
--      1 site_weather row
--      6 cooling_units rows (cdz1..cdz6)
--      1+ chiller_plant rows (chiller_active)
--      N server rows (20 in sample, up to 120 in full tick)
--    Always store `ts` from the JSON payload (TIMESTAMPTZ keeps timezone offset).
-- -----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS facility_telemetry (
    ts                      TIMESTAMPTZ PRIMARY KEY,
    source                  TEXT,
    logics_tot_kw           DOUBLE PRECISION,
    logics_tot_ict_kw       DOUBLE PRECISION,
    logics_cooling_power_kw DOUBLE PRECISION,
    logics_pue_calc         DOUBLE PRECISION,
    ingested_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS site_weather_telemetry (
    ts                      TIMESTAMPTZ PRIMARY KEY,
    weather_temp_c          DOUBLE PRECISION,
    weather_humidity_pct    DOUBLE PRECISION,
    weather_wind_speed_ms   DOUBLE PRECISION,
    ingested_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS cooling_unit_telemetry (
    ts                                      TIMESTAMPTZ NOT NULL,
    unit_id                                 TEXT NOT NULL REFERENCES cooling_units_meta(unit_id),
    vertiv_supply_air_temperature           DOUBLE PRECISION,
    vertiv_return_air_temperature           DOUBLE PRECISION,
    vertiv_supply_air_temperature_set_point DOUBLE PRECISION,
    vertiv_return_humidity                  DOUBLE PRECISION,
    vertiv_fan_speed                        DOUBLE PRECISION,
    vertiv_compressor_utilization           DOUBLE PRECISION,
    vertiv_free_cooling_status              DOUBLE PRECISION,
    ingested_at                             TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ts, unit_id)
);

CREATE INDEX IF NOT EXISTS idx_cooling_unit_unit_ts
    ON cooling_unit_telemetry (unit_id, ts DESC);

CREATE TABLE IF NOT EXISTS chiller_plant_telemetry (
    ts                          TIMESTAMPTZ NOT NULL,
    unit_id                     TEXT NOT NULL REFERENCES chiller_units_meta(unit_id),
    schneider_temp_mandata_c    DOUBLE PRECISION,
    schneider_temp_ritorno_c    DOUBLE PRECISION,
    schneider_portata_1         DOUBLE PRECISION,
    ingested_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ts, unit_id)
);

CREATE INDEX IF NOT EXISTS idx_chiller_plant_unit_ts
    ON chiller_plant_telemetry (unit_id, ts DESC);

CREATE TABLE IF NOT EXISTS server_telemetry (
    ts                      TIMESTAMPTZ NOT NULL,
    server_id               SMALLINT NOT NULL REFERENCES servers_meta(server_id),
    rack_id                 SMALLINT NOT NULL,
    z_slot                  SMALLINT,
    ipmi_ambient            DOUBLE PRECISION,
    ipmi_ps_input_power_w   DOUBLE PRECISION,
    ipmi_p_power_w          DOUBLE PRECISION,
    ipmi_p_mem_power_w      DOUBLE PRECISION,
    ipmi_fan_rpm_avg        DOUBLE PRECISION,
    ipmi_fan_rpm_min        DOUBLE PRECISION,
    ganglia_cpu_util_pct    DOUBLE PRECISION,  -- nullable in raw telemetry
    ganglia_gpu_power_sum_w DOUBLE PRECISION,
    ganglia_gpu_temp_max_c  DOUBLE PRECISION,
    nagios_state_max        SMALLINT,
    fan_fault_flag          SMALLINT,
    ingested_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ts, server_id)
);

CREATE INDEX IF NOT EXISTS idx_server_tel_server_ts
    ON server_telemetry (server_id, ts DESC);

CREATE INDEX IF NOT EXISTS idx_server_tel_rack_ts
    ON server_telemetry (rack_id, ts DESC);

CREATE INDEX IF NOT EXISTS idx_server_tel_alerts_ts
    ON server_telemetry (ts DESC)
    WHERE fan_fault_flag > 0 OR nagios_state_max > 0;

-- -----------------------------------------------------------------------------
-- 3. Optional ML Output Tables (for Nada, Youmna & Nouran)
-- -----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS model_predictions (
    id                  BIGSERIAL PRIMARY KEY,
    ts                  TIMESTAMPTZ NOT NULL,
    model_name          TEXT NOT NULL,          -- 'model1_temp', 'model2_cooling', 'model4_mpc'
    target_scope        TEXT NOT NULL,          -- 'server:180', 'rack:9', 'facility'
    horizon_min         INTEGER NOT NULL DEFAULT 0,
    predicted_values    JSONB NOT NULL,         -- e.g. {"pred_ambient_c": 24.3} or {"u_star": {...}}
    is_ood              BOOLEAN,                -- from Model 3 cooling-context check
    model_version       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_model_preds_lookup
    ON model_predictions (model_name, ts DESC);

CREATE TABLE IF NOT EXISTS anomaly_events (
    id              BIGSERIAL PRIMARY KEY,
    ts              TIMESTAMPTZ NOT NULL,
    server_id       SMALLINT REFERENCES servers_meta(server_id),
    unit_id         TEXT REFERENCES cooling_units_meta(unit_id),
    event_type      TEXT NOT NULL,              -- 'fan_fault', 'high_temp', 'nagios_alert', 'ood_proposal'
    severity        TEXT NOT NULL CHECK (severity IN ('warn', 'crit')),
    details         JSONB,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_anomaly_events_ts
    ON anomaly_events (ts DESC);

-- -----------------------------------------------------------------------------
-- 4. Convenience Views (Latest Tick for Unity / Dashboards)
-- -----------------------------------------------------------------------------

CREATE OR REPLACE VIEW latest_facility AS
SELECT *
FROM facility_telemetry
ORDER BY ts DESC
LIMIT 1;

CREATE OR REPLACE VIEW latest_site_weather AS
SELECT *
FROM site_weather_telemetry
ORDER BY ts DESC
LIMIT 1;

CREATE OR REPLACE VIEW latest_cooling_units AS
SELECT c.*
FROM cooling_unit_telemetry c
WHERE c.ts = (SELECT MAX(ts) FROM cooling_unit_telemetry)
ORDER BY c.unit_id;

CREATE OR REPLACE VIEW latest_chiller_plant AS
SELECT ch.*
FROM chiller_plant_telemetry ch
WHERE ch.ts = (SELECT MAX(ts) FROM chiller_plant_telemetry)
ORDER BY ch.unit_id;

CREATE OR REPLACE VIEW latest_servers AS
SELECT s.*, m.grid_x, m.grid_y, m.z_norm, m.role
FROM server_telemetry s
JOIN servers_meta m ON m.server_id = s.server_id
WHERE s.ts = (SELECT MAX(ts) FROM server_telemetry)
ORDER BY s.rack_id, s.z_slot;

-- -----------------------------------------------------------------------------
-- 5. Security (Supabase RLS: keep writes restricted to DB owner / service role)
-- -----------------------------------------------------------------------------

ALTER TABLE servers_meta            ENABLE ROW LEVEL SECURITY;
ALTER TABLE cooling_units_meta      ENABLE ROW LEVEL SECURITY;
ALTER TABLE chiller_units_meta      ENABLE ROW LEVEL SECURITY;
ALTER TABLE facility_telemetry      ENABLE ROW LEVEL SECURITY;
ALTER TABLE site_weather_telemetry  ENABLE ROW LEVEL SECURITY;
ALTER TABLE cooling_unit_telemetry  ENABLE ROW LEVEL SECURITY;
ALTER TABLE chiller_plant_telemetry ENABLE ROW LEVEL SECURITY;
ALTER TABLE server_telemetry        ENABLE ROW LEVEL SECURITY;
ALTER TABLE model_predictions       ENABLE ROW LEVEL SECURITY;
ALTER TABLE anomaly_events          ENABLE ROW LEVEL SECURITY;

-- Example read-only policies for authenticated/anon dashboards (optional):
-- CREATE POLICY read_servers_meta     ON servers_meta            FOR SELECT USING (true);
-- CREATE POLICY read_cooling_meta     ON cooling_units_meta      FOR SELECT USING (true);
-- CREATE POLICY read_chiller_meta     ON chiller_units_meta      FOR SELECT USING (true);
-- CREATE POLICY read_facility_tel     ON facility_telemetry      FOR SELECT USING (true);
-- CREATE POLICY read_site_weather_tel ON site_weather_telemetry  FOR SELECT USING (true);
-- CREATE POLICY read_cooling_tel      ON cooling_unit_telemetry  FOR SELECT USING (true);
-- CREATE POLICY read_chiller_tel      ON chiller_plant_telemetry FOR SELECT USING (true);
-- CREATE POLICY read_server_tel       ON server_telemetry        FOR SELECT USING (true);
-- CREATE POLICY read_model_preds      ON model_predictions       FOR SELECT USING (true);
-- CREATE POLICY read_anomalies        ON anomaly_events          FOR SELECT USING (true);
