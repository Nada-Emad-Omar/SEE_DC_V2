-- =============================================================================
-- Migration: old v2 schema -> Aya's `dc/gateway/tick` schema
--
-- Run this in Supabase SQL Editor ONLY IF you already executed the old
-- `supabase_schema.sql` earlier. (For a brand-new DB, run `supabase_schema.sql`.)
-- =============================================================================

BEGIN;

-- 1. Drop dependent views before altering columns
DROP VIEW IF EXISTS latest_facility;
DROP VIEW IF EXISTS latest_site_weather;
DROP VIEW IF EXISTS latest_cooling_units;
DROP VIEW IF EXISTS latest_chiller_plant;
DROP VIEW IF EXISTS latest_servers;

-- 2. New metadata table for chiller_plant
CREATE TABLE IF NOT EXISTS chiller_units_meta (
    unit_id TEXT PRIMARY KEY,
    notes   TEXT
);

INSERT INTO chiller_units_meta (unit_id, notes)
VALUES ('chiller_active', 'Active chiller plant aggregate from Schneider telemetry.')
ON CONFLICT (unit_id) DO NOTHING;

-- 3. New time-series tables: site_weather & chiller_plant
CREATE TABLE IF NOT EXISTS site_weather_telemetry (
    ts                      TIMESTAMPTZ PRIMARY KEY,
    weather_temp_c          DOUBLE PRECISION,
    weather_humidity_pct    DOUBLE PRECISION,
    weather_wind_speed_ms   DOUBLE PRECISION,
    ingested_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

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

-- 4. Align facility_telemetry (remove moved/removed columns)
ALTER TABLE facility_telemetry
    DROP COLUMN IF EXISTS schema_version,
    DROP COLUMN IF EXISTS schneider_temp_mandata_c,
    DROP COLUMN IF EXISTS schneider_portata_1,
    DROP COLUMN IF EXISTS vertiv_avg_supply_air_temperature,
    DROP COLUMN IF EXISTS vertiv_avg_fan_speed,
    DROP COLUMN IF EXISTS vertiv_avg_compressor_utilization,
    DROP COLUMN IF EXISTS vertiv_avg_free_cooling_status,
    DROP COLUMN IF EXISTS weather_temp_c,
    DROP COLUMN IF EXISTS weather_humidity_pct;

-- 5. Align cooling_unit_telemetry (add new Vertiv columns)
ALTER TABLE cooling_unit_telemetry
    ADD COLUMN IF NOT EXISTS vertiv_return_air_temperature           DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS vertiv_supply_air_temperature_set_point DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS vertiv_return_humidity                  DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS vertiv_free_cooling_status              DOUBLE PRECISION;

-- 6. Align server_telemetry (add new IPMI/Ganglia columns, drop removed ones)
DROP INDEX IF EXISTS idx_server_tel_status_ts;

ALTER TABLE server_telemetry
    ADD COLUMN IF NOT EXISTS ipmi_p_power_w         DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS ipmi_p_mem_power_w     DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS ipmi_fan_rpm_min       DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS ganglia_gpu_temp_max_c DOUBLE PRECISION,
    DROP COLUMN IF EXISTS is_server_online,
    DROP COLUMN IF EXISTS status;

CREATE INDEX IF NOT EXISTS idx_server_tel_alerts_ts
    ON server_telemetry (ts DESC)
    WHERE fan_fault_flag > 0 OR nagios_state_max > 0;

-- 7. Recreate convenience views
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

-- 8. Enable RLS on the new tables
ALTER TABLE chiller_units_meta      ENABLE ROW LEVEL SECURITY;
ALTER TABLE site_weather_telemetry  ENABLE ROW LEVEL SECURITY;
ALTER TABLE chiller_plant_telemetry ENABLE ROW LEVEL SECURITY;

COMMIT;
