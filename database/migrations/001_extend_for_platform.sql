-- =============================================================================
-- SEE DC Integrated Digital Twin Platform — Additive Migration 001
-- Target: EXISTING Supabase PostgreSQL database (`iot_db` schema)
-- Safety: PURELY ADDITIVE (CREATE TABLE IF NOT EXISTS, ALTER TABLE ADD COLUMN
--         IF NOT EXISTS, CREATE OR REPLACE VIEW). ZERO drops, ZERO data loss!
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Scenarios Registry (tracks every simulated or replayed scenario)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS scenarios (
    scenario_id          TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    description          TEXT,
    is_simulated         BOOLEAN NOT NULL DEFAULT TRUE,
    sampling_interval_s  INTEGER NOT NULL DEFAULT 300,
    start_ts             TIMESTAMPTZ,
    end_ts               TIMESTAMPTZ,
    expected_ticks       INTEGER,
    hardware_constraints JSONB DEFAULT '{"fan_min_pct": 60, "fc_capable_cracs": ["cdz1","cdz2","cdz3","cdz4"], "no_fc_cracs": ["cdz5","cdz6"]}'::jsonb,
    status               TEXT NOT NULL DEFAULT 'created' CHECK (status IN ('created','ingesting','processing','completed','failed')),
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Tag existing telemetry tables additively (nullable/defaulted so legacy rows stay valid)
ALTER TABLE facility_telemetry      ADD COLUMN IF NOT EXISTS scenario_id  TEXT;
ALTER TABLE facility_telemetry      ADD COLUMN IF NOT EXISTS is_simulated BOOLEAN DEFAULT FALSE;
ALTER TABLE site_weather_telemetry  ADD COLUMN IF NOT EXISTS scenario_id  TEXT;
ALTER TABLE cooling_unit_telemetry  ADD COLUMN IF NOT EXISTS scenario_id  TEXT;
ALTER TABLE chiller_plant_telemetry ADD COLUMN IF NOT EXISTS scenario_id  TEXT;
ALTER TABLE server_telemetry        ADD COLUMN IF NOT EXISTS scenario_id  TEXT;

CREATE INDEX IF NOT EXISTS idx_facility_scenario_ts ON facility_telemetry (scenario_id, ts);
CREATE INDEX IF NOT EXISTS idx_server_scenario_ts   ON server_telemetry   (scenario_id, ts);
CREATE INDEX IF NOT EXISTS idx_cooling_scenario_ts  ON cooling_unit_telemetry (scenario_id, ts);
CREATE INDEX IF NOT EXISTS idx_chiller_scenario_ts  ON chiller_plant_telemetry (scenario_id, ts);

-- -----------------------------------------------------------------------------
-- 2. Idempotent Processing Checkpoint Table (never processes a tick twice)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS processing_state (
    scenario_id     TEXT NOT NULL,
    ts              TIMESTAMPTZ NOT NULL,
    model_name      TEXT NOT NULL, -- 'hotspot_detection' | 'anomaly_task1' | 'anomaly_task2' | 'split_rl_16_2'
    status          TEXT NOT NULL CHECK (status IN ('pending','done','skipped','error')),
    model_version   TEXT,
    error_message   TEXT,
    processed_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (scenario_id, ts, model_name)
);

CREATE INDEX IF NOT EXISTS idx_proc_state_lookup
    ON processing_state (scenario_id, model_name, status, ts DESC);

-- -----------------------------------------------------------------------------
-- 3. Hotspot Detection Outputs (Model 1 — server & rack thermal forecasts)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS hotspot_predictions (
    scenario_id       TEXT NOT NULL,
    ts                TIMESTAMPTZ NOT NULL,
    rack_id           SMALLINT NOT NULL,
    server_id         SMALLINT NOT NULL,
    horizon_min       INTEGER NOT NULL,             -- e.g. 15 or 60
    current_temp_c    DOUBLE PRECISION,
    pred_temp_c       DOUBLE PRECISION NOT NULL,
    pred_delta_c      DOUBLE PRECISION,
    is_hotspot        BOOLEAN NOT NULL,             -- pred_temp_c >= 27.0 C (ASHRAE warn)
    severity          TEXT NOT NULL CHECK (severity IN ('NORMAL','WARN','CRIT')), -- rule-based from ASHRAE thresholds
    model_version     TEXT NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (scenario_id, ts, server_id, horizon_min)
);

CREATE INDEX IF NOT EXISTS idx_hotspot_scenario_ts ON hotspot_predictions (scenario_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_hotspot_rack_ts     ON hotspot_predictions (scenario_id, rack_id, ts DESC);

-- -----------------------------------------------------------------------------
-- 4. Anomaly Detection Outputs (Model 3 — Dual-Task: Server + Plant Residual)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS anomaly_predictions (
    scenario_id         TEXT NOT NULL,
    ts                  TIMESTAMPTZ NOT NULL,
    task_name           TEXT NOT NULL,              -- 'server_telemetry_anomaly' | 'cooling_plant_residual_anomaly'
    affected_entity     TEXT NOT NULL,              -- e.g. 'rack_9/server_180' or 'cooling_plant'
    rack_id             SMALLINT,
    server_id           SMALLINT,
    anomaly_score       DOUBLE PRECISION NOT NULL,
    threshold_warn      DOUBLE PRECISION,
    threshold_crit      DOUBLE PRECISION,
    is_anomaly          BOOLEAN NOT NULL,
    severity            TEXT NOT NULL CHECK (severity IN ('NORMAL','WARNING','CRITICAL')),
    explanation         TEXT,
    top_features        JSONB,
    model_version       TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (scenario_id, ts, task_name, affected_entity)
);

CREATE INDEX IF NOT EXISTS idx_anom_pred_scenario_ts ON anomaly_predictions (scenario_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_anom_pred_active      ON anomaly_predictions (scenario_id, ts DESC) WHERE is_anomaly = TRUE;

-- -----------------------------------------------------------------------------
-- 5. Split CRAC + Chiller RL (16+2) Optimization Decisions
--    Keeps REQUESTED vs EXECUTED (post-shield) actions strictly separate.
--    Component energies are explicitly labeled SIMULATED/ESTIMATED.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rl_decisions (
    scenario_id             TEXT NOT NULL,
    ts                      TIMESTAMPTZ NOT NULL,
    input_state             JSONB NOT NULL,         -- 22-dim policy observation summary
    requested_actions_18    JSONB NOT NULL,         -- 16 CRAC + 2 CHW raw policy outputs
    executed_actions_18     JSONB NOT NULL,         -- 16 CRAC + 2 CHW post-shield safe actions
    crac_decisions          JSONB NOT NULL,         -- per-unit cdz1..cdz6 fan/comp/fc (fc=0 for cdz5-6)
    chw_decisions           JSONB NOT NULL,         -- shared chw_sup_c & chw_flow_raw
    shield_intervened       BOOLEAN NOT NULL,
    shield_reasons          TEXT,
    pred_next_t_rack_avg_c  DOUBLE PRECISION,
    pred_next_t_rack_max_c  DOUBLE PRECISION,
    pred_next_t_sup_c       DOUBLE PRECISION,
    pred_next_t_chw_ret_c   DOUBLE PRECISION,
    pred_rack_temps_json    JSONB,
    thermal_violations      INTEGER NOT NULL DEFAULT 0,
    total_violations        INTEGER NOT NULL DEFAULT 0,
    -- SIMULATED energy accounting (NOT measured real-world actuation!)
    baseline_p_cool_kw      DOUBLE PRECISION NOT NULL,
    optimized_p_cool_kw     DOUBLE PRECISION NOT NULL,
    baseline_cooling_kwh    DOUBLE PRECISION NOT NULL,
    optimized_cooling_kwh   DOUBLE PRECISION NOT NULL,
    saved_cooling_kwh       DOUBLE PRECISION NOT NULL,
    saving_pct_step         DOUBLE PRECISION,
    sim_p_fan_kw_est        DOUBLE PRECISION,
    sim_p_comp_kw_est       DOUBLE PRECISION,
    sim_p_cdz_kw_est        DOUBLE PRECISION,
    sim_p_chiller_kw_est    DOUBLE PRECISION,
    sim_p_pump_kw_est       DOUBLE PRECISION,
    sim_p_other_kw_est      DOUBLE PRECISION,
    it_load_kw              DOUBLE PRECISION,
    policy_version          TEXT NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (scenario_id, ts)
);

CREATE INDEX IF NOT EXISTS idx_rl_decisions_scenario_ts ON rl_decisions (scenario_id, ts DESC);

-- -----------------------------------------------------------------------------
-- 6. Scenario Summaries (Overall Weekly / Completed-Run Rollup)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS scenario_summaries (
    scenario_id               TEXT PRIMARY KEY REFERENCES scenarios(scenario_id) ON DELETE CASCADE,
    start_ts                  TIMESTAMPTZ,
    end_ts                    TIMESTAMPTZ,
    duration_hours            DOUBLE PRECISION,
    total_ticks_received      INTEGER NOT NULL DEFAULT 0,
    total_ticks_processed     INTEGER NOT NULL DEFAULT 0,
    hotspot_count             INTEGER NOT NULL DEFAULT 0,
    affected_racks_hotspot    JSONB,
    anomaly_count_server      INTEGER NOT NULL DEFAULT 0,
    anomaly_count_plant       INTEGER NOT NULL DEFAULT 0,
    affected_equipment_anom   JSONB,
    rl_decision_count         INTEGER NOT NULL DEFAULT 0,
    crac_action_stats         JSONB,
    chw_control_stats         JSONB,
    shield_interventions      INTEGER NOT NULL DEFAULT 0,
    thermal_violations        INTEGER NOT NULL DEFAULT 0,
    total_violations          INTEGER NOT NULL DEFAULT 0,
    baseline_cooling_kwh      DOUBLE PRECISION,
    optimized_cooling_kwh     DOUBLE PRECISION,
    total_saved_kwh           DOUBLE PRECISION,
    total_saving_pct          DOUBLE PRECISION,
    daily_savings_json        JSONB,
    model_status              JSONB,
    processing_status         TEXT NOT NULL DEFAULT 'partial',
    updated_at                TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- -----------------------------------------------------------------------------
-- 7. Grafana-Friendly Live & Historical Views
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_grafana_latest_rl AS
SELECT *
FROM rl_decisions
ORDER BY ts DESC
LIMIT 1;

CREATE OR REPLACE VIEW v_grafana_latest_hotspots AS
SELECT hp.*
FROM hotspot_predictions hp
JOIN (
    SELECT scenario_id, MAX(ts) AS max_ts
    FROM hotspot_predictions
    GROUP BY scenario_id
) m ON hp.scenario_id = m.scenario_id AND hp.ts = m.max_ts
ORDER BY hp.pred_temp_c DESC;

CREATE OR REPLACE VIEW v_grafana_active_anomalies AS
SELECT *
FROM anomaly_predictions
WHERE is_anomaly = TRUE
ORDER BY ts DESC;

CREATE OR REPLACE VIEW v_grafana_daily_energy AS
SELECT
    scenario_id,
    date_trunc('day', ts) AS day,
    COUNT(*) AS ticks,
    SUM(baseline_cooling_kwh)  AS baseline_cooling_kwh,
    SUM(optimized_cooling_kwh) AS optimized_cooling_kwh,
    SUM(saved_cooling_kwh)     AS saved_cooling_kwh,
    CASE WHEN SUM(baseline_cooling_kwh) > 0
         THEN 100.0 * SUM(saved_cooling_kwh) / SUM(baseline_cooling_kwh)
         ELSE 0 END AS saving_pct,
    SUM(thermal_violations)    AS thermal_violations,
    SUM(CASE WHEN shield_intervened THEN 1 ELSE 0 END) AS shield_interventions
FROM rl_decisions
GROUP BY scenario_id, date_trunc('day', ts)
ORDER BY scenario_id, day;

-- Enable RLS (writes stay restricted to DB owner / service role)
ALTER TABLE scenarios            ENABLE ROW LEVEL SECURITY;
ALTER TABLE processing_state     ENABLE ROW LEVEL SECURITY;
ALTER TABLE hotspot_predictions  ENABLE ROW LEVEL SECURITY;
ALTER TABLE anomaly_predictions  ENABLE ROW LEVEL SECURITY;
ALTER TABLE rl_decisions         ENABLE ROW LEVEL SECURITY;
ALTER TABLE scenario_summaries   ENABLE ROW LEVEL SECURITY;
