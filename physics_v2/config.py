"""
Configuration, verified geometry, and explicit Hard Safety Limits for the
5-Phase Data Center Physics Simulator & Closed-Loop RL Benchmark.

Verified geometry comes strictly from:
  - team_data_v2/05_for_Nouran_3D_Unity/twin_scene_v2.json
  - team_data_v2/03_for_Nourhan_Physics/topology_verified_racks_only.csv

CRAC floor coordinates (cdz1..cdz6) are explicitly NULL in raw metadata, so NO
Euclidean rack-to-CRAC distances are assumed anywhere.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR.parent
TEAM_DATA_DIR = DATASET_ROOT / "team_data_v2"

MODEL1_PARQUET = TEAM_DATA_DIR / "01_for_Nada_Model1_Temp_and_MPC" / "model1_server_temp_5m.parquet"
MODEL2_PARQUET = TEAM_DATA_DIR / "02_for_Youmna_Model2_Cooling_and_Model3_Anomaly" / "model2_cooling_power_5m.parquet"
TOPOLOGY_CSV = (BASE_DIR / "topology_verified_racks_only.csv") if (BASE_DIR / "topology_verified_racks_only.csv").exists() else (TEAM_DATA_DIR / "03_for_Nourhan_Physics" / "topology_verified_racks_only.csv")
TWIN_SCENE_JSON = (BASE_DIR / "twin_scene_v2.json") if (BASE_DIR / "twin_scene_v2.json").exists() else (TEAM_DATA_DIR / "05_for_Nouran_3D_Unity" / "twin_scene_v2.json")
PHYSICS_CONFIG_JSON = TEAM_DATA_DIR / "03_for_Nourhan_Physics" / "physics_config.json"

RESULTS_DIR = BASE_DIR / "results_v2"

# ---------------------------------------------------------------------------
# Verified Data Center Topology (6 Marconi100 racks, 120 GPU servers)
# ---------------------------------------------------------------------------
RACK_IDS = [9, 10, 25, 26, 41, 42]
N_RACKS = len(RACK_IDS)
CONTROL_STEP_SEC = 300.0  # 5-minute control interval
SUBSTEPS = 10             # 30-second internal ODE integration step
SUBSTEP_DT_SEC = CONTROL_STEP_SEC / SUBSTEPS

# Control vector ordering (shared across all phases, shield, PID, RL, MPC)
CONTROL_NAMES = [
    "fan_speed_pct",        # vertiv_avg_Fan_Speed (%)
    "compressor_pct",       # vertiv_avg_Compressor_Utilization (%)
    "free_cooling_status",  # vertiv_avg_Free_Cooling_Status (0..1)
    "chw_supply_temp_c",    # schneider_Temp_mandata_c (C)
    "chw_flow_raw",         # schneider_Portata_1 (sensor flow units)
]
N_CONTROLS = len(CONTROL_NAMES)

# Physical constants
HEAT_DISSIPATION_RATIO = 0.98
AIR_SPECIFIC_HEAT_KJ_PER_KG_K = 1.006
AIR_DENSITY_KG_PER_M3 = 1.2

# Thermal targets / ASHRAE A1 limits
TEMP_WARN_C = 27.0       # ASHRAE A1 recommended upper inlet temp
TEMP_OPS_C = 29.0        # Operational soft target (below historical p99)
TEMP_HARD_MAX_C = 30.0   # Hard Safety Shield rack hotspot ceiling (strictly < 32 C)
TEMP_CRIT_C = 32.0       # ASHRAE A1 allowable critical limit
GPU_WARN_C = 80.0        # GPU thermal warning limit
GPU_HARD_MAX_C = 85.0    # Hard GPU die temperature limit


@dataclass(frozen=True)
class HardLimits:
    """Explicit hard operational & safety constraints enforced by SafetyShield."""
    # Thermal constraints
    rack_avg_max_c: float = 27.5
    rack_max_hard_c: float = TEMP_HARD_MAX_C     # 30.0 C (strictly below 32 C ASHRAE crit)
    rack_crit_ashrae_c: float = TEMP_CRIT_C      # 32.0 C
    gpu_max_hard_c: float = GPU_HARD_MAX_C       # 85.0 C
    supply_air_min_c: float = 15.0
    supply_air_max_c: float = 27.0

    # Actuator operating ranges (physical plant limits)
    fan_min_pct: float = 45.0
    fan_max_pct: float = 100.0
    comp_min_pct: float = 0.0
    comp_max_pct: float = 100.0
    fc_min: float = 0.0
    fc_max: float = 1.0
    chw_sup_min_c: float = 15.0
    chw_sup_max_c: float = 22.0
    chw_flow_min_raw: float = 2000.0   # minimum safe evaporator/pump flow
    chw_flow_max_raw: float = 7000.0

    # Free-cooling weather restriction
    fc_max_outdoor_c: float = 18.0
    fc_min_approach_c: float = 1.0     # require T_out <= T_chw_sup - 1.0 C

    # Maximum actuator change per 5-minute timestep (slew/ramp-rate limits)
    max_delta_fan_pct: float = 6.0
    max_delta_comp_pct: float = 10.0
    max_delta_fc: float = 0.25
    max_delta_chw_sup_c: float = 0.50
    max_delta_chw_flow: float = 400.0

    def action_lo(self) -> np.ndarray:
        return np.array([
            self.fan_min_pct, self.comp_min_pct, self.fc_min,
            self.chw_sup_min_c, self.chw_flow_min_raw,
        ], dtype=np.float64)

    def action_hi(self) -> np.ndarray:
        return np.array([
            self.fan_max_pct, self.comp_max_pct, self.fc_max,
            self.chw_sup_max_c, self.chw_flow_max_raw,
        ], dtype=np.float64)

    def max_deltas(self) -> np.ndarray:
        return np.array([
            self.max_delta_fan_pct, self.max_delta_comp_pct, self.max_delta_fc,
            self.max_delta_chw_sup_c, self.max_delta_chw_flow,
        ], dtype=np.float64)

    def to_dict(self) -> dict:
        return asdict(self)


HARD_LIMITS = HardLimits()

# Real controllable equipment scopes supported by Marconi100 telemetry:
#   - cdz1..cdz4: 4 free-cooling-capable CRAC units (2/3 of CRAC capacity)
#   - cdz1..cdz6: all 6 CRAC units (cdz5..6 have NO free cooling in raw data)
#   - chiller:    1 Schneider chilled-water plant (T_chw_sup + chw_flow)
EQUIPMENT_SCOPES = {
    "crac_4_fc": {
        "label": "4 FC-Capable CRACs (cdz1-4)",
        "controllable_crac_frac": 4.0 / 6.0,
        "controls_chw": False,
        "description": "Controls cdz1-4 share of air-side fan/comp/free-cooling; cdz5-6 & chiller follow PID baseline.",
    },
    "crac_6_all": {
        "label": "All 6 CRACs (cdz1-6, air-side)",
        "controllable_crac_frac": 1.0,
        "controls_chw": False,
        "description": "Controls all 6 CRAC units (fan/comp/free-cooling); chiller plant follows PID baseline.",
    },
    "all_plant": {
        "label": "All Equipment (6 CRACs + Chiller)",
        "controllable_crac_frac": 1.0,
        "controls_chw": True,
        "description": "Controls all 6 CRAC units plus Schneider chiller CHW supply temp and flow.",
    },
}


@dataclass(frozen=True)
class RoomGeometry:
    """Verified room and rack layout loaded from twin_scene_v2.json."""
    length_m: float
    width_m: float
    height_m: float
    volume_m3: float
    rack_coords_m: np.ndarray     # shape (N_RACKS, 2): (x_m, y_m)
    adjacency_weights: np.ndarray # shape (N_RACKS, N_RACKS), zero diagonal
    crac_coords_verified: bool = False


def load_room_geometry() -> RoomGeometry:
    """Load verified rack coordinates and build rack-to-rack coupling matrix."""
    with open(TWIN_SCENE_JSON, "r", encoding="utf-8") as f:
        scene = json.load(f)

    room = scene["room"]
    length_m = float(room["length_m"])
    width_m = float(room["width_m"])
    height_m = float(room["height_m"])

    rack_map = {int(r["rack_id"]): r for r in scene["racks"]}
    coords = np.array(
        [[float(rack_map[rid]["x_m"]), float(rack_map[rid]["y_m"])] for rid in RACK_IDS],
        dtype=np.float64,
    )

    cutoff_m = 3.0
    sigma_m = 1.5
    weights = np.zeros((N_RACKS, N_RACKS), dtype=np.float64)
    for i in range(N_RACKS):
        for j in range(N_RACKS):
            if i == j:
                continue
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if dist <= cutoff_m:
                weights[i, j] = np.exp(-0.5 * (dist / sigma_m) ** 2)

    return RoomGeometry(
        length_m=length_m,
        width_m=width_m,
        height_m=height_m,
        volume_m3=length_m * width_m * height_m,
        rack_coords_m=coords,
        adjacency_weights=weights,
        crac_coords_verified=False,
    )


def get_control_bounds(mode: str, train_controls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return lower/upper control bounds strictly respecting HARD_LIMITS."""
    hl = HARD_LIMITS
    if mode == "observed_p05_p95":
        lo = np.quantile(train_controls, 0.05, axis=0)
        hi = np.quantile(train_controls, 0.95, axis=0)
        hi = np.maximum(hi, lo + np.array([1.0, 2.0, 0.1, 0.1, 100.0]))
        lo = np.maximum(lo, hl.action_lo())
        hi = np.minimum(hi, hl.action_hi())
        return lo.astype(np.float64), hi.astype(np.float64)

    if mode == "physical_safe":
        return hl.action_lo(), hl.action_hi()

    raise ValueError(f"Unknown bounds mode: {mode!r}")
