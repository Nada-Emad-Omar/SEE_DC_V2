"""Central configuration loader for portable SEE DC Digital Twin (Pipeline + MQTT + DB)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PLATFORM_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PLATFORM_ROOT / ".env", override=False)


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MQTTProfile:
    name: str
    host: str
    port: int
    transport: str
    ws_path: str
    use_tls: bool
    username: str | None
    password: str | None
    topic: str
    qos: int
    keepalive: int
    clean_session: bool
    client_id: str | None


def get_mqtt_profile(broker: str | None = None, prompt_if_missing: bool = False) -> MQTTProfile:
    """Resolve MQTT connection settings for either `hivemq` or `local` broker."""
    selected = (broker or os.getenv("MQTT_BROKER_PROFILE") or "").strip().lower()
    if not selected and prompt_if_missing:
        ans = input("Select MQTT broker [1=hivemq (mqtt-dashboard.com:8884 WSS), 2=local (127.0.0.1:1883 TCP)]: ").strip().lower()
        selected = "local" if ans in {"2", "local", "mosquitto"} else "hivemq"
    if not selected:
        selected = "hivemq"

    topic = os.getenv("MQTT_TOPIC", "dc/gateway/tick")
    qos = int(os.getenv("MQTT_QOS", "1"))
    keepalive = int(os.getenv("MQTT_KEEPALIVE", "60"))
    clean_session = _bool_env("MQTT_CLEAN_SESSION", True)
    client_id = (os.getenv("MQTT_CLIENT_ID") or "").strip() or None

    if selected in {"local", "mosquitto"}:
        return MQTTProfile(
            name="local",
            host=os.getenv("LOCAL_MQTT_HOST", "127.0.0.1"),
            port=int(os.getenv("LOCAL_MQTT_PORT", "1883")),
            transport=os.getenv("LOCAL_MQTT_TRANSPORT", "tcp").strip().lower(),
            ws_path="/mqtt",
            use_tls=_bool_env("LOCAL_MQTT_TLS", False),
            username=None,
            password=None,
            topic=topic,
            qos=qos,
            keepalive=keepalive,
            clean_session=clean_session,
            client_id=client_id,
        )

    return MQTTProfile(
        name="hivemq",
        host=os.getenv("MQTT_HOST", "mqtt-dashboard.com"),
        port=int(os.getenv("MQTT_PORT", "8884")),
        transport=os.getenv("MQTT_TRANSPORT", "websockets").strip().lower(),
        ws_path=os.getenv("MQTT_WS_PATH", "/mqtt") or "/mqtt",
        use_tls=_bool_env("MQTT_TLS", True),
        username=os.getenv("MQTT_USERNAME") or None,
        password=os.getenv("MQTT_PASSWORD") or None,
        topic=topic,
        qos=qos,
        keepalive=keepalive,
        clean_session=clean_session,
        client_id=client_id,
    )


def get_paths() -> dict[str, Path]:
    phys_dir = PLATFORM_ROOT / "physics_v2"
    active_dir = PLATFORM_ROOT / "checkpoints" / "active_a1_11_55"
    m3_dir = PLATFORM_ROOT / "models" / "anomaly_detection" / "artifacts"
    test_set_dir = PLATFORM_ROOT / "data" / "test_set"

    return {
        "physics_sim_dir": phys_dir,
        "model3_bundle": (m3_dir / "model3_anomaly_detector_final.joblib").resolve(),
        "model3_script_dir": m3_dir.resolve(),
        "topology_csv": phys_dir / "topology_verified_racks_only.csv",
        "physics_params_v2": phys_dir / "physics_params_v2.json",
        "rl_checkpoints_root": PLATFORM_ROOT / "checkpoints",
        "split_crac_weights": active_dir / "pol_split_a1_32c_fc4_crac16.npz",
        "split_chiller_weights": active_dir / "pol_split_a1_32c_fc4_chw2.npz",
        "split_active_config": active_dir / "profile_config.json",
        "hotspot_artifact": PLATFORM_ROOT / "models" / "hotspot_detection" / "artifacts" / "model1_hotspot_bundle.joblib",
        "sample_gateway_tick": PLATFORM_ROOT / "mqtt" / "sample_gateway_tick.json",
        "test_set_dir": test_set_dir,
        "test_multiseason_5m_gz": test_set_dir / "marconi100_test_multiseason_4x12h_5m.jsonl.gz",
        "test_cooling_281h_gz": PLATFORM_ROOT / "datasets" / "marconi100_test_cooling_all_281h.csv.gz",
    }


def get_database_url() -> str | None:
    return os.getenv("DATABASE_URL") or None


RACK_IDS = (9, 10, 25, 26, 41, 42)
CRAC_IDS = ("cdz1", "cdz2", "cdz3", "cdz4", "cdz5", "cdz6")
FC_CAPABLE_CRACS = ("cdz1", "cdz2", "cdz3", "cdz4")
NO_FC_CRACS = ("cdz5", "cdz6")
ACTIVE_RL_PROFILE = os.getenv("RL_PROFILE", "active_a1_11_55")
MIN_FAN_SPEED_PCT = 45.0
MIN_FAN_SPEED_GROUNDED_PCT = 60.0
HOTSPOT_WARN_C = 27.0
HOTSPOT_HARD_C = 30.0
HOTSPOT_CRIT_ASHRAE_C = 32.0
GPU_HARD_MAX_C = 85.0
STEP_MINUTES = 5
STEP_HOURS = STEP_MINUTES / 60.0
