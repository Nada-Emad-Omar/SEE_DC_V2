"""MQTT Publisher for SEE DC Platform (`dc/gateway/tick`).

Supports BOTH:
  - `hivemq`: existing HiveMQ WSS broker (`mqtt-dashboard.com:8884/mqtt`)
  - `local`:  local Mosquitto TCP broker (`127.0.0.1:1883`)

If --broker is omitted, prompts interactively!
"""

from __future__ import annotations

import argparse
import json
import logging
import ssl
import time
import uuid
from pathlib import Path

import paho.mqtt.client as mqtt

from config.settings import MQTTProfile, get_mqtt_profile

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("mqtt_publisher")


def build_client(profile: MQTTProfile, suffix: str = "pub") -> mqtt.Client:
    cid = profile.client_id or f"see-dc-{suffix}-{uuid.uuid4().hex[:8]}"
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


def publish_ticks_file(
    path: Path,
    broker: str | None = None,
    interval_s: float = 0.05,
    limit: int = 0,
    prompt_if_missing: bool = True,
) -> int:
    profile = get_mqtt_profile(broker=broker, prompt_if_missing=prompt_if_missing)
    client = build_client(profile, suffix="pub")

    log.info(
        "Connecting publisher to [%s] %s:%d (transport=%s, TLS=%s, topic=%s)",
        profile.name, profile.host, profile.port, profile.transport, profile.use_tls, profile.topic,
    )
    client.connect(profile.host, profile.port, keepalive=profile.keepalive)
    client.loop_start()

    sent = 0
    try:
        name_l = path.name.lower()
        if name_l.endswith(".jsonl") or name_l.endswith(".jsonl.gz"):
            import gzip
            opener = gzip.open if name_l.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    tick = json.loads(line)
                    body = json.dumps(tick)
                    info = client.publish(profile.topic, body, qos=profile.qos)
                    info.wait_for_publish(timeout=15)
                    sent += 1
                    if sent == 1 or sent % 100 == 0:
                        log.info("Published %d ticks (latest ts=%s, scenario=%s, %d bytes)",
                                 sent, tick.get("ts"), tick.get("scenario_id"), len(body))
                    if limit > 0 and sent >= limit:
                        break
                    if interval_s > 0:
                        time.sleep(interval_s)
        else:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            ticks = [loaded] if isinstance(loaded, dict) else loaded
            if limit > 0:
                ticks = ticks[:limit]
            for tick in ticks:
                body = json.dumps(tick)
                info = client.publish(profile.topic, body, qos=profile.qos)
                info.wait_for_publish(timeout=15)
                sent += 1
                if sent == 1 or sent % 100 == 0 or sent == len(ticks):
                    log.info("Published %d/%d ticks (latest ts=%s)", sent, len(ticks), tick.get("ts"))
                if interval_s > 0 and sent < len(ticks):
                    time.sleep(interval_s)
    finally:
        client.loop_stop()
        client.disconnect()
    log.info("Publisher done: %d tick(s) published via [%s].", sent, profile.name)
    return sent


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish SEE DC JSON/JSONL ticks to MQTT.")
    parser.add_argument("--file", type=Path, required=True, help="JSON tick or JSONL scenario file.")
    parser.add_argument("--broker", choices=["hivemq", "local"], default=None, help="MQTT broker profile.")
    parser.add_argument("--interval", type=float, default=0.05, help="Delay (s) between ticks.")
    parser.add_argument("--limit", type=int, default=0, help="Max ticks to publish (0 = all).")
    args = parser.parse_args()
    publish_ticks_file(args.file, broker=args.broker, interval_s=args.interval, limit=args.limit, prompt_if_missing=True)


if __name__ == "__main__":
    main()
