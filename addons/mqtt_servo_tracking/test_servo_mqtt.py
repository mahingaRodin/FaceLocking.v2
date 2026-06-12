#!/usr/bin/env python3
"""
MQTT servo motor test — publishes movement commands to the ESP8266.

Use this AFTER servo_motor_test.ino confirms hardware works, and AFTER
face_tracker_servo.ino is flashed with correct Wi-Fi + topic settings.

Run from repo root:
  py addons/mqtt_servo_tracking/test_servo_mqtt.py

Optional:
  py addons/mqtt_servo_tracking/test_servo_mqtt.py --seconds 30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import paho.mqtt.client as mqtt
except ImportError:
    print("Install paho-mqtt: py -m pip install paho-mqtt")
    raise SystemExit(1)

from src.mqtt_config import (
    DEFAULT_MOVEMENT_TOPIC,
    DEFAULT_MQTT_BROKER,
    DEFAULT_MQTT_PORT,
    DEFAULT_PYTHON_CLIENT_PREFIX,
)
from src.mqtt_commands import (
    CMD_CENTERED,
    CMD_MOVED_LEFT,
    CMD_MOVED_RIGHT,
    CMD_OUT_OF_FRAME,
    CMD_STOPPED,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Publish test MQTT commands to move the servo.")
    p.add_argument("--broker", default=DEFAULT_MQTT_BROKER)
    p.add_argument("--port", type=int, default=DEFAULT_MQTT_PORT)
    p.add_argument("--topic", default=DEFAULT_MOVEMENT_TOPIC)
    p.add_argument("--seconds", type=float, default=20.0, help="Seconds per test phase.")
    p.add_argument("--interval", type=float, default=0.12, help="Publish interval (seconds).")
    return p.parse_args()


def publish_loop(client: mqtt.Client, topic: str, command: str, seconds: float, interval: float) -> None:
    print(f"  -> {command} for {seconds:.1f}s")
    end = time.time() + seconds
    while time.time() < end:
        client.publish(topic, command, qos=0)
        time.sleep(interval)


def main() -> None:
    args = parse_args()
    client_id = f"{DEFAULT_PYTHON_CLIENT_PREFIX}-test-{int(time.time())}"

    print("MQTT Servo Test")
    print(f"  Broker: {args.broker}:{args.port}")
    print(f"  Topic:  {args.topic}")
    print("  Watch the servo and ESP Serial Monitor for [MQTT] Received lines.")
    print()

    client = mqtt.Client(client_id=client_id, protocol=mqtt.MQTTv311)
    client.connect(args.broker, args.port, keepalive=30)

    phases = [
        ("CENTERED", CMD_CENTERED),
        ("MOVED_LEFT", CMD_MOVED_LEFT),
        ("MOVED_RIGHT", CMD_MOVED_RIGHT),
        ("OUT_OF_FRAME (search sweep)", CMD_OUT_OF_FRAME),
        ("STOPPED", CMD_STOPPED),
    ]

    try:
        for label, cmd in phases:
            print(f"Phase: {label}")
            publish_loop(client, args.topic, cmd, args.seconds, args.interval)
        print("Done. Servo should have: centered -> left -> right -> sweep -> stop.")
    except KeyboardInterrupt:
        client.publish(args.topic, CMD_STOPPED, qos=0)
        print("\nStopped by user.")
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()
