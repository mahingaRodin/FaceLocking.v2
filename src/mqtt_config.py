"""
Shared MQTT topic names for the FaceLocking / BENAX speaker-tracking stack.

Topic root uses arise/solo-leveling — change here once, then mirror in:
  - addons/mqtt_servo_tracking/esp8266/face_tracker_servo/face_tracker_servo.ino
  - dashboard/index.html (default input values)
"""

MQTT_TOPIC_ROOT = "arise/solo-leveling"

DEFAULT_MOVEMENT_TOPIC = f"{MQTT_TOPIC_ROOT}/movement"
DEFAULT_STATUS_TOPIC = f"{MQTT_TOPIC_ROOT}/status"

DEFAULT_MQTT_BROKER = "157.173.101.159"
DEFAULT_MQTT_PORT = 1883
DEFAULT_MQTT_WS_URL = "ws://157.173.101.159:9001"

DEFAULT_ESP_CLIENT_ID = "arise-solo-leveling-servo"
DEFAULT_PYTHON_CLIENT_PREFIX = "arise-solo-leveling-pc"
