"""
BENAX assessment MQTT motion command vocabulary.

Primary commands (per project specification):
  MOVED_LEFT, MOVED_RIGHT, CENTERED, STOPPED, OUT_OF_FRAME

Legacy aliases (LEFT, RIGHT, CENTER, IDLE, SEARCH) are accepted on the ESP8266
subscriber for backward compatibility but should not be published by new code.
"""
from __future__ import annotations

from typing import Dict, Iterable, Set

# Primary BENAX / assessment commands
CMD_MOVED_LEFT = "MOVED_LEFT"
CMD_MOVED_RIGHT = "MOVED_RIGHT"
CMD_CENTERED = "CENTERED"
CMD_STOPPED = "STOPPED"
CMD_OUT_OF_FRAME = "OUT_OF_FRAME"

ALL_COMMANDS: Set[str] = {
    CMD_MOVED_LEFT,
    CMD_MOVED_RIGHT,
    CMD_CENTERED,
    CMD_STOPPED,
    CMD_OUT_OF_FRAME,
}

# Map legacy published names to BENAX names (for migration / parsing)
LEGACY_TO_BENAX: Dict[str, str] = {
    "LEFT": CMD_MOVED_LEFT,
    "RIGHT": CMD_MOVED_RIGHT,
    "CENTER": CMD_CENTERED,
    "IDLE": CMD_STOPPED,
    "SEARCH": CMD_OUT_OF_FRAME,
}

BENAX_TO_LEGACY: Dict[str, str] = {v: k for k, v in LEGACY_TO_BENAX.items()}


def normalize_command(command: str) -> str:
    """Return the canonical BENAX command name."""
    key = str(command or CMD_STOPPED).strip().upper()
    if key in ALL_COMMANDS:
        return key
    return LEGACY_TO_BENAX.get(key, CMD_STOPPED)


def is_tracking_command(command: str) -> bool:
    return normalize_command(command) in {
        CMD_MOVED_LEFT,
        CMD_MOVED_RIGHT,
        CMD_CENTERED,
    }


def is_search_command(command: str) -> bool:
    return normalize_command(command) == CMD_OUT_OF_FRAME
