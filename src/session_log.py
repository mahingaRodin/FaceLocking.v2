"""
Assessment evidence logging: speaker ID, confidence, timestamps, motor commands.

Writes CSV (and optional JSON lines) under logs/ for system validation.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


CSV_FIELDS = [
    "timestamp_iso",
    "unix_time",
    "speaker_id",
    "confidence",
    "motor_command",
    "error_x_px",
    "faces_detected",
    "speaker_visible",
    "locked",
    "event",
]


@dataclass
class SessionLogger:
    log_dir: Path = field(default_factory=lambda: Path("logs"))
    session_tag: Optional[str] = None
    _csv_path: Optional[Path] = field(default=None, init=False)
    _jsonl_path: Optional[Path] = field(default=None, init=False)
    _csv_file: Any = field(default=None, init=False)
    _csv_writer: Any = field(default=None, init=False)
    _rows: int = field(default=0, init=False)
    _last_command: Optional[str] = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        tag = self.session_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
        self._csv_path = self.log_dir / f"session_{tag}.csv"
        self._jsonl_path = self.log_dir / f"session_{tag}.jsonl"
        self._csv_file = self._csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS)
        self._csv_writer.writeheader()
        self._csv_file.flush()

    @property
    def csv_path(self) -> Path:
        return self._csv_path  # type: ignore[return-value]

    def log(
        self,
        *,
        speaker_id: Optional[str],
        confidence: float,
        motor_command: str,
        error_x_px: float = 0.0,
        faces_detected: int = 0,
        speaker_visible: bool = False,
        locked: bool = False,
        event: str = "frame",
        force: bool = False,
    ) -> None:
        cmd = motor_command
        if not force and event == "frame" and cmd == self._last_command:
            return
        self._last_command = cmd

        now = datetime.now()
        row = {
            "timestamp_iso": now.isoformat(timespec="milliseconds"),
            "unix_time": f"{now.timestamp():.3f}",
            "speaker_id": speaker_id or "",
            "confidence": f"{confidence:.4f}",
            "motor_command": cmd,
            "error_x_px": f"{error_x_px:.1f}",
            "faces_detected": str(faces_detected),
            "speaker_visible": str(speaker_visible),
            "locked": str(locked),
            "event": event,
        }
        self._csv_writer.writerow(row)
        self._csv_file.flush()
        self._rows += 1

        payload: Dict[str, object] = dict(row)
        payload["confidence"] = confidence
        payload["error_x_px"] = error_x_px
        payload["faces_detected"] = faces_detected
        payload["speaker_visible"] = speaker_visible
        payload["locked"] = locked
        with self._jsonl_path.open("a", encoding="utf-8") as jf:  # type: ignore[union-attr]
            jf.write(json.dumps(payload) + "\n")

    def log_event(
        self,
        event: str,
        *,
        speaker_id: Optional[str] = None,
        confidence: float = 0.0,
        motor_command: str = "STOPPED",
        **kwargs: object,
    ) -> None:
        self.log(
            speaker_id=speaker_id,
            confidence=confidence,
            motor_command=motor_command,
            event=event,
            force=True,
            faces_detected=int(kwargs.get("faces_detected", 0)),  # type: ignore[arg-type]
            speaker_visible=bool(kwargs.get("speaker_visible", False)),
            locked=bool(kwargs.get("locked", False)),
            error_x_px=float(kwargs.get("error_x_px", 0.0)),  # type: ignore[arg-type]
        )

    def close(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None

    def summary(self) -> str:
        return f"{self._rows} log entries -> {self._csv_path}"
