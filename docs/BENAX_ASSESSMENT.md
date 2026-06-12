# BENAX Assessment Compliance

This document maps the **Intelligent Robotics / BENAX Technologies** brief (`docs/Intelligent Robotics.pdf`) to the FaceLocking implementation.

## Requirement checklist

| PDF requirement | Implementation | Status |
|-----------------|----------------|--------|
| 10–30 enrollment samples | `src/enroll.py` — min 10, max 30 samples | Done |
| Single facial profile (embedding) | Mean L2-normalized ArcFace template in `data/db/face_db.npz` | Done |
| Single-identity recognition | `recognize_mqtt.py` — only enrolled speaker labeled; others **IGNORED** | Done |
| Speaker lock / auto-track | `--auto-lock` (default ON) locks enrolled speaker automatically | Done |
| Ignore other faces in frame | Non-speaker boxes shown gray as IGNORED | Done |
| Horizontal tracking error | `compute_face_error_x()` — face center vs frame center | Done |
| Smoothing + deadband | EMA (`--error-smooth-alpha`), deadzone (`--deadzone-px`), hysteresis | Done |
| MQTT motor commands | BENAX vocabulary via `src/mqtt_commands.py` | Done |
| ESP8266 subscriber | `face_tracker_servo.ino` — D5/GPIO14, accepts BENAX + legacy commands | Done |
| Re-acquisition after occlusion | Brief hold → `OUT_OF_FRAME` search → re-lock same speaker | Done |
| Evidence logging | `src/session_log.py` — CSV + JSONL in `logs/session_*.csv` | Done |
| Confidence + speaker ID + timestamps | Logged every motor command change; shown on screen | Done |
| Recognize → Track → Command diagram | See below | Done |

## Motor command vocabulary (BENAX)

| Command | Meaning | ESP8266 action |
|---------|---------|----------------|
| `MOVED_LEFT` | Speaker left of center — pan camera left | Step servo left |
| `MOVED_RIGHT` | Speaker right of center — pan camera right | Step servo right |
| `CENTERED` | Speaker in dead zone | Move to center angle |
| `STOPPED` | No active tracking / idle | Hold / stop |
| `OUT_OF_FRAME` | Speaker temporarily lost | Sweep search pattern |

Legacy names (`LEFT`, `RIGHT`, `CENTER`, `IDLE`, `SEARCH`) are still accepted by the ESP8266 firmware.

## Recognize → Track → Command pipeline

```mermaid
flowchart TD
    A[USB camera frame] --> B[Haar face detection]
    B --> C[MediaPipe 5-point landmarks]
    C --> D[Align 112x112 + ArcFace embed]
    D --> E{Match enrolled speaker?}
    E -->|Yes| F[Speaker lock + confidence]
    E -->|No| G[IGNORED — no tracking]
    F --> H[Compute horizontal error_x]
    H --> I[EMA smooth + deadband + hysteresis]
    I --> J{Speaker visible?}
    J -->|Yes| K[MOVED_LEFT / MOVED_RIGHT / CENTERED]
    J -->|Brief loss| L[CENTERED hold]
    J -->|Lost > delay| M[OUT_OF_FRAME search]
    K --> N[MQTT publish]
    L --> N
    M --> N
    N --> O[ESP8266 servo pan]
    F --> P[Session CSV/JSON log]
    N --> P
```

## How to run (assessment demo)

### 1. Enroll speaker (10–30 samples)

```powershell
py -m src.enroll --camera 1
```

Press **SPACE** or **a** to capture, **s** to save when you have 10–30 samples.

### 2. Run integrated tracking + MQTT

```powershell
py addons/mqtt_servo_tracking/recognize_mqtt.py --speaker Rodin --camera 1
```

If only one identity exists in the DB, `--speaker` is optional.

### 3. Evidence logs

After a session, check:

- `logs/session_<speaker>_<timestamp>.csv` — speaker ID, confidence, motor command, timestamps
- `logs/<speaker>_history_<timestamp>.txt` — lock/occlusion events

### 4. Dashboard

Open `dashboard/index.html` — shows BENAX commands and confidence from MQTT status JSON.

## Demo scenarios for assessors

| Scenario | Expected behaviour |
|----------|-------------------|
| Speaker alone | Auto-lock, `CENTERED` when centered, `MOVED_*` when off-center |
| Extra person enters frame | Extra face labeled **IGNORED**, servo still tracks speaker only |
| Speaker occluded briefly | `CENTERED` hold, then `OUT_OF_FRAME` sweep |
| Speaker returns | Re-acquire same identity, resume tracking |
| Speaker walks across frame | Continuous `MOVED_LEFT` / `MOVED_RIGHT` with smoothing |

## Files changed for BENAX compliance

| File | Purpose |
|------|---------|
| `src/mqtt_commands.py` | Standard motor command names |
| `src/session_log.py` | CSV/JSON evidence logging |
| `src/enroll.py` | 10–30 speaker enrollment |
| `addons/mqtt_servo_tracking/recognize_mqtt.py` | Single-speaker tracking + MQTT |
| `addons/.../face_tracker_servo.ino` | BENAX command parsing |
| `dashboard/index.html` | Dashboard command display |

## What you still configure manually

| Item | Where |
|------|-------|
| Wi-Fi credentials | `face_tracker_servo.ino` |
| MQTT broker (if not default) | `--mqtt-broker` flag + `.ino` |
| MQTT topics | Default: `arise/solo-leveling/movement` and `arise/solo-leveling/status` (see `src/mqtt_config.py`) |
| Camera index | `--camera` flag |
| Servo direction / limits | `.ino` constants (`REVERSE_SERVO`, angles) |
