# FaceLocking — System Flow

> **BENAX assessment:** See [`docs/BENAX_ASSESSMENT.md`](docs/BENAX_ASSESSMENT.md) for PDF requirement mapping, motor commands (`MOVED_LEFT`, `CENTERED`, `OUT_OF_FRAME`, etc.), and demo procedure.

This document describes how the FaceLocking project runs end-to-end: from webcam capture on your PC, through face recognition and locking, to the optional MQTT + ESP8266 hardware addon in `addons/`.

---

## 1. What the system does

FaceLocking is a real-time face recognition stack with two operating modes:

| Mode | Entry point | Purpose |
|------|-------------|---------|
| **Local (PC camera)** | `python -m src.enroll` → `python -m src.recognize` | Enroll people, recognize them, lock onto one face, log head/smile/blink actions |
| **Hardware tracking (addon)** | `python addons/mqtt_servo_tracking/recognize_mqtt.py` + ESP8266 `.ino` | Same recognition/locking, plus MQTT commands that pan a servo-mounted camera |

The core vision pipeline is identical in both modes. The addon adds MQTT publishing and a browser dashboard.

---

## 2. High-level architecture

```mermaid
flowchart TB
    subgraph PC["Your PC (Python)"]
        CAM[Webcam / USB camera]
        ENROLL[src/enroll.py]
        RECOG[src/recognize.py]
        MQTT_RECOG[addons/.../recognize_mqtt.py]
        DB[(data/db/face_db.npz)]
        LOGS[logs/*_history_*.txt]
        CAM --> ENROLL
        CAM --> RECOG
        CAM --> MQTT_RECOG
        ENROLL --> DB
        RECOG --> DB
        RECOG --> LOGS
        MQTT_RECOG --> DB
        MQTT_RECOG --> LOGS
    end

    subgraph Cloud["MQTT broker (optional)"]
        BROKER[157.173.101.159:1883]
        WS[WebSocket :9001]
    end

    subgraph HW["Hardware addon (later)"]
        ESP[ESP8266 + face_tracker_servo.ino]
        SERVO[Pan servo + mounted camera]
    end

    subgraph UI["Dashboard (optional)"]
        DASH[dashboard/index.html]
    end

    MQTT_RECOG -->|vision/teamalpha/movement| BROKER
    MQTT_RECOG -->|vision/teamalpha/status| BROKER
    BROKER --> ESP
    ESP --> SERVO
    WS --> DASH
    BROKER --> WS
```

---

## 3. Vision pipeline (shared by all apps)

Every recognition path uses the same stages:

```mermaid
flowchart LR
    A[Camera frame BGR] --> B[Haar cascade<br/>multi-face boxes]
    B --> C[MediaPipe FaceMesh<br/>5 landmarks per face]
    C --> D[Affine align<br/>112×112 crop]
    D --> E[ArcFace ONNX<br/>embedder_arcface.onnx]
    E --> F[512-D embedding<br/>L2 normalized]
    F --> G[Cosine match vs<br/>face_db.npz]
    G --> H[Label + face lock<br/>+ action logging]
```

### Stage details

| Stage | Module | Model / file |
|-------|--------|----------------|
| Capture | `src/camera.py` | OpenCV `VideoCapture` (auto-detects index 0/1/2) |
| Detection | `src/haar_5pt.py` | OpenCV Haar + `models/face_landmarker.task` |
| Alignment | `src/align.py`, `src/haar_5pt.py` | 5-point similarity transform → 112×112 |
| Embedding | `src/embed.py` | `models/embedder_arcface.onnx` (ONNX Runtime) |
| Matching | `src/recognize.py` | `data/db/face_db.npz` (name → mean embedding) |
| Enrollment | `src/enroll.py` | Captures samples → mean embedding → saves DB |

**Matching rule:** cosine distance = `1 - dot(emb_a, emb_b)`. Default threshold **0.40** (adjust live with `+` / `-` in the recognizer).

---

## 4. Data flow and files

```mermaid
flowchart TD
    subgraph EnrollFlow["Enrollment"]
        E1[Live camera] --> E2[Aligned 112×112 crops]
        E2 --> E3[data/enroll/Name/*.jpg]
        E2 --> E4[Per-sample embeddings]
        E4 --> E5[Mean + L2 normalize]
        E5 --> E6[data/db/face_db.npz]
        E5 --> E7[data/db/face_db.json]
    end

    subgraph RecognizeFlow["Recognition + lock"]
        R1[Live camera] --> R2[Detect all faces]
        R2 --> R3[Embed + temporal smooth]
        R3 --> R4[Match DB]
        R4 --> R5{Press l?}
        R5 -->|yes| R6[FaceLock on identity]
        R6 --> R7[Track head / blink / smile]
        R7 --> R8[logs/Name_history_timestamp.txt]
    end
```

| Path | Created by | Contents |
|------|------------|----------|
| `models/embedder_arcface.onnx` | Manual / project setup | ArcFace embedding network |
| `models/face_landmarker.task` | Manual / project setup | MediaPipe face landmarker |
| `data/enroll/<name>/*.jpg` | `src/enroll.py` | Aligned face crops |
| `data/db/face_db.npz` | `src/enroll.py` or `src/rebuild_db.py` | Identity → embedding vectors |
| `logs/<name>_history_<timestamp>.txt` | `src/recognize.py` or MQTT addon | Timestamped lock/action events |

---

## 5. Phase A — Test on your PC camera (do this first)

### 5.1 Prerequisites

1. **Python:** Use `py` on Windows. Python 3.10–3.13 is recommended; 3.14 works but is newer.
2. **Dependencies** (from repo root):

   ```powershell
   cd C:\Users\user\OneDrive\Desktop\FaceLocking
   py -m pip install -r requirements.txt
   ```

3. **Models:** Confirm these exist (already present on your machine):

   - `models/embedder_arcface.onnx`
   - `models/face_landmarker.task`

4. **Camera:** The project auto-opens the first working camera index (0, then 1, then 2). On your PC, the built-in webcam is **index 0**.

### 5.2 Step-by-step test sequence

```mermaid
sequenceDiagram
    participant You
    participant Camera as src/camera.py
    participant Enroll as src/enroll.py
    participant Recognize as src/recognize.py

    You->>Camera: py -m src.camera
    Camera-->>You: Live preview (q to quit)

    You->>Enroll: py -m src.enroll
    Enroll-->>You: Enter your name, capture ~15 samples
    Enroll-->>You: Press s to save DB

    You->>Recognize: py -m src.recognize
    Recognize-->>You: Press Enter at provider prompt (CPU auto)
    Recognize-->>You: Your name appears on face box
    You->>Recognize: Press l to lock
    Recognize-->>You: Actions logged to logs/
```

#### Step 1 — Camera smoke test

```powershell
cd C:\Users\user\OneDrive\Desktop\FaceLocking
py -m src.camera
```

- You should see a live window.
- Press **q** to quit.
- If no window: close other apps using the camera, check Windows privacy → Camera access.

#### Step 2 — Enroll your face

```powershell
py -m src.enroll
```

| Key | Action |
|-----|--------|
| Type your name at the prompt | e.g. `YourName` |
| **SPACE** | Capture one sample (face must be visible) |
| **a** | Toggle auto-capture (every ~0.25 s) |
| **s** | Save to database (needs ≥ 15 total samples) |
| **r** | Reset new samples (keeps old crops on disk) |
| **q** | Quit |

Tips: good lighting, slight head turns, neutral and smiling expressions.

#### Step 3 — Run recognition

```powershell
py -m src.recognize
```

At the ONNX provider prompt, press **Enter** for `auto` (CPU is fine).

| Key | Action |
|-----|--------|
| **l** | Lock / unlock selected recognized face |
| **+** / **-** | Raise / lower match threshold |
| **r** | Reload `face_db.npz` |
| **d** | Debug overlay |
| **q** | Quit |

When locked, head movement, blinks, and smiles are written under `logs/`.

#### Step 4 — Rebuild DB from crops (optional)

If you already have images in `data/enroll/` but no NPZ:

```powershell
py -m src.rebuild_db
```

### 5.3 Current status on your machine

| Check | Status |
|-------|--------|
| Models present | Yes |
| Dependencies installed | Yes (`py -m pip install -r requirements.txt` completed) |
| Camera index 0 | Opens successfully |
| Camera index 1 | Not available (code now auto-falls back to 0) |
| `data/db/face_db.npz` | **Missing** — run enrollment before recognition |

---

## 6. Face locking behavior (local mode)

```mermaid
stateDiagram-v2
    [*] --> Scanning: recognize loop starts
    Scanning --> FaceSelected: known face detected
    FaceSelected --> Locked: user presses l
    Locked --> Locked: track position, blink, smile
    Locked --> Scanning: timeout or unlock (l)
    Locked --> Scanning: face lost too long
```

While **locked**, the system:

1. Tracks the locked identity even among multiple faces.
2. Compares landmark motion frame-to-frame.
3. Records actions: `HEAD_LEFT`, `HEAD_RIGHT`, `EYE_BLINK`, `SMILE`, `FACE_LOST`, etc.
4. Writes a session file when the lock ends or times out.

---

## 7. Phase B — Real-world hardware (Arduino / ESP8266 addon)

Do this **after** local PC testing works. All firmware lives under **`addons/mqtt_servo_tracking/`**.

### 7.1 Addon components

| File | Role |
|------|------|
| `addons/mqtt_servo_tracking/recognize_mqtt.py` | Python: same pipeline + MQTT publish |
| `addons/mqtt_servo_tracking/esp8266/face_tracker_servo/face_tracker_servo.ino` | ESP8266: subscribe to movement, drive servo |
| `addons/mqtt_servo_tracking/esp8266/upload.ps1` | Flash firmware via `arduino-cli` |
| `dashboard/index.html` | Browser dashboard over MQTT WebSocket |

### 7.2 End-to-end hardware flow

```mermaid
sequenceDiagram
    participant Cam as PC webcam
    participant Py as recognize_mqtt.py
    participant Broker as MQTT broker
    participant ESP as ESP8266 .ino
    participant Servo as Pan servo

    Cam->>Py: Video frames
    Py->>Py: Detect + lock face
    Py->>Py: error_x = face_center - frame_center
    alt face left of center
        Py->>Broker: LEFT on vision/teamalpha/movement
    else face right of center
        Py->>Broker: RIGHT
    else centered
        Py->>Broker: CENTER
    else face lost while locked
        Py->>Broker: SEARCH
    end
    Broker->>ESP: movement command
    ESP->>Servo: step pan angle
    Py->>Broker: JSON status on vision/teamalpha/status
```

### 7.3 MQTT topics and payloads

**Broker (default):** `157.173.101.159`

| Port | Client |
|------|--------|
| `1883` | Python + ESP8266 |
| `9001` (WebSocket) | Browser dashboard |

**Topic:** `vision/teamalpha/movement`

| Payload | Meaning |
|---------|---------|
| `LEFT` | Locked face is left of frame center → pan servo |
| `RIGHT` | Locked face is right of center |
| `CENTER` | Face centered in dead zone |
| `SEARCH` | Locked face lost → sweep servo |
| `IDLE` | No active lock |

**Topic:** `vision/teamalpha/status` — JSON with movement, lock state, target name, FPS, etc.

### 7.4 ESP8266 firmware (`face_tracker_servo.ino`)

Location:

```text
addons/mqtt_servo_tracking/esp8266/face_tracker_servo/face_tracker_servo.ino
```

Before upload, edit in the `.ino` file:

```cpp
const char* WIFI_SSID = "your-wifi";
const char* WIFI_PASSWORD = "your-password";
const char* MQTT_SERVER = "157.173.101.159";
const char* MQTT_TOPIC = "vision/teamalpha/movement";
```

Hardware tuning constants:

| Constant | Default | Purpose |
|----------|---------|---------|
| `SERVO_PIN` | 14 (D5) | PWM signal to servo |
| `SERVO_MIN/MAX_ANGLE` | 0 / 180 | Travel limits |
| `SERVO_CENTER_ANGLE` | 90 | Home position |
| `TRACK_STEP` | 1° | Pan per LEFT/RIGHT tick |
| `SEARCH_STEP` | 2° | Sweep speed when searching |
| `REVERSE_SERVO` | true | Flip direction if servo wired backwards |

**Libraries:** `PubSubClient`, ESP8266 core `Servo`.

**Upload:**

```powershell
powershell -ExecutionPolicy Bypass -File addons/mqtt_servo_tracking/esp8266/upload.ps1 -Port COM5
```

Replace `COM5` with your ESP8266 serial port. For a D1 mini board:

```powershell
powershell -ExecutionPolicy Bypass -File addons/mqtt_servo_tracking/esp8266/upload.ps1 -Port COM5 -Fqbn esp8266:esp8266:d1_mini
```

### 7.5 Run the full hardware stack

1. Enroll and verify locally (Phase A).
2. Wire servo to ESP8266 (signal on configured pin, separate 5 V supply if needed).
3. Flash `.ino` with your Wi‑Fi credentials.
4. Start MQTT recognition from repo root:

   ```powershell
   py addons/mqtt_servo_tracking/recognize_mqtt.py
   ```

   Test without hardware first:

   ```powershell
   py addons/mqtt_servo_tracking/recognize_mqtt.py --disable-mqtt
   ```

5. Open `dashboard/index.html` in a browser (WebSocket URL defaults to `ws://157.173.101.159:9001`).
6. Lock a face with **l** — servo should track horizontal error.

### 7.6 Suggested hardware wiring (overview)

```text
PC (USB) ── webcam ──► recognize_mqtt.py ── MQTT ──► ESP8266 (Wi‑Fi)
                                                          │
                                                          └── SERVO_PIN ──► pan servo
                                                                               └── camera mount
```

The PC webcam drives recognition in development. In deployment, the ESP8266 typically pans a **second camera** mounted on the servo while the PC still runs the vision software (or a laptop on the same network).

---

## 8. Module map (quick reference)

| Script | Command | Use |
|--------|---------|-----|
| Camera test | `py -m src.camera` | Verify webcam |
| Haar + landmarks demo | `py -m src.haar_5pt` | Debug detection |
| Align demo | `py -m src.align` | Debug alignment |
| Embed demo | `py -m src.embed` | Debug embeddings |
| Enroll | `py -m src.enroll` | Build face database |
| Rebuild DB | `py -m src.rebuild_db` | Rebuild NPZ from crops |
| Recognize | `py -m src.recognize` | Local recognition + lock |
| MQTT recognize | `py addons/mqtt_servo_tracking/recognize_mqtt.py` | Recognition + servo commands |
| Dashboard | Open `dashboard/index.html` | Live MQTT status |

---

## 9. Troubleshooting

| Problem | Likely cause | Fix |
|---------|--------------|-----|
| `Camera not available` | Wrong index or camera in use | Run `py -m src.camera`; close Zoom/Teams |
| Empty database warning | No enrollment | Run `py -m src.enroll`, press **s** |
| Known face shows Unknown | Too few samples or strict threshold | Enroll more; press **+** to loosen |
| False matches | Threshold too loose | Press **-** to tighten |
| ESP8266 not moving | Wi‑Fi / MQTT / wiring | Serial Monitor 115200; check `.ino` credentials |
| Dashboard offline | WebSocket not enabled on broker | Use port 9001 WS URL in dashboard |
| Slow on CPU | High resolution | Lower width/height in recognize scripts |
| `python` not found | PATH | Use `py` instead of `python` on Windows |

---

## 10. Recommended order of work

1. **Now:** `py -m src.camera` → `py -m src.enroll` → `py -m src.recognize`
2. **When local lock + logs work:** configure `.ino` Wi‑Fi, flash ESP8266, run `recognize_mqtt.py`
3. **When MQTT works:** mount servo + camera, tune `deadzone-px` and servo angles
4. **Optional:** open dashboard for live movement/status monitoring

When you are ready for Phase B, we can walk through COM port detection, servo wiring, and MQTT tuning on your specific board.
