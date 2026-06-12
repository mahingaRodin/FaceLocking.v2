# src/recognize.py
"""
Multi-face recognition (CPU-friendly) using your now-stable pipeline:
Haar (multi-face) -> FaceMesh 5pt (per-face ROI) -> align_face_5pt (112x112)
-> ArcFace ONNX embedding -> cosine distance to DB -> label each face.
Run:
python addons/mqtt_servo_tracking/recognize_mqtt.py
Keys:
q : quit
r : reload DB from disk (data/db/face_db.npz)
+/- : adjust threshold (distance) live
d : toggle debug overlay
Notes:
- We run FaceMesh on EACH Haar face ROI (not the full frame). This avoids the
"FaceMesh points not consistent with Haar box" problem and enables multi-face.
- DB is expected from enroll: data/db/face_db.npz (name -> embedding vector)
- Distance definition: cosine_distance = 1 - cosine_similarity.
Since embeddings are L2-normalized, cosine_similarity = dot(a,b).
"""
from __future__ import annotations
import argparse
import json
import math
import time
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort
try:
    import paho.mqtt.client as mqtt
except Exception:
    mqtt = None

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except Exception as e:
    mp = None
    _MP_IMPORT_ERROR = e

# Reuse your known-good alignment method
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.camera import open_camera, read_frame
from src.haar_5pt import align_face_5pt
from src.onnx_providers import select_provider_interactive, get_provider_display_name
from src.mqtt_config import (
    DEFAULT_MOVEMENT_TOPIC,
    DEFAULT_MQTT_BROKER,
    DEFAULT_PYTHON_CLIENT_PREFIX,
    DEFAULT_STATUS_TOPIC,
)
from src.mqtt_commands import (
    CMD_CENTERED,
    CMD_MOVED_LEFT,
    CMD_MOVED_RIGHT,
    CMD_OUT_OF_FRAME,
    CMD_STOPPED,
    is_tracking_command,
)
from src.session_log import SessionLogger

# -------------------------
# Data
# -------------------------
@dataclass
class FaceDet:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    kps: np.ndarray # (5,2) float32 in FULL-frame coords

@dataclass
class ActionType(Enum):
    FACE_LOCKED = auto()
    FACE_LOST = auto()
    HEAD_LEFT = auto()
    HEAD_RIGHT = auto()
    EYE_BLINK = auto()
    SMILE = auto()

@dataclass
class Action:
    type: ActionType
    timestamp: float
    details: str = ""

@dataclass
class FaceLock:
    target_name: str
    target_emb: np.ndarray
    last_seen: float = field(default_factory=time.time)
    last_position: Optional[Tuple[float, float]] = None
    last_eye_dist: Optional[float] = None
    last_mouth_size: Optional[float] = None
    history: List[Action] = field(default_factory=list)
    consecutive_frames: int = 0
    
    def update_position(self, kps: np.ndarray) -> List[Action]:
        actions = []
        current_time = time.time()
        
        # Calculate face center
        center_x = kps[:, 0].mean()
        center_y = kps[:, 1].mean()
        
        # Detect head movement
        if self.last_position is not None:
            dx = center_x - self.last_position[0]
            if dx > 10:  # Threshold for right movement
                actions.append(Action(ActionType.HEAD_RIGHT, current_time, f"Moved right by {dx:.1f}px"))
            elif dx < -10:  # Threshold for left movement
                actions.append(Action(ActionType.HEAD_LEFT, current_time, f"Moved left by {abs(dx):.1f}px"))
        
        # Detect eye blink (using vertical distance between eyes and nose)
        eye_level = (kps[0, 1] + kps[1, 1]) / 2  # Average y of both eyes
        nose_y = kps[2, 1]
        eye_dist = abs(eye_level - nose_y)
        
        if self.last_eye_dist is not None:
            if eye_dist < self.last_eye_dist * 0.7:  # Threshold for blink
                actions.append(Action(ActionType.EYE_BLINK, current_time, "Blink detected"))
        
        # Detect smile (using mouth width/height ratio)
        mouth_width = abs(kps[3, 0] - kps[4, 0])
        mouth_height = abs(kps[3, 1] - kps[4, 1])
        mouth_ratio = mouth_width / (mouth_height + 1e-5)
        
        if self.last_mouth_size is not None and mouth_ratio > 1.5 * self.last_mouth_size:
            actions.append(Action(ActionType.SMILE, current_time, f"Smile detected (ratio: {mouth_ratio:.2f})"))
        
        # Update state
        self.last_position = (center_x, center_y)
        self.last_eye_dist = eye_dist
        self.last_mouth_size = mouth_ratio
        self.last_seen = current_time
        self.consecutive_frames += 1
        
        return actions

@dataclass
class MatchResult:
    name: Optional[str]
    distance: float
    similarity: float
    accepted: bool

# -------------------------
# Math helpers
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float32)
    b = b.reshape(-1).astype(np.float32)
    return float(np.dot(a, b))

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - cosine_similarity(a, b)

def _clip_xyxy(x1: float, y1: float, x2: float, y2: float, W: int, H: int) -> Tuple[int, int, int, int]:
    x1 = int(max(0, min(W - 1, round(x1))))
    y1 = int(max(0, min(H - 1, round(y1))))
    x2 = int(max(0, min(W - 1, round(x2))))
    y2 = int(max(0, min(H - 1, round(y2))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2

def _bbox_from_5pt(
    kps: np.ndarray,
    pad_x: float = 0.55,
    pad_y_top: float = 0.85,
    pad_y_bot: float = 1.15,
) -> np.ndarray:
    """
    Build a nicer face-like bbox from 5 points with asymmetric padding.
    kps: (5,2) in full-frame coords
    """
    k = kps.astype(np.float32)
    x_min = float(np.min(k[:, 0]))
    x_max = float(np.max(k[:, 0]))
    y_min = float(np.min(k[:, 1]))
    y_max = float(np.max(k[:, 1]))
    w = max(1.0, x_max - x_min)
    h = max(1.0, y_max - y_min)
    x1 = x_min - pad_x * w
    x2 = x_max + pad_x * w
    y1 = y_min - pad_y_top * h
    y2 = y_max + pad_y_bot * h
    return np.array([x1, y1, x2, y2], dtype=np.float32)

def _kps_span_ok(kps: np.ndarray, min_eye_dist: float) -> bool:
    """
    Minimal geometry sanity:
    - eyes not collapsed
    - mouth generally below nose
    """
    k = kps.astype(np.float32)
    le, re, no, lm, rm = k
    eye_dist = float(np.linalg.norm(re - le))
    if eye_dist < float(min_eye_dist):
        return False
    if not (lm[1] > no[1] and rm[1] > no[1]):
        return False
    return True

# -------------------------
# DB helpers
# -------------------------
def load_db_npz(db_path: Path) -> Dict[str, np.ndarray]:
    if not db_path.exists():
        return {}
    try:
        data = np.load(str(db_path), allow_pickle=True)
        out: Dict[str, np.ndarray] = {}
        for k in data.files:
            out[k] = np.asarray(data[k], dtype=np.float32).reshape(-1)
        return out
    except Exception as e:
        print(f"Warning: Failed to load database {db_path}: {e}. Starting with empty DB.")
        return {}

# -------------------------
# Embedder
# -------------------------
class ArcFaceEmbedderONNX:
    """
    ArcFace-style ONNX embedder.
    Input: 112x112 BGR -> internally RGB + (x-127.5)/128, NHWC float32.
    Output: (1,D) or (D,)
    """
    def __init__(
        self,
        model_path: str = "models/embedder_arcface.onnx",
        input_size: Tuple[int, int] = (112, 112),
        debug: bool = False,
        providers: Optional[List[str]] = None,
    ):
        self.model_path = model_path
        self.in_w, self.in_h = int(input_size[0]), int(input_size[1])
        self.debug = bool(debug)
        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(model_path, providers=providers)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        if self.debug:
            print("[embed] model:", model_path)
            print("[embed] providers:", self.sess.get_providers())
            print("[embed] input:", self.sess.get_inputs()[0].name, self.sess.get_inputs()[0].shape, self.sess.get_inputs()[0].type)
            print("[embed] output:", self.sess.get_outputs()[0].name, self.sess.get_outputs()[0].shape, self.sess.get_outputs()[0].type)

    def _preprocess(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        img = aligned_bgr_112
        if img.shape[1] != self.in_w or img.shape[0] != self.in_h:
            img = cv2.resize(img, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb - 127.5) / 128.0
        x = rgb[None, ...]
        return x.astype(np.float32)

    @staticmethod
    def _l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        v = v.astype(np.float32).reshape(-1)
        n = float(np.linalg.norm(v) + eps)
        return (v / n).astype(np.float32)

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        x = self._preprocess(aligned_bgr_112)
        y = self.sess.run([self.out_name], {self.in_name: x})[0]
        emb = np.asarray(y, dtype=np.float32).reshape(-1)
        return self._l2_normalize(emb)

# -------------------------
# Multi-face Haar + FaceMesh(ROI) 5pt
# -------------------------
class HaarFaceMesh5pt:
    def __init__(
        self,
        haar_xml: Optional[str] = None,
        model_path: str = "models/face_landmarker.task",
        min_size: Tuple[int, int] = (70, 70),
        debug: bool = False,
    ):
        self.debug = bool(debug)
        self.min_size = tuple(map(int, min_size))
        if haar_xml is None:
            haar_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(haar_xml)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {haar_xml}")
        
        if mp is None:
            raise RuntimeError(
                f"mediapipe import failed: {_MP_IMPORT_ERROR}\n"
                f"Install: pip install mediapipe"
            )
        
        if not os.path.exists(model_path):
            raise RuntimeError(f"Model not found: {model_path}")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE, # Use IMAGE mode for ROI processing
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

        # 5pt indices
        self.IDX_LEFT_EYE = 33
        self.IDX_RIGHT_EYE = 263
        self.IDX_NOSE_TIP = 1
        self.IDX_MOUTH_LEFT = 61
        self.IDX_MOUTH_RIGHT = 291

    def _haar_faces(self, gray: np.ndarray) -> np.ndarray:
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=self.min_size,
        )
        if faces is None or len(faces) == 0:
            return np.zeros((0, 4), dtype=np.int32)
        return faces.astype(np.int32) # (x,y,w,h)

    def _roi_facemesh_5pt(self, roi_bgr: np.ndarray) -> Optional[np.ndarray]:
        H, W = roi_bgr.shape[:2]
        if H < 20 or W < 20:
            return None
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect(mp_image)
        
        if not res.face_landmarks:
            return None
        
        lm = res.face_landmarks[0]
        idxs = [self.IDX_LEFT_EYE, self.IDX_RIGHT_EYE, self.IDX_NOSE_TIP, self.IDX_MOUTH_LEFT, self.IDX_MOUTH_RIGHT]
        pts = []
        for i in idxs:
            p = lm[i]
            pts.append([p.x * W, p.y * H])
        kps = np.array(pts, dtype=np.float32)
        # enforce left/right ordering
        if kps[0, 0] > kps[1, 0]:
            kps[[0, 1]] = kps[[1, 0]]
        if kps[3, 0] > kps[4, 0]:
            kps[[3, 4]] = kps[[4, 3]]
        return kps

    def detect(self, frame_bgr: np.ndarray, max_faces: int = 5) -> List[FaceDet]:
        H, W = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._haar_faces(gray)
        if faces.shape[0] == 0:
            return []
        
        # sort by area desc, keep top max_faces
        areas = faces[:, 2] * faces[:, 3]
        order = np.argsort(areas)[::-1]
        faces = faces[order][:max_faces]
        
        out: List[FaceDet] = []
        for (x, y, w, h) in faces:
            # expand ROI a bit for FaceMesh stability
            mx, my = 0.25 * w, 0.35 * h
            rx1, ry1, rx2, ry2 = _clip_xyxy(x - mx, y - my, x + w + mx, y + h + my, W, H)
            roi = frame_bgr[ry1:ry2, rx1:rx2]
            kps_roi = self._roi_facemesh_5pt(roi)
            if kps_roi is None:
                if self.debug:
                    print("[recognize] FaceMesh none for ROI -> skip")
                continue
            
            # map ROI kps back to full-frame coords
            kps = kps_roi.copy()
            kps[:, 0] += float(rx1)
            kps[:, 1] += float(ry1)
            
            # sanity: eye distance relative to Haar width
            if not _kps_span_ok(kps, min_eye_dist=max(10.0, 0.18 * float(w))):
                if self.debug:
                    print("[recognize] 5pt geometry failed -> skip")
                continue
            
            # build bbox from kps (centered)
            bb = _bbox_from_5pt(kps, pad_x=0.55, pad_y_top=0.85, pad_y_bot=1.15)
            x1, y1, x2, y2 = _clip_xyxy(bb[0], bb[1], bb[2], bb[3], W, H)
            
            out.append(
                FaceDet(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    score=1.0,
                    kps=kps.astype(np.float32),
                )
            )
        return out

    def close(self):
        if hasattr(self, 'detector'):
            self.detector.close()

# -------------------------
# Matcher
# -------------------------
class FaceDBMatcher:
    def __init__(self, db: Dict[str, np.ndarray], dist_thresh: float = 0.40):
        """
        Face database matcher with cosine similarity.
        
        Args:
            db: Dictionary mapping names to embedding vectors
            dist_thresh: Cosine distance threshold (default 0.40 for better recall).
                        Lower = stricter (fewer false positives, more false negatives).
                        Higher = more lenient (more false positives, fewer false negatives).
        """
        self.db = db
        self.dist_thresh = float(dist_thresh)
        # pre-stack for speed
        self._names: List[str] = []
        self._mat: Optional[np.ndarray] = None
        self._rebuild()

    def _rebuild(self):
        self._names = sorted(self.db.keys())
        if self._names:
            self._mat = np.stack([self.db[n].reshape(-1).astype(np.float32) for n in self._names], axis=0)
        else:
            self._mat = None

    def reload_from(self, path: Path):
        self.db = load_db_npz(path)
        self._rebuild()

    def match(self, emb: np.ndarray) -> MatchResult:
        if self._mat is None or len(self._names) == 0:
            return MatchResult(name=None, distance=1.0, similarity=0.0, accepted=False)
        e = emb.reshape(1, -1).astype(np.float32) # (1,D)
        # cosine similarity since both sides are normalized: sim = dot
        sims = (self._mat @ e.T).reshape(-1) # (K,)
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        best_dist = 1.0 - best_sim
        ok = best_dist <= self.dist_thresh
        return MatchResult(
            name=self._names[best_i] if ok else None,
            distance=float(best_dist),
            similarity=float(best_sim),
            accepted=bool(ok),
        )

# -------------------------
# UI Helpers
# -------------------------
def draw_text_with_shadow(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    font_scale: float = 0.7,
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
    shadow_offset: int = 1,
    shadow_color: Tuple[int, int, int] = (0, 0, 0),
    font: int = cv2.FONT_HERSHEY_DUPLEX,
) -> None:
    """
    Draw text with a shadow/outline for better readability.
    Uses FONT_HERSHEY_DUPLEX for a cleaner, more modern look.
    """
    x, y = pos
    # Draw shadow (lighter shadow for less bold appearance)
    for dx, dy in [(shadow_offset, shadow_offset), (-shadow_offset, shadow_offset), 
                   (shadow_offset, -shadow_offset), (-shadow_offset, -shadow_offset)]:
        cv2.putText(img, text, (x + dx, y + dy), font, font_scale, shadow_color, thickness, cv2.LINE_AA)
    # Draw main text
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def draw_text_box(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    font_scale: float = 0.7,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    alpha: float = 0.7,
    padding: int = 8,
    font: int = cv2.FONT_HERSHEY_DUPLEX,
) -> Tuple[int, int]:
    """
    Draw text with a semi-transparent background box for better readability.
    Returns (width, height) of the text box.
    """
    x, y = pos
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, 2)
    
    # Create overlay for transparency
    overlay = img.copy()
    box_x1 = x - padding
    box_y1 = y - text_height - padding
    box_x2 = x + text_width + padding
    box_y2 = y + baseline + padding
    
    # Ensure coordinates are within image bounds
    h, w = img.shape[:2]
    box_x1 = max(0, box_x1)
    box_y1 = max(0, box_y1)
    box_x2 = min(w, box_x2)
    box_y2 = min(h, box_y2)
    
    if box_x2 > box_x1 and box_y2 > box_y1:
        cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), bg_color, -1)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    
    # Draw text
    draw_text_with_shadow(img, text, (x, y), font_scale, text_color, 1, font=font)
    
    return (text_width + padding * 2, text_height + padding * 2 + baseline)

# -------------------------
# MQTT movement control (BENAX assessment vocabulary)
# -------------------------


def compute_face_error_x(kps: np.ndarray, frame_width: int) -> float:
    face_center_x = float(np.mean(kps[:, 0]))
    return face_center_x - (float(frame_width) / 2.0)


def command_from_error_with_hysteresis(
    error_x: float,
    deadzone_px: float,
    center_exit_hysteresis_px: float,
    previous_command: str,
) -> str:
    """Map horizontal pixel error to pan command. CENTERED = hold (stop panning)."""
    enter_center = float(deadzone_px)
    exit_center = float(deadzone_px) + float(center_exit_hysteresis_px)

    if previous_command == CMD_CENTERED:
        if abs(error_x) <= exit_center:
            return CMD_CENTERED

    if abs(error_x) <= enter_center:
        return CMD_CENTERED
    if error_x < 0:
        return CMD_MOVED_LEFT
    return CMD_MOVED_RIGHT


def _face_center(kps: np.ndarray) -> Tuple[float, float]:
    return float(np.mean(kps[:, 0])), float(np.mean(kps[:, 1]))


def speaker_match_score(
    emb: np.ndarray,
    speaker_name: str,
    matcher: "FaceDBMatcher",
    lock_emb: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Return combined match score for the enrolled speaker, or None if not the speaker."""
    mr = matcher.match(emb)
    if mr.name != speaker_name or not mr.accepted:
        return None

    score = float(mr.similarity)
    if lock_emb is not None:
        sim_lock = float(np.dot(emb.reshape(-1), lock_emb.reshape(-1)))
        dist_lock = 1.0 - sim_lock
        lock_limit = matcher.dist_thresh * 0.92
        if dist_lock > lock_limit:
            return None
        score = 0.55 * sim_lock + 0.45 * mr.similarity
    return score


def smooth_landmarks(
    previous: Optional[np.ndarray],
    current: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """EMA smoothing on 5-point landmarks for steadier pan commands."""
    if previous is None:
        return current.copy()
    blended = alpha * current + (1.0 - alpha) * previous
    return blended.astype(np.float32)


def adaptive_confirm_frames(error_x: float, base_frames: int) -> int:
    """Respond faster when the speaker is far off-center."""
    if abs(error_x) >= 120.0:
        return 1
    if abs(error_x) >= 70.0:
        return max(1, base_frames - 1)
    return base_frames


def pick_speaker_face_index(
    face_embs: List[np.ndarray],
    speaker_name: str,
    matcher: "FaceDBMatcher",
    lock_emb: Optional[np.ndarray] = None,
    face_kps_list: Optional[List[np.ndarray]] = None,
    last_position: Optional[Tuple[float, float]] = None,
    lock_relaxed: bool = False,
) -> Optional[int]:
    """
    Return index of the enrolled speaker only.
    Non-enrolled faces are never selected. When locked, prefer spatial continuity
    so another person in frame cannot steal the track.
    """
    del lock_relaxed  # kept for call-site compatibility; selection is always strict

    best_idx: Optional[int] = None
    best_score = -1.0
    spatial_weight = 0.0045 if lock_emb is not None else 0.0012
    max_spatial_px = 240.0 if lock_emb is not None and last_position is not None else float("inf")

    for i, emb in enumerate(face_embs):
        score = speaker_match_score(emb, speaker_name, matcher, lock_emb=lock_emb)
        if score is None:
            continue

        if last_position is not None and face_kps_list is not None and i < len(face_kps_list):
            cx, cy = _face_center(face_kps_list[i])
            spatial = math.hypot(cx - last_position[0], cy - last_position[1])
            if spatial > max_spatial_px:
                continue
            score -= spatial_weight * spatial

        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx


def build_dashboard_status(
    movement_command: str,
    movement_error_x: float,
    face_lock: Optional[FaceLock],
    faces_count: int,
    locked_face_found: bool,
    fps: Optional[float],
    threshold: float,
    provider_name: str,
    speaker_name: Optional[str] = None,
    confidence: Optional[float] = None,
    tracking_mode: str = "idle",
) -> Dict[str, object]:
    return {
        "timestamp": time.time(),
        "movement": movement_command,
        "mode": tracking_mode,
        "error_x": round(float(movement_error_x), 2),
        "locked": face_lock is not None,
        "target": face_lock.target_name if face_lock else speaker_name,
        "speaker_id": speaker_name,
        "confidence": round(float(confidence), 4) if confidence is not None else None,
        "locked_face_found": bool(locked_face_found),
        "faces": int(faces_count),
        "fps": round(float(fps), 2) if fps is not None else None,
        "threshold": round(float(threshold), 3),
        "provider": provider_name,
    }


class MqttMovementPublisher:
    def __init__(
        self,
        broker_host: str,
        broker_port: int,
        topic: str,
        status_topic: str,
        client_id: str,
        min_publish_interval: float = 0.15,
        status_min_publish_interval: float = 0.25,
    ):
        self.topic = topic
        self.status_topic = status_topic
        self.min_publish_interval = float(max(0.0, min_publish_interval))
        self.status_min_publish_interval = float(max(0.0, status_min_publish_interval))
        self.last_command: Optional[str] = None
        self.last_publish_at = 0.0
        self.last_status_publish_at = 0.0
        self.connected = False

        if mqtt is None:
            raise RuntimeError("paho-mqtt is not installed. Add it to requirements and run pip install -r requirements.txt")

        self.client = mqtt.Client(client_id=client_id, clean_session=True, protocol=mqtt.MQTTv311)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.reconnect_delay_set(min_delay=1, max_delay=5)
        self.client.connect_async(broker_host, int(broker_port), keepalive=30)
        self.client.loop_start()

    def _on_connect(self, _client, _userdata, _flags, rc, _properties=None):
        self.connected = (rc == 0)
        if self.connected:
            print(f"[MQTT] Connected to broker")
            print(f"[MQTT] Movement topic: {self.topic}")
            print(f"[MQTT] Status topic: {self.status_topic}")
        else:
            print(f"[MQTT] Connect failed with code {rc}")

    def _on_disconnect(self, _client, _userdata, *args):
        # paho-mqtt V1 passes: (rc)
        # paho-mqtt V2 passes: (disconnect_flags, reason_code, properties)
        rc = 0
        if len(args) == 1:
            rc = int(args[0])
        elif len(args) >= 2:
            rc = int(args[1])

        self.connected = False
        if rc != 0:
            print(f"[MQTT] Unexpected disconnect (rc={rc}), retrying...")

    def publish(self, command: str, force: bool = False):
        now = time.time()
        # Keep ESP8266 alive during active tracking/search (extends command timeout on device).
        active = command in {
            CMD_MOVED_LEFT,
            CMD_MOVED_RIGHT,
            CMD_CENTERED,
            CMD_OUT_OF_FRAME,
        }
        heartbeat_due = active and (now - self.last_publish_at) >= 0.22
        if (
            not force
            and not heartbeat_due
            and command == self.last_command
            and (now - self.last_publish_at) < self.min_publish_interval
        ):
            return
        if not self.connected:
            return

        info = self.client.publish(self.topic, payload=command, qos=0, retain=False)
        if info.rc == mqtt.MQTT_ERR_SUCCESS:
            self.last_command = command
            self.last_publish_at = now

    def publish_status(self, status: Dict[str, object], force: bool = False):
        now = time.time()
        if not force and (now - self.last_status_publish_at) < self.status_min_publish_interval:
            return
        if not self.connected:
            return

        payload = json.dumps(status, separators=(",", ":"))
        info = self.client.publish(self.status_topic, payload=payload, qos=0, retain=False)
        if info.rc == mqtt.MQTT_ERR_SUCCESS:
            self.last_status_publish_at = now

    def close(self):
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Face lock tracking with MQTT direction publishing for ESP8266 servo control.",
    )
    parser.add_argument("--mqtt-broker", default=DEFAULT_MQTT_BROKER, help="MQTT broker host/IP.")
    parser.add_argument("--mqtt-port", type=int, default=1883, help="MQTT broker port.")
    parser.add_argument(
        "--mqtt-topic",
        default=DEFAULT_MOVEMENT_TOPIC,
        help="MQTT topic to publish movement commands.",
    )
    parser.add_argument(
        "--mqtt-status-topic",
        default=DEFAULT_STATUS_TOPIC,
        help="MQTT topic to publish dashboard status JSON.",
    )
    parser.add_argument(
        "--mqtt-client-id",
        default=f"{DEFAULT_PYTHON_CLIENT_PREFIX}-{int(time.time())}",
        help="MQTT client id.",
    )
    parser.add_argument(
        "--deadzone-px",
        type=float,
        default=68.0,
        help="Pixels around frame center where servo holds still (CENTERED).",
    )
    parser.add_argument(
        "--center-exit-hysteresis-px",
        type=float,
        default=38.0,
        help="Extra pixels before leaving CENTERED (reduces servo jitter).",
    )
    parser.add_argument(
        "--error-smooth-alpha",
        type=float,
        default=0.22,
        help="EMA smoothing for horizontal error (lower = smoother pan).",
    )
    parser.add_argument(
        "--landmark-smooth-alpha",
        type=float,
        default=0.38,
        help="EMA smoothing on tracked face landmarks before pan error is computed.",
    )
    parser.add_argument(
        "--command-confirm-frames",
        type=int,
        default=2,
        help="Consecutive frames before changing MOVED_LEFT/RIGHT/CENTERED.",
    )
    parser.add_argument(
        "--track-confirm-frames",
        type=int,
        default=2,
        help="Consecutive speaker matches before motor follow starts (blocks wrong-face grabs).",
    )
    parser.add_argument(
        "--track-miss-tolerance",
        type=int,
        default=4,
        help="Frames to tolerate brief blink/occlusion before searching again.",
    )
    parser.add_argument(
        "--auto-lock-min-similarity",
        type=float,
        default=0.52,
        help="Minimum similarity required before auto-lock engages.",
    )
    parser.add_argument(
        "--search-delay-sec",
        type=float,
        default=0.35,
        help="Brief pause before slow search when speaker leaves the frame.",
    )
    parser.add_argument(
        "--acquire-settle-sec",
        type=float,
        default=0.55,
        help="Hold CENTERED when speaker is found (stops search sweep before follow).",
    )
    parser.add_argument(
        "--mqtt-min-interval",
        type=float,
        default=0.08,
        help="Minimum seconds between identical MQTT commands (heartbeat overrides for active motion).",
    )
    parser.add_argument(
        "--mqtt-status-min-interval",
        type=float,
        default=0.25,
        help="Minimum seconds between dashboard status MQTT messages.",
    )
    parser.add_argument(
        "--disable-mqtt",
        action="store_true",
        help="Run face lock tracking without MQTT publishing.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index (0=first, 1=second USB, etc.). Run: py -m src.camera --list",
    )
    parser.add_argument(
        "--speaker",
        default=None,
        help="Enrolled speaker name to track (single-identity mode). Defaults to sole DB entry.",
    )
    parser.add_argument(
        "--auto-lock",
        action="store_true",
        default=True,
        help="Automatically lock onto the enrolled speaker when recognized (default: on).",
    )
    parser.add_argument(
        "--no-auto-lock",
        action="store_false",
        dest="auto_lock",
        help="Require manual 'l' key to lock the speaker.",
    )
    parser.add_argument(
        "--no-session-log",
        action="store_true",
        help="Disable CSV/JSON evidence logging.",
    )
    return parser.parse_args()

# -------------------------
# Demo
# -------------------------
def save_action_history(face_name: str, actions: List[Action]):
    if not actions:
        return
    
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"{face_name}_history_{timestamp}.txt"
    os.makedirs("logs", exist_ok=True)
    
    with open(f"logs/{filename}", "w") as f:
        for action in actions:
            time_str = datetime.fromtimestamp(action.timestamp).strftime("%Y-%m-%d %H:%M:%S.%f")
            f.write(f"{time_str} - {action.type.name}: {action.details}\n")

def main():
    args = parse_args()
    args.error_smooth_alpha = float(max(0.01, min(1.0, args.error_smooth_alpha)))
    args.landmark_smooth_alpha = float(max(0.05, min(1.0, args.landmark_smooth_alpha)))
    args.command_confirm_frames = int(max(1, args.command_confirm_frames))
    args.track_confirm_frames = int(max(1, args.track_confirm_frames))
    args.track_miss_tolerance = int(max(0, args.track_miss_tolerance))
    args.auto_lock_min_similarity = float(max(0.0, min(1.0, args.auto_lock_min_similarity)))
    args.search_delay_sec = float(max(0.0, args.search_delay_sec))
    args.mqtt_min_interval = float(max(0.0, args.mqtt_min_interval))
    args.mqtt_status_min_interval = float(max(0.0, args.mqtt_status_min_interval))
    args.acquire_settle_sec = float(max(0.0, args.acquire_settle_sec))
    db_path = Path("data/db/face_db.npz")
    os.makedirs("logs", exist_ok=True)
    
    # Select execution provider (CPU/GPU)
    providers = select_provider_interactive()
    provider_name = get_provider_display_name(providers)
    print(f"\nUsing: {provider_name}")
    
    # Note about CUDA warnings
    if "CUDAExecutionProvider" in providers and providers[0] == "CUDAExecutionProvider":
        print("\nNote: CUDA is selected for maximum performance.")
        print("      If you see CUDA errors about missing DLLs, try DirectML instead.\n")
    
    print("=" * 60 + "\n")
    
    det = HaarFaceMesh5pt(
        min_size=(70, 70),
        debug=False,
    )
    embedder = ArcFaceEmbedderONNX(
        model_path="models/embedder_arcface.onnx",
        input_size=(112, 112),
        debug=False,
        providers=providers,
    )
    db = load_db_npz(db_path)
    if not db:
        print("Warning: Database is empty. Please enroll the speaker first (py -m src.enroll).")
        det.close()
        return

    speaker_name = args.speaker
    if speaker_name is None:
        if len(db) == 1:
            speaker_name = next(iter(db.keys()))
        else:
            print("Multiple identities in database. Specify the speaker with --speaker NAME")
            print(f"Available: {', '.join(sorted(db.keys()))}")
            det.close()
            return
    elif speaker_name not in db:
        print(f"Speaker '{speaker_name}' not found in database.")
        print(f"Available: {', '.join(sorted(db.keys()))}")
        det.close()
        return

    # Single-identity mode: match only the authorized speaker template.
    db = {speaker_name: db[speaker_name]}
    
    # Default threshold 0.40 for better recall (can be adjusted with +/-)
    matcher = FaceDBMatcher(db=db, dist_thresh=0.40)

    session_logger: Optional[SessionLogger] = None
    if not args.no_session_log:
        session_logger = SessionLogger(session_tag=f"{speaker_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        print(f"[Log] Evidence logging: {session_logger.csv_path}")
    
    try:
        cap = open_camera(
            preferred_index=args.camera,
            width=1280,
            height=720,
            strict=True,
        )
    except RuntimeError as exc:
        print(exc)
        det.close()
        return
    
    print(f"\nBENAX Single-Speaker Tracking — Speaker: {speaker_name} | {provider_name}")
    print(f"Auto-lock: {'ON' if args.auto_lock else 'OFF (press l)'}")
    print("Controls: q=quit, r=reload DB, +/- threshold, d=debug overlay, l=lock/unlock")
    print(
        f"MQTT movement topic: {args.mqtt_topic} @ {args.mqtt_broker}:{args.mqtt_port}"
        if not args.disable_mqtt
        else "MQTT movement publishing disabled"
    )
    if not args.disable_mqtt:
        print(f"MQTT dashboard status topic: {args.mqtt_status_topic}")
    t0 = time.time()
    frames = 0
    fps: Optional[float] = None
    show_debug = False
    movement_command = CMD_STOPPED
    movement_error_x = 0.0
    filtered_error_x: Optional[float] = None
    stable_track_command = CMD_CENTERED
    pending_track_command: Optional[str] = None
    pending_track_count = 0
    face_missing_since: Optional[float] = None
    speaker_was_visible = False
    acquire_settle_until = 0.0
    mqtt_publisher: Optional[MqttMovementPublisher] = None
    confirmed_tracked_idx: Optional[int] = None
    speaker_match_streak = 0
    speaker_miss_streak = 0
    smoothed_tracking_kps: Optional[np.ndarray] = None
    tracking_kps_fresh = False

    if args.disable_mqtt:
        print("[MQTT] Disabled by flag (--disable-mqtt)")
    elif mqtt is None:
        print("[MQTT] paho-mqtt is not installed. Movement commands will not be published.")
    else:
        try:
            mqtt_publisher = MqttMovementPublisher(
                broker_host=args.mqtt_broker,
                broker_port=args.mqtt_port,
                topic=args.mqtt_topic,
                status_topic=args.mqtt_status_topic,
                client_id=args.mqtt_client_id,
                min_publish_interval=args.mqtt_min_interval,
                status_min_publish_interval=args.mqtt_status_min_interval,
            )
            mqtt_publisher.publish(CMD_STOPPED, force=True)
        except Exception as e:
            print(f"[MQTT] Failed to initialize publisher: {e}")
            mqtt_publisher = None
    
    # Face locking state — stay locked until user presses 'l' (no auto-unlock while searching)
    face_lock: Optional[FaceLock] = None
    
    # Face selection for locking (when multiple faces present)
    selected_face_index: Optional[int] = None  # Index of currently selected face (None = auto-select first)
    potential_face_to_lock: Optional[Tuple[str, np.ndarray, np.ndarray]] = None  # (name, emb, kps) of selected face
    
    # Temporal smoothing for better accuracy (average recent embeddings per face)
    # Maps face_id -> list of recent embeddings (max smoothing_window)
    face_embedding_history: Dict[int, List[np.ndarray]] = {}
    smoothing_window = 5  # Number of frames to average

    # Additional label smoothing to reduce flicker in displayed names.
    # Maps face_id -> recent predicted labels (e.g., ["Alice", "Alice", "Unknown", ...])
    face_label_history: Dict[int, List[str]] = {}
    label_smoothing_window = 7  # More frames here = more stable, slightly slower to react
    
    try:
        while True:
            ok, frame = read_frame(cap)
            if not ok:
                break
            
            faces = det.detect(frame, max_faces=5)
            vis = frame.copy()
            
            # compute fps
            frames += 1
            dt = time.time() - t0
            if dt >= 1.0:
                fps = frames / dt
                frames = 0
                t0 = time.time()
            
            # draw + recognize each face
            h, w = vis.shape[:2]
            thumb = 112
            pad = 8
            x0 = w - thumb - pad
            y0 = 80
            shown = 0
            
            # Stay locked until manual unlock — lost speaker triggers search, not unlock.
            current_time = time.time()
            
            # Clean up embedding / label history for faces that disappeared
            active_face_ids = set(range(len(faces)))
            face_embedding_history = {k: v for k, v in face_embedding_history.items() if k in active_face_ids}
            face_label_history = {k: v for k, v in face_label_history.items() if k in active_face_ids}
            
            # Reset selection if selected face disappeared
            if selected_face_index is not None and selected_face_index >= len(faces):
                selected_face_index = None
                potential_face_to_lock = None

            locked_face_found = False
            locked_face_kps: Optional[np.ndarray] = None
            speaker_confidence = 0.0
            auto_lock_candidate: Optional[Tuple[str, np.ndarray, np.ndarray]] = None
            frame_embs: List[np.ndarray] = []
            frame_aligned: List[np.ndarray] = []
            frame_matchers: List[MatchResult] = []

            for i, f in enumerate(faces):
                aligned, _ = align_face_5pt(frame, f.kps, out_size=(112, 112))
                emb_raw = embedder.embed(aligned)

                if i not in face_embedding_history:
                    face_embedding_history[i] = []
                face_embedding_history[i].append(emb_raw)
                if len(face_embedding_history[i]) > smoothing_window:
                    face_embedding_history[i].pop(0)

                if face_embedding_history[i]:
                    emb_stack = np.stack(face_embedding_history[i], axis=0)
                    emb_smooth = emb_stack.mean(axis=0)
                    emb_smooth = emb_smooth / (np.linalg.norm(emb_smooth) + 1e-12)
                    emb = emb_smooth.astype(np.float32)
                else:
                    emb = emb_raw

                mr = matcher.match(emb)
                frame_embs.append(emb)
                frame_aligned.append(aligned)
                frame_matchers.append(mr)

            tracked_idx: Optional[int] = None
            raw_tracked_idx: Optional[int] = None
            face_kps_list = [f.kps for f in faces]
            if face_lock and frame_embs:
                raw_tracked_idx = pick_speaker_face_index(
                    frame_embs,
                    speaker_name,
                    matcher,
                    lock_emb=face_lock.target_emb,
                    face_kps_list=face_kps_list,
                    last_position=face_lock.last_position,
                )
            elif args.auto_lock and frame_embs:
                raw_tracked_idx = pick_speaker_face_index(frame_embs, speaker_name, matcher)

            if raw_tracked_idx is not None:
                speaker_match_streak += 1
                speaker_miss_streak = 0
                confirmed_tracked_idx = raw_tracked_idx
                smoothed_tracking_kps = smooth_landmarks(
                    smoothed_tracking_kps,
                    face_kps_list[raw_tracked_idx],
                    args.landmark_smooth_alpha,
                )
                tracking_kps_fresh = True
            else:
                speaker_match_streak = 0
                speaker_miss_streak += 1
                tracking_kps_fresh = False
                if speaker_miss_streak > args.track_miss_tolerance:
                    confirmed_tracked_idx = None
                    smoothed_tracking_kps = None

            if face_lock:
                tracked_idx = confirmed_tracked_idx if speaker_miss_streak <= args.track_miss_tolerance else None
            else:
                tracked_idx = raw_tracked_idx

            for i, f in enumerate(faces):
                emb = frame_embs[i]
                aligned = frame_aligned[i]
                mr = frame_matchers[i]

                is_tracked_speaker = tracked_idx is not None and i == tracked_idx
                is_speaker = is_tracked_speaker
                confidence_pct = mr.similarity * 100.0 if is_speaker else 0.0

                if is_speaker:
                    speaker_confidence = max(speaker_confidence, mr.similarity)
                    if (
                        not face_lock
                        and mr.similarity >= args.auto_lock_min_similarity
                        and speaker_match_streak >= args.track_confirm_frames
                    ):
                        auto_lock_candidate = (speaker_name, emb, f.kps)

                stable_label = speaker_name if is_speaker else "IGNORED"

                is_locked_face = False
                if face_lock and is_tracked_speaker and tracking_kps_fresh:
                    track_kps = smoothed_tracking_kps if smoothed_tracking_kps is not None else f.kps
                    actions = face_lock.update_position(track_kps)
                    face_lock.history.extend(actions)
                    for action in actions:
                        print(f"[Action] {action.type.name}: {action.details}")
                    is_locked_face = True
                    locked_face_found = True
                    locked_face_kps = track_kps.copy()
                    adapted = 0.97 * face_lock.target_emb + 0.03 * emb
                    norm = float(np.linalg.norm(adapted))
                    if norm > 1e-8:
                        face_lock.target_emb = (adapted / norm).astype(np.float32)
                elif face_lock and is_tracked_speaker and smoothed_tracking_kps is not None:
                    is_locked_face = True
                    locked_face_found = True
                    locked_face_kps = smoothed_tracking_kps.copy()
                status = " (LOCKED)" if is_locked_face else ""
                line1 = f"{stable_label}{status}"
                line2 = f"confidence={confidence_pct:.1f}%" if is_speaker else "non-speaker"
                
                is_selected = False
                
                if is_locked_face:
                    color = (255, 165, 0)
                    border_thickness = 4
                    cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), color, border_thickness)
                elif is_speaker:
                    color = (0, 255, 0)
                    border_thickness = 3
                    cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), color, border_thickness)
                else:
                    color = (96, 96, 96)
                    border_thickness = 1
                    cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), color, border_thickness)
                    ignore_overlay = vis.copy()
                    cv2.rectangle(
                        ignore_overlay,
                        (f.x1, f.y1),
                        (f.x2, f.y2),
                        (40, 40, 40),
                        -1,
                    )
                    cv2.addWeighted(ignore_overlay, 0.22, vis, 0.78, 0, vis)
                    cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), color, border_thickness)
                    draw_text_with_shadow(
                        vis, "IGNORED", (f.x1, f.y2 + 20), 0.6, color, 1, font=cv2.FONT_HERSHEY_DUPLEX
                    )
                
                draw_text_with_shadow(vis, line1, (f.x1, max(0, f.y1 - 28)), 0.85, color, 1, font=cv2.FONT_HERSHEY_DUPLEX)
                draw_text_with_shadow(vis, line2, (f.x1, max(0, f.y1 - 6)), 0.65, color, 1, font=cv2.FONT_HERSHEY_DUPLEX)
                
                if y0 + thumb <= h and shown < 4 and is_speaker:
                    vis[y0:y0 + thumb, x0:x0 + thumb] = aligned
                    draw_text_with_shadow(
                        vis,
                        f"{i+1}:{stable_label}",
                        (x0, y0 - 6),
                        0.6,
                        color,
                        1,
                        font=cv2.FONT_HERSHEY_DUPLEX,
                    )
                    y0 += thumb + pad
                    shown += 1
                
                if show_debug:
                    dbg = f"kpsLeye=({f.kps[0,0]:.0f},{f.kps[0,1]:.0f})"
                    draw_text_with_shadow(vis, dbg, (10, h - 20), 0.65, (255, 255, 255), 1, font=cv2.FONT_HERSHEY_DUPLEX)

            # Auto-lock onto the enrolled speaker (single-identity mode)
            if args.auto_lock and not face_lock and auto_lock_candidate is not None:
                name, emb, kps = auto_lock_candidate
                face_lock = FaceLock(target_name=name, target_emb=emb, last_seen=current_time)
                face_lock.update_position(kps)
                face_lock.history.append(Action(
                    ActionType.FACE_LOCKED, current_time, f"Auto-locked speaker: {name}"
                ))
                filtered_error_x = None
                stable_track_command = CMD_CENTERED
                pending_track_command = None
                pending_track_count = 0
                face_missing_since = None
                locked_face_found = True
                locked_face_kps = kps.copy()
                speaker_was_visible = False
                acquire_settle_until = current_time + args.acquire_settle_sec
                smoothed_tracking_kps = kps.copy()
                confirmed_tracked_idx = raw_tracked_idx
                speaker_match_streak = args.track_confirm_frames
                speaker_miss_streak = 0
                tracking_kps_fresh = True
                print(f"[SpeakerLock] Auto-locked onto {name} — settling {args.acquire_settle_sec:.1f}s")
                if mqtt_publisher is not None:
                    mqtt_publisher.publish(CMD_CENTERED, force=True)
                if session_logger is not None:
                    session_logger.log_event(
                        "SPEAKER_AUTO_LOCKED",
                        speaker_id=name,
                        confidence=speaker_confidence,
                        motor_command=CMD_CENTERED,
                        locked=True,
                        speaker_visible=True,
                    )
            elif not face_lock and auto_lock_candidate is not None:
                potential_face_to_lock = auto_lock_candidate

            # Movement command for ESP servo
            tracking_mode = "idle"
            in_acquire_settle = current_time < acquire_settle_until
            track_ready = speaker_match_streak >= args.track_confirm_frames
            if face_lock and locked_face_found and locked_face_kps is not None:
                tracking_mode = "settling" if in_acquire_settle else "tracking"
                if not speaker_was_visible and tracking_kps_fresh and track_ready:
                    filtered_error_x = compute_face_error_x(locked_face_kps, frame_width=w)
                    stable_track_command = CMD_CENTERED
                    pending_track_command = None
                    pending_track_count = 0
                    acquire_settle_until = current_time + args.acquire_settle_sec
                    print(f"[SpeakerLock] Re-acquired {speaker_name} — hold & follow")
                    if mqtt_publisher is not None:
                        mqtt_publisher.publish(CMD_CENTERED, force=True)
                    if session_logger is not None:
                        session_logger.log_event(
                            "SPEAKER_REACQUIRED",
                            speaker_id=speaker_name,
                            confidence=speaker_confidence,
                            motor_command=stable_track_command,
                            locked=True,
                            speaker_visible=True,
                        )
                if tracking_kps_fresh and track_ready:
                    speaker_was_visible = True
                    face_missing_since = None
                    raw_error_x = compute_face_error_x(locked_face_kps, frame_width=w)
                    if filtered_error_x is None:
                        filtered_error_x = raw_error_x
                    else:
                        filtered_error_x = (
                            args.error_smooth_alpha * raw_error_x
                            + (1.0 - args.error_smooth_alpha) * filtered_error_x
                        )
                    movement_error_x = float(filtered_error_x)

                    if in_acquire_settle:
                        movement_command = CMD_CENTERED
                        stable_track_command = CMD_CENTERED
                        pending_track_command = None
                        pending_track_count = 0
                    else:
                        desired_track_command = command_from_error_with_hysteresis(
                            error_x=movement_error_x,
                            deadzone_px=args.deadzone_px,
                            center_exit_hysteresis_px=args.center_exit_hysteresis_px,
                            previous_command=stable_track_command,
                        )
                        confirm_needed = adaptive_confirm_frames(
                            movement_error_x,
                            args.command_confirm_frames,
                        )

                        if desired_track_command == stable_track_command:
                            pending_track_command = None
                            pending_track_count = 0
                        else:
                            if pending_track_command == desired_track_command:
                                pending_track_count += 1
                            else:
                                pending_track_command = desired_track_command
                                pending_track_count = 1
                            if pending_track_count >= confirm_needed:
                                stable_track_command = desired_track_command
                                pending_track_command = None
                                pending_track_count = 0

                        movement_command = stable_track_command
                else:
                    tracking_mode = "holding"
                    movement_command = CMD_CENTERED
                    movement_error_x = float(filtered_error_x or 0.0)
            elif face_lock:
                tracking_mode = "searching"
                speaker_was_visible = False
                acquire_settle_until = 0.0
                filtered_error_x = None
                stable_track_command = CMD_CENTERED
                pending_track_command = None
                pending_track_count = 0
                if face_missing_since is None:
                    face_missing_since = current_time
                    if session_logger is not None:
                        session_logger.log_event(
                            "SPEAKER_OCCLUDED",
                            speaker_id=speaker_name,
                            confidence=speaker_confidence,
                            motor_command=CMD_OUT_OF_FRAME,
                            locked=True,
                            speaker_visible=False,
                            faces_detected=len(faces),
                        )
                lost_for = current_time - face_missing_since
                if lost_for < args.search_delay_sec:
                    movement_command = CMD_CENTERED
                else:
                    movement_command = CMD_OUT_OF_FRAME
                movement_error_x = 0.0
            elif args.auto_lock:
                tracking_mode = "searching"
                movement_command = CMD_OUT_OF_FRAME
                movement_error_x = 0.0
            else:
                tracking_mode = "idle"
                filtered_error_x = None
                stable_track_command = CMD_CENTERED
                pending_track_command = None
                pending_track_count = 0
                face_missing_since = None
                movement_command = CMD_STOPPED
                movement_error_x = 0.0

            if mqtt_publisher is not None:
                mqtt_publisher.publish(movement_command)
                mqtt_publisher.publish_status(
                    build_dashboard_status(
                        movement_command=movement_command,
                        movement_error_x=movement_error_x,
                        face_lock=face_lock,
                        faces_count=len(faces),
                        locked_face_found=locked_face_found,
                        fps=fps,
                        threshold=matcher.dist_thresh,
                        provider_name=provider_name,
                        speaker_name=speaker_name,
                        confidence=speaker_confidence if locked_face_found else None,
                        tracking_mode=tracking_mode,
                    )
                )

            if session_logger is not None:
                session_logger.log(
                    speaker_id=speaker_name,
                    confidence=speaker_confidence,
                    motor_command=movement_command,
                    error_x_px=movement_error_x,
                    faces_detected=len(faces),
                    speaker_visible=locked_face_found,
                    locked=face_lock is not None,
                )
            
            # Draw UI elements with proper spacing and modern styling
            y_offset = 35
            
            header = f"Speaker: {speaker_name} | Threshold: {matcher.dist_thresh:.2f}"
            if locked_face_found:
                header += f" | Confidence: {speaker_confidence * 100:.1f}%"
            if fps is not None:
                header += f" | FPS: {fps:.1f}"
            draw_text_box(vis, header, (12, y_offset), 0.75, (200, 255, 200), (20, 20, 20), 0.75, 6, cv2.FONT_HERSHEY_DUPLEX)
            y_offset += 40

            movement_text = f"Motor command: {movement_command}"
            if is_tracking_command(movement_command):
                movement_text += f" (err_x={movement_error_x:+.1f}px)"
            draw_text_with_shadow(vis, movement_text, (12, y_offset), 0.62, (180, 220, 255), 1, font=cv2.FONT_HERSHEY_DUPLEX)
            y_offset += 28
            
            if face_lock:
                status_text = f"SPEAKER LOCK: {face_lock.target_name} (frames {face_lock.consecutive_frames})"
                draw_text_box(vis, status_text, (12, y_offset), 0.85, (255, 200, 100), (40, 20, 0), 0.8, 8, cv2.FONT_HERSHEY_DUPLEX)
                y_offset += 40
                if face_lock.history and len(face_lock.history) > 0:
                    last_action = face_lock.history[-1]
                    action_text = f"Last event: {last_action.type.name} - {last_action.details}"
                    draw_text_with_shadow(vis, action_text, (12, h - 25), 0.65, (200, 255, 255), 1, font=cv2.FONT_HERSHEY_DUPLEX)
            else:
                if auto_lock_candidate:
                    status_text = "Searching for enrolled speaker..."
                elif len(faces) > 0:
                    ignored_count = max(0, len(faces) - (1 if tracked_idx is not None else 0))
                    status_text = f"{ignored_count} non-speaker face(s) ignored"
                else:
                    status_text = "No faces detected"
                draw_text_box(vis, status_text, (12, y_offset), 0.75, (200, 255, 200), (0, 40, 0), 0.7, 6, cv2.FONT_HERSHEY_DUPLEX)
                y_offset += 40
            
            # Handle key presses
            key_raw = cv2.waitKey(1)
            key = key_raw & 0xFF
            
            # Handle arrow keys and navigation
            # Arrow keys in OpenCV: when key==0 or 224, the next byte contains the arrow key code
            # Left=75, Right=77, Up=72, Down=80
            # Also support 'a' for left, 'f' for right (to avoid conflict with 'd' for debug)
            arrow_key = None
            if key == 0 or key == 224:  # Extended key indicator
                # Get the actual arrow key code from the next byte
                arrow_key = (key_raw >> 8) & 0xFF
            
            if arrow_key == 75 or key == ord('a'):  # Left arrow or 'a' - previous face
                if not face_lock and len(faces) > 0:
                    if selected_face_index is None:
                        selected_face_index = len(faces) - 1
                    else:
                        selected_face_index = (selected_face_index - 1) % len(faces)
                    potential_face_to_lock = None  # Will be updated in next frame
                    print(f"[FaceSelect] Selected face {selected_face_index + 1}/{len(faces)}")
            elif arrow_key == 77 or key == ord('f'):  # Right arrow or 'f' - next face
                if not face_lock and len(faces) > 0:
                    if selected_face_index is None:
                        selected_face_index = 0
                    else:
                        selected_face_index = (selected_face_index + 1) % len(faces)
                    potential_face_to_lock = None  # Will be updated in next frame
                    print(f"[FaceSelect] Selected face {selected_face_index + 1}/{len(faces)}")
            
            if key == ord("q"):  # Quit
                break
            elif key == ord("r"):  # Reload DB
                full_db = load_db_npz(db_path)
                if speaker_name in full_db:
                    matcher.db = {speaker_name: full_db[speaker_name]}
                    matcher._rebuild()
                    print(f"[recognize] reloaded speaker template: {speaker_name}")
                else:
                    print(f"[recognize] speaker '{speaker_name}' not found after reload")
            elif key in (ord("+"), ord("=")):  # Increase threshold
                matcher.dist_thresh = float(min(1.20, matcher.dist_thresh + 0.01))
                print(f"[recognize] thr(dist)={matcher.dist_thresh:.2f} (sim~{1.0-matcher.dist_thresh:.2f})")
            elif key == ord("-"):  # Decrease threshold
                matcher.dist_thresh = float(max(0.05, matcher.dist_thresh - 0.01))
                print(f"[recognize] thr(dist)={matcher.dist_thresh:.2f} (sim~{1.0-matcher.dist_thresh:.2f})")
            elif key == ord("d"):  # Toggle debug
                show_debug = not show_debug
                print(f"[recognize] debug overlay: {'ON' if show_debug else 'OFF'}")
            elif key == ord('l'):  # Lock/unlock face
                if face_lock:  # Unlock if already locked
                    save_action_history(face_lock.target_name, face_lock.history)
                    print(f"[FaceLock] Unlocked {face_lock.target_name}")
                    face_lock = None
                    selected_face_index = None
                    potential_face_to_lock = None
                    filtered_error_x = None
                    stable_track_command = CMD_CENTERED
                    pending_track_command = None
                    pending_track_count = 0
                    face_missing_since = None
                    speaker_was_visible = False
                    confirmed_tracked_idx = None
                    speaker_match_streak = 0
                    speaker_miss_streak = 0
                    smoothed_tracking_kps = None
                    tracking_kps_fresh = False
                    if mqtt_publisher is not None:
                        mqtt_publisher.publish(CMD_STOPPED, force=True)
                # Only allow locking if we have a selected recognized face
                elif potential_face_to_lock and potential_face_to_lock[0] is not None:
                    name, emb, kps = potential_face_to_lock
                    face_lock = FaceLock(
                        target_name=name,
                        target_emb=emb,
                        last_seen=current_time
                    )
                    face_lock.update_position(kps)  # Initialize position tracking
                    face_lock.history.append(Action(
                        ActionType.FACE_LOCKED,
                        current_time,
                        f"Face locked: {name}"
                    ))
                    filtered_error_x = None
                    stable_track_command = CMD_CENTERED
                    pending_track_command = None
                    pending_track_count = 0
                    face_missing_since = None
                    speaker_was_visible = False
                    acquire_settle_until = current_time + args.acquire_settle_sec
                    smoothed_tracking_kps = kps.copy()
                    confirmed_tracked_idx = raw_tracked_idx
                    speaker_match_streak = args.track_confirm_frames
                    speaker_miss_streak = 0
                    tracking_kps_fresh = True
                    if mqtt_publisher is not None:
                        mqtt_publisher.publish(CMD_CENTERED, force=True)
                    print(f"[FaceLock] Locked onto {name} — settling {args.acquire_settle_sec:.1f}s")
            
            cv2.imshow("BENAX Speaker Tracking - Press 'q' to quit", vis)
    finally:
        if face_lock and face_lock.history:
            save_action_history(face_lock.target_name, face_lock.history)
        if session_logger is not None:
            session_logger.log_event(
                "SESSION_END",
                speaker_id=speaker_name,
                motor_command=CMD_STOPPED,
                locked=face_lock is not None,
            )
            print(f"[Log] {session_logger.summary()}")
            session_logger.close()
        if mqtt_publisher is not None:
            mqtt_publisher.publish(CMD_STOPPED, force=True)
            mqtt_publisher.publish_status(
                {
                    "timestamp": time.time(),
                    "movement": CMD_STOPPED,
                    "error_x": 0.0,
                    "locked": False,
                    "target": None,
                    "locked_face_found": False,
                    "faces": 0,
                    "fps": None,
                    "threshold": round(float(matcher.dist_thresh), 3),
                    "provider": provider_name,
                    "shutdown": True,
                },
                force=True,
            )
            mqtt_publisher.close()
        det.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
