import argparse
import sys
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _capture_backend() -> int:
    if sys.platform == "win32":
        return getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)
    return cv2.CAP_ANY


def read_frame(
    cap: cv2.VideoCapture,
    retries: int = 8,
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Read a valid BGR frame, skipping corrupt buffers some webcams return
    after resolution changes (common on Windows DirectShow).
    """
    for _ in range(retries):
        try:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
                continue
            if not frame.flags["C_CONTIGUOUS"]:
                frame = np.ascontiguousarray(frame)
            return True, frame
        except cv2.error:
            continue
    return False, None


def _warmup_camera(cap: cv2.VideoCapture, frames: int = 8) -> None:
    for _ in range(frames):
        cap.grab()
        cap.retrieve()


def probe_cameras(max_index: int = 6) -> List[Tuple[int, int, int]]:
    """
    Return working camera indices as (index, width, height).
    Useful to find which index is the external USB camera.
    """
    backend = _capture_backend()
    found: List[Tuple[int, int, int]] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = read_frame(cap, retries=3)
        if ok and frame is not None:
            h, w = frame.shape[:2]
            found.append((idx, w, h))
        cap.release()
    return found


def print_camera_list(max_index: int = 6) -> None:
    cameras = probe_cameras(max_index=max_index)
    if not cameras:
        print("No cameras found. Check USB connection and Windows camera privacy settings.")
        return
    print("Available cameras:")
    for idx, w, h in cameras:
        print(f"  index {idx}: {w}x{h}")


def open_camera(
    preferred_index: int = 0,
    fallbacks: Sequence[int] = (0, 1, 2),
    width: Optional[int] = None,
    height: Optional[int] = None,
    strict: bool = False,
) -> cv2.VideoCapture:
    """
    Open the first camera that can read a frame.
    Tries preferred_index first, then other indices in fallbacks.
    If strict=True, only preferred_index is used (for --camera selection).
    """
    if strict:
        indices = [preferred_index]
    else:
        indices = []
        for idx in (preferred_index, *fallbacks):
            if idx not in indices:
                indices.append(idx)

    backend = _capture_backend()
    last_error = ""
    for idx in indices:
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            last_error = f"index {idx} did not open"
            continue

        if width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        if height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

        _warmup_camera(cap)

        ok, _ = read_frame(cap)
        if ok:
            print(f"Camera opened at index {idx}")
            if width is not None and height is not None:
                actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"Camera resolution: {actual_w}x{actual_h}")
                if actual_w != width or actual_h != height:
                    print(
                        f"  (Requested {width}x{height}, camera using {actual_w}x{actual_h})"
                    )
            return cap

        cap.release()
        last_error = f"index {idx} opened but failed to read a frame"

    raise RuntimeError(
        f"Camera not available. Tried indices {indices}. Last error: {last_error}"
    )


def main():
    parser = argparse.ArgumentParser(description="Test webcam or list camera indices.")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List working camera indices and exit.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index to open (default: 0). Use --list to discover indices.",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    if args.list:
        print_camera_list()
        return

    cap = open_camera(
        preferred_index=args.camera,
        width=args.width,
        height=args.height,
        strict=True,
    )
    print("Camera test. Press 'q' to quit.")

    try:
        while True:
            ok, frame = read_frame(cap)
            if not ok:
                print("Failed to read frame.")
                break

            cv2.imshow("Camera Test", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
