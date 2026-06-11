import sys
from typing import Optional, Sequence, Tuple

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


def open_camera(
    preferred_index: int = 0,
    fallbacks: Sequence[int] = (0, 1, 2),
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> cv2.VideoCapture:
    """
    Open the first camera that can read a frame.
    Tries preferred_index first, then other indices in fallbacks.
    """
    indices: list[int] = []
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
    cap = open_camera(width=1280, height=720)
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
