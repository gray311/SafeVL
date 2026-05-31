"""Uniformly sample N frames from a video file."""

import os

import cv2


def extract_frames(video_path: str, num_frames: int, out_dir: str) -> list[str]:
    """Uniformly sample ``num_frames`` frames from ``video_path``.

    Frames are written to ``out_dir`` as ``0001.jpg`` … ``{N:04d}.jpg`` and the
    list of paths is returned in temporal order.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Video has no frames: {video_path}")

    if total <= num_frames:
        indices = list(range(total))
    else:
        step = total / num_frames
        indices = [int(i * step) for i in range(num_frames)]

    out_paths = []
    for i, frame_idx in enumerate(indices, start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        out_path = os.path.join(out_dir, f"{i:04d}.jpg")
        cv2.imwrite(out_path, frame)
        out_paths.append(out_path)
    cap.release()

    if not out_paths:
        raise RuntimeError(f"Failed to read any frames from {video_path}")
    return out_paths
