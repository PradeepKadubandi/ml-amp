#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Opt-in rollout videos: every frame the policy is sent, one <camera>_<k>.mp4 per camera.

Set AMP_CAPGYM_VIDEO=1 to turn it on. The files land in the task folder beside run_<k>.hdf5,
where records.episode_file_names picks them up as the episode's artifacts. Frames are encoded as
they arrive (a BEHAVIOR episode is thousands of 512x512 frames per camera). A failing encoder
only logs: a video never fails an episode.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable

import numpy as np

VIDEO_ENV = "AMP_CAPGYM_VIDEO"


def enabled(environ=None) -> bool:
    v = (os.environ if environ is None else environ).get(VIDEO_ENV, "")
    return v.strip().lower() not in ("", "0", "false", "no", "off")


class _AvWriter:
    """H.264 through PyAV, in process (no ffmpeg spawn)."""

    def __init__(self, path: str, fps: int, w: int, h: int):
        import av

        self.container = av.open(path, "w")
        self.stream = self.container.add_stream("libx264", rate=fps)
        self.stream.width, self.stream.height, self.stream.pix_fmt = w, h, "yuv420p"
        self.stream.options = {"crf": "23", "preset": "veryfast"}
        self._av = av

    def write(self, rgb: np.ndarray) -> None:
        frame = self._av.VideoFrame.from_ndarray(rgb, format="rgb24")
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)

    def close(self) -> None:
        for pkt in self.stream.encode(None):
            self.container.mux(pkt)
        self.container.close()


class _Cv2Writer:
    """MPEG-4 Part 2 through OpenCV, where PyAV is missing."""

    def __init__(self, path: str, fps: int, w: int, h: int):
        import cv2

        self.cv2 = cv2
        self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not self.vw.isOpened():
            raise RuntimeError(f"OpenCV could not open {path}")

    def write(self, rgb: np.ndarray) -> None:
        self.vw.write(self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        self.vw.release()


def _open_writer(path: str, fps: int, w: int, h: int):
    try:
        return _AvWriter(path, fps, w, h)
    except ImportError:
        return _Cv2Writer(path, fps, w, h)


class EpisodeVideo:
    """Streams each camera of each observed Frame into <task_dir>/<camera>_<k>.mp4."""

    def __init__(self, task_dir: str, k: int, control_dt: float,
                 log: Callable[..., None] | None = None):
        self.task_dir, self.k = task_dir, int(k)
        self.log = log or (lambda msg, err=False: print(msg, flush=True))
        self.fps = max(1, round(1.0 / control_dt)) if control_dt > 0 else 30
        self.writers: dict[str, object] = {}
        self.paths: list[str] = []
        self.frames = 0
        self.failed = False

    def add(self, frame) -> None:
        if self.failed:
            return
        try:
            for name, cam in frame.cameras.items():
                rgb = np.asarray(cam.rgb)
                if rgb.ndim != 3 or rgb.shape[2] < 3:
                    continue
                h, w = rgb.shape[0] & ~1, rgb.shape[1] & ~1
                rgb = np.ascontiguousarray(rgb[:h, :w, :3], dtype=np.uint8)
                wr = self.writers.get(name)
                if wr is None:
                    safe = re.sub(r"[^A-Za-z0-9.-]+", "-", name).strip("-") or "camera"
                    path = os.path.join(self.task_dir, f"{safe}_{self.k}.mp4")
                    wr = self.writers[name] = _open_writer(path, self.fps, w, h)
                    self.paths.append(path)
                wr.write(rgb)
            self.frames += 1
        except Exception as exc:  # noqa: BLE001
            self.failed = True
            self.log(f"rollout video disabled for episode {self.k}: {exc!r}", err=True)

    def close(self) -> list[str]:
        for name, wr in self.writers.items():
            try:
                wr.close()
            except Exception as exc:  # noqa: BLE001
                self.log(f"closing the {name} video of episode {self.k} failed: {exc!r}",
                         err=True)
        self.writers.clear()
        if self.paths:
            self.log(f"rollout video: {self.frames} frames at {self.fps} fps -> "
                     f"{', '.join(os.path.basename(p) for p in self.paths)}")
        return self.paths
