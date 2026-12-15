#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""The preflight check: before the first model call, refuse an episode whose cameras are blank.

A broken renderer (e.g. Isaac Sim's colour output missing, every RGB pixel 0) still yields frames
of the right shape, and an agent then works blind and spends its whole budget. A frame whose
pixels all lie within BLANK_RANGE of each other is blank: a real scene, even a dark one, has
texture. Set AMP_AGENT_PREFLIGHT=0 to skip the check (e.g. a task that is meant to start black).
"""

from __future__ import annotations

import io
import os
from collections.abc import Callable, Iterable

PREFLIGHT_ENV = "AMP_AGENT_PREFLIGHT"
BLANK_RANGE = 3  # JPEG ringing on a constant image stays within a couple of levels


def enabled(environ=None) -> bool:
    v = (os.environ if environ is None else environ).get(PREFLIGHT_ENV, "1")
    return v.strip().lower() not in ("0", "false", "no", "off")


def blank_reason(jpeg: bytes) -> str | None:
    """Why the encoded frame is blank, or None when it shows something."""
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as im:
        a = np.asarray(im.convert("RGB"))
    if a.size == 0:
        return "an empty image"
    lo, hi = int(a.min()), int(a.max())
    if hi - lo <= BLANK_RANGE:
        return f"every pixel is {lo}" if lo == hi else f"every pixel is within {lo}..{hi}"
    return None


def check_cameras(cameras: Iterable[str], frame: Callable[[str], bytes]) -> dict:
    """{"blank": {cam: why}, "checked": [cams], "errors": {cam: error}} over the given cameras."""
    out: dict = {"blank": {}, "checked": [], "errors": {}}
    for cam in cameras:
        try:
            why = blank_reason(frame(cam))
        except Exception as e:  # noqa: BLE001
            out["errors"][cam] = f"{type(e).__name__}: {e}"[:300]
            continue
        out["checked"].append(cam)
        if why is not None:
            out["blank"][cam] = why
    return out


def fault_text(result: dict) -> str | None:
    """The fault's reason when any checked camera is blank, else None."""
    blank = result.get("blank") or {}
    if not blank:
        return None
    parts = ", ".join(f"{cam} ({why})" for cam, why in blank.items())
    return f"blank RGB from {len(blank)} of {len(result.get('checked') or [])} cameras: {parts}"
