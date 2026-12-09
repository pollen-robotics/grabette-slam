"""Names of the depth-camera files inside a raw episode, old and new.

Recordings used to be named after the hardware — `oakd_left.mp4`, `oakd_imu.json`,
`oak_mask.png` — which stopped being true once the Orbbec Gemini 305 became a
supported camera: a Gemini recording was writing files claiming to be an OAK-D's.
The canonical prefix is now `dcam_` ("depth camera"), which is honest whichever
camera produced the episode.

**Readers must go through `resolve()`**, never a bare literal. Every episode
recorded before this change — including the ones already on the Hub — still uses
`oakd_*`, and those datasets are not being rewritten. `resolve()` prefers the
canonical name and falls back to the legacy one, so both layouts keep working.

The fallback is deliberate debt with an exit: once no `oakd_*` episodes are still
in circulation, drop `LEGACY_NAMES` and the fallback branch, and `resolve()`
becomes a plain path join.
"""

from __future__ import annotations

import json
from pathlib import Path

CANONICAL_PREFIX = "dcam_"

# Canonical name -> the legacy name it replaced. Most are a prefix swap; the mask
# is the exception, because it was `oak_mask.png` rather than `oakd_mask.png`.
LEGACY_NAMES = {
    "dcam_left.mp4": "oakd_left.mp4",
    "dcam_right.mp4": "oakd_right.mp4",
    "dcam_depth.mkv": "oakd_depth.mkv",
    "dcam_depth": "oakd_depth",                      # per-frame PNG directory
    "dcam_imu.json": "oakd_imu.json",
    "dcam_calib.json": "oakd_calib.json",
    "dcam_calib_offline.json": "oakd_calib_offline.json",
    "dcam_left_timestamps.json": "oakd_left_timestamps.json",
    "dcam_right_timestamps.json": "oakd_right_timestamps.json",
    "dcam_depth_timestamps.json": "oakd_depth_timestamps.json",
    "dcam_clock_pairs.json": "oakd_clock_pairs.json",
    "dcam_mask.png": "oak_mask.png",
}

# metadata.json grew up with the same problem: the per-stream stats live under an
# "oakd" key. New recordings write "dcam"; `metadata_stats()` reads either.
CANONICAL_META_KEY = "dcam"
LEGACY_META_KEY = "oakd"


def legacy_name(name: str) -> str:
    """The pre-`dcam_` name for a canonical one (itself, if there isn't one)."""
    return LEGACY_NAMES.get(name, name)


def resolve(ep_dir: Path, name: str) -> Path:
    """Path to `name` inside `ep_dir`, accepting a legacy-named episode.

    Returns the canonical path when it exists, otherwise the legacy path when
    *that* exists. When neither exists the canonical path is returned, so callers
    reporting "missing <file>" name the file people should be producing now.
    """
    ep_dir = Path(ep_dir)
    canonical = ep_dir / name
    if canonical.exists():
        return canonical
    legacy = ep_dir / legacy_name(name)
    if legacy.exists():
        return legacy
    return canonical


def metadata_stats(meta: dict) -> dict:
    """Per-stream capture stats from metadata.json, under either key."""
    return meta.get(CANONICAL_META_KEY) or meta.get(LEGACY_META_KEY) or {}


def camera_info(meta: dict) -> dict:
    """Which depth camera recorded this episode, from metadata.json.

    Returns `{}` for episodes recorded before this was captured — honest, since
    those genuinely do not say. Callers that need a label can fall back to
    sniffing `dcam_calib.json`, whose identity fields are vendor-specific
    (`productName` on an OAK-D, `name` on an Orbbec).
    """
    return meta.get("depth_camera") or {}


def describe_camera(meta: dict) -> str:
    """One-line camera description for reports; "unknown" when unrecorded."""
    info = camera_info(meta)
    if not info:
        return "unknown"
    label = info.get("name") or info.get("model") or "unknown"
    serial = info.get("serial")
    return f"{label} ({serial})" if serial else label


UNKNOWN_CAMERA = "unknown"


def depth_camera_model(ep_dir: Path) -> str:
    """Which depth camera recorded this episode: "oakd", "gemini305",
    "stereo_uvc" (grabette's `depth_camera` setting) or "unknown".

    The file names are vendor-neutral, so the model has to be read from the
    episode itself, in order of reliability:
      1. metadata.json `depth_camera.model` — written by every recent recording.
      2. dcam_calib.json identity — vendor-specific keys: the OAK-D eeprom dump
         carries `productName`, the Orbbec dump a `name` ("… Gemini 305 …").
      3. Hardware-only streams: an IMU or a right image means OAK-D, since the
         Gemini 305 records neither.
    The legacy `oakd_*` names are NOT taken as evidence: Gemini episodes were
    written under those names before the dcam_ rename.
    """
    ep_dir = Path(ep_dir)
    meta_path = ep_dir / "metadata.json"
    if meta_path.is_file():
        try:
            model = camera_info(json.loads(meta_path.read_text())).get("model")
        except (OSError, ValueError):
            model = None
        if model:
            return str(model)

    calib_path = resolve(ep_dir, "dcam_calib.json")
    if calib_path.is_file():
        try:
            calib = json.loads(calib_path.read_text())
        except (OSError, ValueError):
            calib = None
        if isinstance(calib, dict):
            if calib.get("productName"):
                return "oakd"
            if "gemini" in str(calib.get("name", "")).lower():
                return "gemini305"

    if resolve(ep_dir, "dcam_imu.json").is_file() or resolve(ep_dir, "dcam_right.mp4").is_file():
        return "oakd"
    return UNKNOWN_CAMERA


def is_legacy_episode(ep_dir: Path) -> bool:
    """True when this episode uses the old `oakd_*` layout.

    Handy for reporting which convention an episode is in; not needed to read it.
    """
    ep_dir = Path(ep_dir)
    return not (ep_dir / "dcam_left.mp4").exists() and (ep_dir / "oakd_left.mp4").exists()


# ---------------------------------------------------------------- clocks
# Shared by the dataset builder and the ArUco fusion so both put the streams of a
# synchronized multi-device recording on the same clock.

def load_capture_started(ep_dir: Path) -> float | None:
    """Wall-clock capture start (epoch seconds) from metadata.json's sync block.
    Used to align the arms of a synchronized multi-device recording onto a common
    clock. None when absent (a non-synchronized/solo recording) → treated as 0."""
    p = Path(ep_dir) / "metadata.json"
    if not p.is_file():
        return None
    try:
        iso = (json.loads(p.read_text()).get("sync") or {}).get("capture_started_utc")
        if not iso:
            return None
        from datetime import datetime
        return datetime.fromisoformat(iso).timestamp()
    except Exception:
        return None


def clock_offset(ep_dir: Path, ref_dir: Path) -> float:
    """Seconds to add to ep_dir's own timestamps to put them on ref_dir's clock
    (capture_started delta); 0 when either start is unknown, as in the builder."""
    a, r = load_capture_started(ep_dir), load_capture_started(ref_dir)
    return (a - r) if (a is not None and r is not None) else 0.0


def load_video_timestamps(episode_dir: Path, video_path: Path):
    """Return per-frame timestamps in seconds (numpy array) for an RPi video.

    Uses frame_timestamps.json if present (ms, relative to recording start).
    Falls back to uniform timestamps derived from the video's declared fps.
    """
    import numpy as np

    ft_path = Path(episode_dir) / "frame_timestamps.json"
    if ft_path.is_file():
        with open(ft_path) as f:
            ts_ms = json.load(f)
        if ts_ms:  # non-empty; empty [] falls through to the uniform fallback
            return np.array(ts_ms, dtype=np.float64) / 1000.0

    # Fallback: uniform timestamps
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return np.arange(n_frames, dtype=np.float64) / video_fps
