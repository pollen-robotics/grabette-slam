"""Derive LeRobot-compatible per-episode tags from the pipeline's checks.

Tags are short machine-readable labels written into the built dataset's
per-episode metadata (a `tags` list-of-strings column in meta/episodes/*.parquet;
see dataset._write_episode_tags). LeRobot preserves extra episode-metadata columns
and exposes them as ``ds.meta.episodes[i]["tags"]``, so downstream training can
filter episodes by a known quality issue without re-running the checks.

Three sources, mirroring the check phases:
  - recording (pre-SLAM)  → TAG_FIXED_GRIPPER   (a gripper joint never actuated)
  - trajectory (post-SLAM) → TAG_TRACKING_LOST   (SLAM lost the camera)
                          → TAG_TRAJ_WITH_JUMPS (path riddled with relocalization
                                                 jumps, even when tracking is high)
  - ArUco fusion (casquette recordings, see fusion_tags)
                          → TAG_FUSION_FAILED, TAG_CLOCK_OFFSET,
                            {hand}_pose_unregistered, {hand}_pose_held,
                            {hand}_pose_unanchored

Auto-derived only — there is no manual tagging path.
"""

from pathlib import Path

from grabette_postprocess.checks.recording import static_gripper_joints

TAG_FIXED_GRIPPER = "fixed_gripper"
TAG_TRACKING_LOST = "tracking_lost"
TAG_TRAJ_WITH_JUMPS = "traj_with_jumps"
TAG_FUSION_FAILED = "aruco_fusion_failed"
TAG_CLOCK_OFFSET = "clock_offset"

# Gap between the estimated cube lag and the default one above which the
# devices' clocks are taken to disagree (the default holds when their NTP
# agrees; one session of 17/12/2026 was 60 ms off, the recordings of a session
# within about 6 ms of each other).
CLOCK_OFFSET_S = 0.02

# Tracked-frame percentage below which SLAM lost the camera over too much of the
# episode (matches the "Low tracking" trajectory warning threshold).
TRACKING_LOST_PCT = 75.0

# A trajectory riddled with large relocalization jumps — mirrors the two
# jump-based trajectory checks (see checks.trajectory.check_trajectory):
#   - the "N jumps > threshold" warning: jumps over JUMP_FRACTION of tracked frames
#   - the "Zigzag pattern" error: > ZIGZAG_MIN_JUMPS jumps with a median
#     direction-change above ZIGZAG_MIN_ANGLE_DEG (repeated relocalization failures)
# Either firing means the SLAM path is unreliable even when tracking % stays high.
JUMP_FRACTION = 0.1
ZIGZAG_MIN_JUMPS = 5
ZIGZAG_MIN_ANGLE_DEG = 90.0


def recording_tags(ep_dir: Path) -> list[str]:
    """Tags derivable from the raw recording (pre-SLAM). Global `fixed_gripper`
    when either gripper joint stayed static over the whole episode."""
    return [TAG_FIXED_GRIPPER] if static_gripper_joints(ep_dir) else []


def is_tracking_lost(n_tracked: int, tracking_pct: float) -> bool:
    """`tracking_lost` rule: < 2 tracked frames, or tracked on less than
    TRACKING_LOST_PCT of the episode."""
    return n_tracked < 2 or tracking_pct < TRACKING_LOST_PCT


def trajectory_tags(report) -> list[str]:
    """Tags derivable from the SLAM trajectory report (post-SLAM), stable-ordered.
    None-safe.

    `tracking_lost` when tracking was essentially absent (< 2 tracked frames) or
    SLAM held the camera for less than TRACKING_LOST_PCT of the episode.

    `traj_with_jumps` when the path is broken by large relocalization jumps —
    either the jump rate exceeds JUMP_FRACTION of tracked frames, or the zigzag
    pattern (many jumps with reversing direction) fired. Independent of tracking %,
    so it catches episodes SLAM tracked well but reconstructed unreliably."""
    if report is None:
        return []
    tags: list[str] = []
    if is_tracking_lost(report.n_tracked, report.tracking_pct):
        tags.append(TAG_TRACKING_LOST)
    jumpy = report.n_jumps > report.n_tracked * JUMP_FRACTION
    zigzag = (report.n_jumps > ZIGZAG_MIN_JUMPS
              and report.median_angle_deg > ZIGZAG_MIN_ANGLE_DEG)
    if jumpy or zigzag:
        tags.append(TAG_TRAJ_WITH_JUMPS)
    return tags


def episode_tags(ep_dir: Path, report=None) -> list[str]:
    """Combined, de-duplicated, stable-ordered tags for one built episode.

    ep_dir: the raw episode directory (for the recording-derived tags).
    report: the episode's TrajectoryReport, or None when unavailable.
    """
    seen: list[str] = []
    for tag in (*recording_tags(ep_dir), *trajectory_tags(report)):
        if tag not in seen:
            seen.append(tag)
    return seen


def fusion_tags(report: dict | None) -> list[str]:
    """Tags derivable from one recording's ArUco fusion report
    (FusionResult.report()), stable-ordered. Hand tags carry the hand prefix.

    None (fusion failed) → `aruco_fusion_failed`: every arm keeps its raw SLAM
    poses, each in its own world.
    `clock_offset`: the cube lag estimated for the recording is more than
    CLOCK_OFFSET_S away from the default, so the devices' clocks disagree (NTP).
    The fusion used the estimated lag; the tag points at the devices to fix.
    Per hand:
      - `{hand}_pose_unregistered`: no cube links the hand to the reference, so
        its poses are NOT in the common frame (hand-to-hand geometry unusable).
      - `{hand}_pose_held`: some frames had no estimate at all and hold the
        nearest known pose.
      - `{hand}_pose_unanchored`: a SLAM segment was chained across a gap longer
        than the fusion's bridge_max_gap: its motion is exact, its offset to the
        rest of the hand (and to the other hand) is not.
    """
    if report is None:
        return [TAG_FUSION_FAILED]
    tags: list[str] = []
    lag = report.get("cube_lag") or {}
    if lag.get("estimated") and abs(lag["value_s"] - lag["default_s"]) > CLOCK_OFFSET_S:
        tags.append(TAG_CLOCK_OFFSET)
    for hand, h in sorted(report.get("hands", {}).items()):
        src = h.get("sources", {})
        if src.get("unregistered"):
            tags.append(f"{hand}_pose_unregistered")
        if src.get("held"):
            tags.append(f"{hand}_pose_held")
        if src.get("slam_unanchored"):
            tags.append(f"{hand}_pose_unanchored")
    return tags


def with_fused_tracking(tags: list[str], is_lost) -> list[str]:
    """Re-decide `tracking_lost` for an arm built from its ArUco-fused trajectory:
    on the dataset's is_lost (dataset.fused_is_lost, where the frames the
    casquette filled count as tracked) instead of the raw SLAM report. The other
    tags are kept, in order; tracking_lost keeps its place (before
    traj_with_jumps)."""
    out = [t for t in tags if t != TAG_TRACKING_LOST]
    n = len(is_lost)
    n_tracked = n - sum(bool(x) for x in is_lost)
    if is_tracking_lost(n_tracked, 100.0 * n_tracked / n if n else 0.0):
        i = out.index(TAG_TRAJ_WITH_JUMPS) if TAG_TRAJ_WITH_JUMPS in out else len(out)
        out.insert(i, TAG_TRACKING_LOST)
    return out
