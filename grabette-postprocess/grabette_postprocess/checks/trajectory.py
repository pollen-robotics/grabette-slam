"""SLAM trajectory quality check (run after SLAM).

Detects common failure modes: IMU drift, relocalization jumps, zigzagging, and
unrealistic motion. Camera-agnostic — works on any camera_trajectory.csv. Used
both by scripts/checks/check_trajectory.py (CLI) and the HF Space pipeline.

The trajectory *data* layer (CSV parsing, pose/angle conversion) lives in
grabette_postprocess.trajectory; this module only judges quality.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from grabette_postprocess.trajectory import load_trajectory_csv


@dataclass
class TrajectoryReport:
    """Quality report for a single trajectory."""
    name: str
    n_frames: int = 0
    n_tracked: int = 0
    n_lost: int = 0
    tracking_pct: float = 0.0
    duration_s: float = 0.0
    total_distance_m: float = 0.0
    median_step_mm: float = 0.0
    max_step_mm: float = 0.0
    n_jumps: int = 0          # frames with step > jump_threshold
    median_angle_deg: float = 0.0
    drift_score: float = 0.0  # 0=no drift, higher=more drift-like
    method: str = "?"
    frame_skip: int = 1
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    verdict: str = "UNKNOWN"
    # Set when tracking was re-judged on an ArUco-fused trajectory
    # (fused_trajectory_report): the SLAM-alone figure, for comparison.
    raw_tracking_pct: float | None = None


# Tracked-frame share (%) below which tracking is an error / a warning.
TRACKING_ERROR_PCT = 50.0
TRACKING_WARN_PCT = 75.0


def _tracking_findings(n_tracked: int, tracking_pct: float) -> tuple[list[str], list[str]]:
    """(errors, warnings) about the share of tracked frames."""
    if n_tracked < 2:
        return [f"Only {n_tracked} tracked frames"], []
    if tracking_pct < TRACKING_ERROR_PCT:
        return [f"Very low tracking: {tracking_pct:.1f}%"], []
    if tracking_pct < TRACKING_WARN_PCT:
        return [], [f"Low tracking: {tracking_pct:.1f}%"]
    return [], []


def _is_tracking_finding(msg: str) -> bool:
    return (msg.startswith(("Very low tracking:", "Low tracking:"))
            or (msg.startswith("Only ") and msg.endswith(" tracked frames")))


def trajectory_verdict(report: TrajectoryReport) -> str:
    if report.n_tracked < 2:
        return "FAIL"
    return "BAD" if report.errors else "WARN" if report.warnings else "GOOD"


def fused_trajectory_report(report: TrajectoryReport, is_lost) -> TrajectoryReport:
    """The report of an arm built from its ArUco-fused trajectory, as the dataset
    will hold it: tracking judged on the fused is_lost (dataset.fused_is_lost,
    where the frames the casquette filled count as tracked), the motion checks
    (speed, jumps, drift, zigzag) kept from the raw SLAM. raw_tracking_pct keeps
    the SLAM-alone figure. A new report; `report` is left as it is."""
    lost = np.asarray(is_lost, dtype=bool)
    out = replace(report,
                  errors=[m for m in report.errors if not _is_tracking_finding(m)],
                  warnings=[m for m in report.warnings if not _is_tracking_finding(m)])
    if out.raw_tracking_pct is None:
        out.raw_tracking_pct = report.tracking_pct
    out.n_frames = len(lost)
    out.n_lost = int(lost.sum())
    out.n_tracked = out.n_frames - out.n_lost
    out.tracking_pct = 100.0 * out.n_tracked / out.n_frames if out.n_frames else 0.0
    if report.n_tracked < 2 and out.n_tracked >= 2:
        # check_trajectory stopped before the motion checks: nothing to keep.
        out.warnings.append("Motion not checked: SLAM alone tracked fewer than 2 frames")
    errors, warnings = _tracking_findings(out.n_tracked, out.tracking_pct)
    out.errors += errors
    out.warnings += warnings
    out.verdict = trajectory_verdict(out)
    return out


def check_trajectory(
    traj_path: Path,
    meta_path: Path | None = None,
    jump_threshold_mm: float = 50.0,
    max_reasonable_speed_ms: float = 2.0,
) -> TrajectoryReport:
    """Analyze a trajectory CSV and produce a quality report.

    Args:
        traj_path: path to camera_trajectory.csv or mapping_camera_trajectory.csv
        meta_path: optional path to slam_metadata.json
        jump_threshold_mm: flag frames with displacement above this (mm)
        max_reasonable_speed_ms: maximum plausible gripper speed (m/s)
    """
    name = traj_path.parent.name
    report = TrajectoryReport(name=name)

    df = load_trajectory_csv(traj_path)
    report.n_frames = len(df)
    report.n_lost = int(df["is_lost"].sum())
    report.n_tracked = report.n_frames - report.n_lost
    report.tracking_pct = 100.0 * report.n_tracked / report.n_frames if report.n_frames > 0 else 0.0

    if report.n_tracked < 2:
        report.errors += _tracking_findings(report.n_tracked, report.tracking_pct)[0]
        report.verdict = "FAIL"
        return report

    # Load metadata if available
    if meta_path and meta_path.is_file():
        with open(meta_path) as f:
            meta = json.load(f)
        report.method = meta.get("method", "?")
        report.frame_skip = meta.get("frame_skip", 1)

    # Extract tracked positions and timestamps
    tracked = df[~df["is_lost"].astype(bool)]
    pos = tracked[["x", "y", "z"]].values
    ts = tracked["timestamp"].values
    report.duration_s = ts[-1] - ts[0]

    # Per-frame displacement
    displacements = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    dt = np.diff(ts)
    dt[dt == 0] = 1e-6  # avoid division by zero

    report.total_distance_m = float(np.sum(displacements))
    report.median_step_mm = float(np.median(displacements) * 1000)
    report.max_step_mm = float(np.max(displacements) * 1000)
    report.n_jumps = int(np.sum(displacements > jump_threshold_mm / 1000))

    # Direction changes (angle between consecutive segments)
    segments = np.diff(pos, axis=0)
    norms = np.linalg.norm(segments, axis=1)
    angles = []
    for i in range(len(segments) - 1):
        if norms[i] > 1e-6 and norms[i + 1] > 1e-6:
            cos = np.dot(segments[i], segments[i + 1]) / (norms[i] * norms[i + 1])
            angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    if angles:
        report.median_angle_deg = float(np.median(angles))

    # Drift score: ratio of total distance to displacement.
    # Pure drift = straight line: distance ≈ displacement → ratio ≈ 1
    # Real motion: lots of back-and-forth → ratio >> 1
    # But also: IMU drift has very smooth trajectory (low angle changes)
    # and unrealistically high speed
    displacement = np.linalg.norm(pos[-1] - pos[0])
    if displacement > 1e-6:
        distance_ratio = report.total_distance_m / displacement
    else:
        distance_ratio = report.total_distance_m * 100  # large

    avg_speed = report.total_distance_m / max(report.duration_s, 0.1)

    # Drift-like: high speed + straight trajectory (low distance_ratio + low angles)
    # Real motion: moderate speed + complex trajectory (high distance_ratio + varied angles)
    if avg_speed > max_reasonable_speed_ms and distance_ratio < 3.0:
        report.drift_score = avg_speed / max_reasonable_speed_ms
    else:
        report.drift_score = 0.0

    # ---- Checks ----

    # Speed check
    if avg_speed > max_reasonable_speed_ms:
        report.errors.append(
            f"Unrealistic avg speed: {avg_speed:.2f} m/s "
            f"(total {report.total_distance_m:.2f}m in {report.duration_s:.1f}s)"
        )

    # Jump check
    if report.n_jumps > report.n_tracked * 0.1:
        report.warnings.append(
            f"{report.n_jumps} jumps > {jump_threshold_mm:.0f}mm "
            f"({100*report.n_jumps/report.n_tracked:.0f}% of frames)"
        )

    # Drift detection: high median step + low angle variation = IMU dead-reckoning
    if report.median_step_mm > 15 and report.median_angle_deg < 5:
        report.errors.append(
            f"Likely IMU drift: med_step={report.median_step_mm:.1f}mm, "
            f"med_angle={report.median_angle_deg:.1f}° (straight-line motion)"
        )

    # Zigzag detection: many large jumps with direction reversals
    if report.n_jumps > 5 and report.median_angle_deg > 90:
        report.errors.append(
            f"Zigzag pattern: {report.n_jumps} jumps with "
            f"med_angle={report.median_angle_deg:.1f}° (repeated relocalization failures)"
        )

    # Tracking rate
    errors, warnings = _tracking_findings(report.n_tracked, report.tracking_pct)
    report.errors += errors
    report.warnings += warnings

    report.verdict = trajectory_verdict(report)

    return report
