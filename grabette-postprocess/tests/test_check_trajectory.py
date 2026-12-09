"""Tests for the SLAM trajectory quality judge (checks.trajectory.check_trajectory).

Each test writes a synthetic camera_trajectory.csv crafted to hit one
verdict/branch. check_trajectory only reads is_lost/x/y/z/timestamp; the other
columns are filled with the real schema for realism.
"""
import numpy as np
import pandas as pd

from grabette_postprocess.checks.trajectory import (TrajectoryReport, check_trajectory,
                                                    fused_trajectory_report)

COLS = ["frame_idx", "timestamp", "state", "is_lost", "is_keyframe",
        "x", "y", "z", "q_x", "q_y", "q_z", "q_w"]


def _write_traj(path, xyz, timestamps, is_lost=None):
    xyz = np.asarray(xyz, dtype=float)
    n = len(xyz)
    is_lost = np.zeros(n, dtype=int) if is_lost is None else np.asarray(is_lost)
    rows = [[i, float(timestamps[i]), "OK", int(is_lost[i]), 0,
             xyz[i, 0], xyz[i, 1], xyz[i, 2], 0, 0, 0, 1] for i in range(n)]
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)
    return path


def test_good_trajectory(tmp_path):
    xyz = np.zeros((10, 3))
    xyz[:, 0] = np.arange(10) * 0.005            # 5mm straight steps
    xyz[:, 1] = (np.arange(10) % 2) * 0.001       # tiny wiggle -> varied angle
    t = np.linspace(0, 0.9, 10)                   # low speed
    r = check_trajectory(_write_traj(tmp_path / "camera_trajectory.csv", xyz, t))
    assert r.verdict == "GOOD"
    assert not r.errors and not r.warnings
    assert r.n_frames == 10 and r.n_lost == 0 and r.tracking_pct == 100.0
    assert r.n_jumps == 0


def test_fail_too_few_tracked(tmp_path):
    xyz = np.zeros((3, 3))
    r = check_trajectory(_write_traj(
        tmp_path / "camera_trajectory.csv", xyz, [0, 0.1, 0.2], is_lost=[1, 1, 1]))
    assert r.verdict == "FAIL"
    assert any("tracked" in e for e in r.errors)


def test_imu_drift_detected(tmp_path):
    # 20mm straight steps (median>15, angle~0<5), low speed -> IMU drift only.
    xyz = np.zeros((10, 3))
    xyz[:, 0] = np.arange(10) * 0.02
    r = check_trajectory(_write_traj(
        tmp_path / "camera_trajectory.csv", xyz, np.linspace(0, 1.0, 10)))
    assert r.verdict == "BAD"
    assert any("drift" in e.lower() for e in r.errors)
    assert not any("speed" in e.lower() for e in r.errors)


def test_zigzag_detected(tmp_path):
    # 100mm jumps reversing direction (angle~180) -> zigzag.
    xyz = np.zeros((8, 3))
    xyz[:, 0] = np.array([0, 0.1, 0, 0.1, 0, 0.1, 0, 0.1])
    r = check_trajectory(_write_traj(
        tmp_path / "camera_trajectory.csv", xyz, np.linspace(0, 1.0, 8)))
    assert r.verdict == "BAD"
    assert any("zigzag" in e.lower() for e in r.errors)


def test_unrealistic_speed_flagged(tmp_path):
    # Fast motion (0.9m in 0.2s) -> speed error present (drift may also fire).
    xyz = np.zeros((10, 3))
    xyz[:, 0] = np.arange(10) * 0.1
    r = check_trajectory(_write_traj(
        tmp_path / "camera_trajectory.csv", xyz, np.linspace(0, 0.2, 10)))
    assert r.verdict == "BAD"
    assert any("speed" in e.lower() for e in r.errors)


def test_low_tracking_warns(tmp_path):
    # 6/10 tracked (50 <= 60% < 75), tiny steps -> WARN, no errors.
    xyz = np.zeros((10, 3))
    xyz[:, 0] = np.arange(10) * 0.003
    is_lost = [0, 1, 0, 0, 1, 0, 0, 1, 1, 0]
    r = check_trajectory(_write_traj(
        tmp_path / "camera_trajectory.csv", xyz, np.linspace(0, 1.0, 10), is_lost))
    assert r.tracking_pct == 60.0
    assert r.verdict == "WARN"
    assert any("tracking" in w.lower() for w in r.warnings)
    assert not r.errors


def test_very_low_tracking_is_bad(tmp_path):
    # 4/10 tracked (40% < 50), tiny steps -> error, BAD.
    xyz = np.zeros((10, 3))
    xyz[:, 0] = np.arange(10) * 0.003
    is_lost = [0, 1, 1, 0, 1, 1, 0, 1, 1, 0]
    r = check_trajectory(_write_traj(
        tmp_path / "camera_trajectory.csv", xyz, np.linspace(0, 1.0, 10), is_lost))
    assert r.tracking_pct == 40.0
    assert r.verdict == "BAD"
    assert any("very low tracking" in e.lower() for e in r.errors)


# --- re-judged on the ArUco-fused trajectory ------------------------------------

def _raw(n_frames=100, n_lost=40, **kw):
    r = TrajectoryReport(name="arm", n_frames=n_frames, n_lost=n_lost,
                         n_tracked=n_frames - n_lost,
                         tracking_pct=100.0 * (n_frames - n_lost) / n_frames, **kw)
    return r


def test_gaps_the_casquette_filled_no_longer_fail_the_take():
    raw = _raw(errors=["Very low tracking: 40.0%"], verdict="BAD")
    lost = np.zeros(100, dtype=bool)
    lost[:3] = True
    r = fused_trajectory_report(raw, lost)
    assert r.verdict == "GOOD" and not r.errors
    assert r.n_lost == 3 and r.tracking_pct == 97.0
    assert r.raw_tracking_pct == 60.0
    assert raw.verdict == "BAD" and raw.n_lost == 40  # the SLAM report is untouched


def test_motion_findings_of_the_raw_slam_are_kept():
    raw = _raw(errors=["Very low tracking: 40.0%", "Zigzag pattern: 9 jumps"],
               warnings=["12 jumps > 50mm (20% of frames)"], verdict="BAD")
    r = fused_trajectory_report(raw, np.zeros(100, dtype=bool))
    assert r.errors == ["Zigzag pattern: 9 jumps"] and r.verdict == "BAD"
    assert r.warnings == ["12 jumps > 50mm (20% of frames)"]


def test_still_lost_after_fusion_stays_flagged():
    raw = _raw(errors=["Very low tracking: 40.0%"], verdict="BAD")
    lost = np.zeros(100, dtype=bool)
    lost[:30] = True
    r = fused_trajectory_report(raw, lost)
    assert r.verdict == "WARN" and r.warnings == ["Low tracking: 70.0%"]


def test_a_take_slam_never_tracked_can_be_saved_by_the_casquette():
    raw = _raw(n_lost=99, errors=["Only 1 tracked frames"], verdict="FAIL")
    r = fused_trajectory_report(raw, np.zeros(100, dtype=bool))
    assert r.verdict == "WARN"
    assert r.warnings == ["Motion not checked: SLAM alone tracked fewer than 2 frames"]
    assert fused_trajectory_report(raw, np.ones(100, dtype=bool)).verdict == "FAIL"
