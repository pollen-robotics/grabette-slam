"""Tests for auto-derived episode quality tags (checks.tags).

These tags land in per-episode dataset metadata and let training filter out
bad episodes — so their logic is worth pinning.
"""
import json

from grabette_postprocess.checks.tags import (
    TAG_FIXED_GRIPPER,
    TAG_TRACKING_LOST,
    TAG_TRAJ_WITH_JUMPS,
    episode_tags,
    recording_tags,
    trajectory_tags,
)
from grabette_postprocess.checks.trajectory import TrajectoryReport


def test_trajectory_tags_none_is_empty():
    assert trajectory_tags(None) == []


def test_trajectory_tags_clean_is_empty():
    r = TrajectoryReport(name="x", n_tracked=100, tracking_pct=100.0,
                         n_jumps=0, median_angle_deg=10.0)
    assert trajectory_tags(r) == []


def test_trajectory_tags_tracking_lost_by_pct():
    r = TrajectoryReport(name="x", n_tracked=100, tracking_pct=40.0)
    assert TAG_TRACKING_LOST in trajectory_tags(r)


def test_trajectory_tags_tracking_lost_by_count():
    r = TrajectoryReport(name="x", n_tracked=1, tracking_pct=100.0)
    assert TAG_TRACKING_LOST in trajectory_tags(r)


def test_trajectory_tags_jumps_by_fraction():
    r = TrajectoryReport(name="x", n_tracked=100, tracking_pct=100.0,
                         n_jumps=20, median_angle_deg=10.0)
    assert TAG_TRAJ_WITH_JUMPS in trajectory_tags(r)


def test_trajectory_tags_zigzag():
    r = TrajectoryReport(name="x", n_tracked=100, tracking_pct=100.0,
                         n_jumps=6, median_angle_deg=120.0)
    assert TAG_TRAJ_WITH_JUMPS in trajectory_tags(r)


def test_recording_tags_fixed_gripper(tmp_path):
    (tmp_path / "angle_data.json").write_text(json.dumps({"samples": [
        {"cts": 0, "value": [0.0, 0.2]},
        {"cts": 100, "value": [0.5, 0.2]},   # proximal static
    ]}))
    assert recording_tags(tmp_path) == [TAG_FIXED_GRIPPER]


def test_episode_tags_combined_dedup_and_order(tmp_path):
    (tmp_path / "angle_data.json").write_text(json.dumps({"samples": [
        {"cts": 0, "value": [0.0, 0.2]},
        {"cts": 100, "value": [0.5, 0.2]},
    ]}))
    r = TrajectoryReport(name="x", n_tracked=1, tracking_pct=100.0)  # tracking_lost
    assert episode_tags(tmp_path, r) == [TAG_FIXED_GRIPPER, TAG_TRACKING_LOST]


def test_fusion_tags():
    from grabette_postprocess.checks.tags import TAG_FUSION_FAILED, fusion_tags
    assert fusion_tags(None) == [TAG_FUSION_FAILED]
    rep = {"hands": {
        "right": {"sources": {"slam": 90, "unregistered": 10, "held": 0}},
        "left": {"sources": {"slam": 95, "held": 5}}}}
    assert fusion_tags(rep) == ["left_pose_held", "right_pose_unregistered"]
    assert fusion_tags({"hands": {"left": {"sources": {"slam": 10}}}}) == []
    assert fusion_tags({"hands": {"left": {"sources": {"slam": 10, "slam_unanchored": 4}}}}
                       ) == ["left_pose_unanchored"]


def test_fusion_tags_clock_offset():
    from grabette_postprocess.checks.tags import TAG_CLOCK_OFFSET, fusion_tags
    hands = {"left": {"sources": {"slam": 10}}}

    def lag(value, estimated=True):
        return {"hands": hands, "cube_lag": {"estimated": estimated, "value_s": value,
                                             "default_s": 0.04, "reason": "fixed"}}
    assert fusion_tags(lag(0.101)) == [TAG_CLOCK_OFFSET]
    assert fusion_tags(lag(0.015)) == [TAG_CLOCK_OFFSET]
    assert fusion_tags(lag(0.048)) == []
    assert fusion_tags(lag(0.101, estimated=False)) == []   # a fixed lag says nothing


def test_with_fused_tracking():
    from grabette_postprocess.checks.tags import (TAG_FIXED_GRIPPER, TAG_TRACKING_LOST,
                                                  TAG_TRAJ_WITH_JUMPS, with_fused_tracking)
    raw = [TAG_FIXED_GRIPPER, TAG_TRACKING_LOST, TAG_TRAJ_WITH_JUMPS]
    # the casquette filled the gaps: 90 % tracked → no longer tracking_lost
    assert with_fused_tracking(raw, [0] * 9 + [1]) == [TAG_FIXED_GRIPPER, TAG_TRAJ_WITH_JUMPS]
    # still mostly lost after fusion: kept, in place
    assert with_fused_tracking(raw, [1] * 9 + [0]) == raw
    assert with_fused_tracking([TAG_FIXED_GRIPPER], [1] * 4) == [TAG_FIXED_GRIPPER,
                                                                TAG_TRACKING_LOST]
