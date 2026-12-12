"""Tests for the raw-recording content gate (checks.recording).

Targets the JSON/logic branches (imu, calib, gripper-motion) plus the
end-to-end missing-file aggregation and optional RGB video decode.
"""
import json

import av
import numpy as np
from click.testing import CliRunner

from grabette_postprocess.checks.recording import (
    _check_calib,
    _check_imu,
    check_recording,
    static_gripper_joints,
)


def _write(path, obj):
    path.write_text(json.dumps(obj))


def _status():
    return {"errors": [], "warnings": [], "info": []}


# ── static_gripper_joints (feeds the fixed_gripper tag) ──────────────────

def test_static_gripper_joints_one_static(tmp_path):
    # value = [distal, proximal]: distal moves, proximal static.
    _write(tmp_path / "angle_data.json", {"samples": [
        {"cts": 0, "value": [0.0, 0.2]},
        {"cts": 100, "value": [0.5, 0.2]},
    ]})
    assert static_gripper_joints(tmp_path) == ["proximal"]


def test_static_gripper_joints_both_move(tmp_path):
    _write(tmp_path / "angle_data.json", {"samples": [
        {"cts": 0, "value": [0.0, 0.0]},
        {"cts": 100, "value": [0.5, 0.5]},
    ]})
    assert static_gripper_joints(tmp_path) == []


def test_static_gripper_joints_missing_file(tmp_path):
    assert static_gripper_joints(tmp_path) == []


# ── _check_imu ───────────────────────────────────────────────────────────

def test_check_imu_missing_gyro_errors(tmp_path):
    _write(tmp_path / "oakd_imu.json", {"samples": [
        {"kind": "accel"}, {"kind": "accel"}, {"kind": "rotation"},
    ]})
    st = _status()
    _check_imu(tmp_path, st)
    assert any("no gyro" in e for e in st["errors"])


def test_check_imu_ok_but_no_rotation_warns(tmp_path):
    _write(tmp_path / "oakd_imu.json", {"samples": [
        {"kind": "accel"}, {"kind": "gyro"},
    ]})
    st = _status()
    _check_imu(tmp_path, st)
    assert not st["errors"]
    assert any("rotation" in w for w in st["warnings"])


def test_check_imu_missing_file_is_not_an_error(tmp_path):
    # The Orbbec Gemini 305 has no IMU, so an episode from it carries no
    # oakd_imu.json. That must not be flagged: convert.py and offline_vslam both
    # handle the absence, and Phase 0 measured IMU-free odometry as
    # indistinguishable from re-running the pipeline. Reporting it as an error
    # would mark every valid 305 recording as broken.
    st = _status()
    _check_imu(tmp_path, st)
    assert not st["errors"]
    assert any("IMU-less" in i for i in st["info"])


def test_check_imu_present_but_empty_still_errors(tmp_path):
    # An OAK-D that wrote the file but captured nothing is still a real failure;
    # relaxing the missing-file case must not relax this one.
    _write(tmp_path / "oakd_imu.json", {"samples": []})
    st = _status()
    _check_imu(tmp_path, st)
    assert any("accel" in e for e in st["errors"])
    assert any("gyro" in e for e in st["errors"])


# ── _check_calib ─────────────────────────────────────────────────────────

def test_check_calib_bad_intrinsics(tmp_path):
    _write(tmp_path / "oakd_calib_offline.json", {
        "width": 640, "height": 400, "fx": 0.0, "fy": 100.0,
        "cx": 320, "cy": 200, "baseline": 0.05,
    })
    st = _status()
    _check_calib(tmp_path, st)
    assert any("intrinsics" in e for e in st["errors"])


def test_check_calib_missing_key(tmp_path):
    _write(tmp_path / "oakd_calib_offline.json", {
        "width": 640, "height": 400, "fx": 100, "fy": 100, "cx": 320, "cy": 200,
        # baseline + imu_to_cam missing
    })
    st = _status()
    _check_calib(tmp_path, st)
    assert any("missing keys" in e for e in st["errors"])


def test_check_calib_without_imu_to_cam_is_valid(tmp_path):
    # An IMU-less camera writes no imu_to_cam. offline_vslam probes for it with
    # contains() and falls back to identity, so requiring it here would reject
    # every Gemini 305 episode.
    _write(tmp_path / "oakd_calib_offline.json", {
        "width": 640, "height": 400, "fx": 311.4, "fy": 311.4,
        "cx": 318.75, "cy": 196.25, "baseline": 0.018156,
    })
    st = _status()
    _check_calib(tmp_path, st)
    assert not st["errors"]


# ── check_recording aggregate (empty dir → all required inputs missing) ──

def test_check_recording_empty_dir_reports_missing(tmp_path):
    status = check_recording(tmp_path)
    errs = " ".join(status["errors"])
    # Messages name the CANONICAL files, so an operator is told what to produce
    # now rather than the legacy name a fresh recording will never write.
    for expected in ("dcam_left.mp4", "angle_data.json",
                     "dcam_calib_offline.json"):
        assert expected in errs
    # The IMU is deliberately NOT required — see
    # test_check_imu_missing_file_is_not_an_error.
    assert "dcam_imu.json" not in errs
    assert "oakd_imu.json" not in errs


# ── right-stream expectation derived from the recorded stats ─────────────
# The Gemini 305 has no right stream, so "missing dcam_right.mp4" is a
# legitimate absence there and a real signal on an OAK-D. The discriminator
# is structural rather than a vendor list: oakd.py always writes
# right_frames (0 if the stream failed), orbbec.py never writes it.

def _episode(tmp_path, stats):
    """Minimal episode carrying only metadata.json — every other file is
    absent, which is fine: we assert on the dcam_right warning alone."""
    _write(tmp_path / "metadata.json", {"dcam": stats})
    return tmp_path


def _right_warned(status):
    return any("dcam_right" in w for w in status["warnings"])


def test_right_not_expected_when_camera_reports_no_right_stream(tmp_path):
    # Gemini 305: no right_frames key at all.
    st = check_recording(_episode(tmp_path, {"left_frames": 315, "imu_samples": 0}))
    assert not _right_warned(st)


def test_right_expected_when_camera_reports_a_right_stream(tmp_path):
    # OAK-D: right_frames present, file missing -> still a real warning.
    st = check_recording(_episode(tmp_path, {"left_frames": 229, "right_frames": 229}))
    assert _right_warned(st)


def test_right_expected_when_right_stream_failed_to_capture(tmp_path):
    # OAK-D whose right stream produced nothing: the key is still present,
    # so the check must not go quiet exactly when something went wrong.
    st = check_recording(_episode(tmp_path, {"left_frames": 229, "right_frames": 0}))
    assert _right_warned(st)


def test_right_expected_when_metadata_absent(tmp_path):
    # Legacy episode with no metadata.json: preserve the old behaviour.
    st = check_recording(tmp_path)
    assert _right_warned(st)


def test_explicit_require_right_false_still_overrides(tmp_path):
    st = check_recording(_episode(tmp_path, {"right_frames": 229}), require_right=False)
    assert not _right_warned(st)


def test_full_video_decode_detects_late_corruption(tmp_path):
    path = tmp_path / "raw_video.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=5)
        stream.codec_context.width = 32
        stream.codec_context.height = 32
        stream.codec_context.pix_fmt = "yuv420p"
        for value in (0, 85, 170):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), value, dtype=np.uint8), format="rgb24",
            )
            container.mux(stream.encode(frame))
        container.mux(stream.encode())

    healthy = check_recording(tmp_path, decode_video=True)
    assert "arducam 32x32 3f" in healthy["info"]

    # Keep the MP4 index valid and damage only the final encoded frame.
    with av.open(str(path)) as container:
        pos, size = [(p.pos, p.size) for p in container.demux(video=0) if p.size][-1]
    with path.open("r+b") as video:
        video.seek(pos)
        video.write(bytes(size))

    quick = check_recording(tmp_path)
    assert "arducam 32x32 3f" in quick["info"]

    audited = check_recording(tmp_path, decode_video=True)
    assert any("raw_video.mp4 (arducam) is unreadable" in err for err in audited["errors"])
    assert "arducam 32x32 3f" not in audited["info"]


def test_full_video_decode_labels_nested_episodes(tmp_path, monkeypatch):
    from scripts.checks import check_dataset

    for capture in ("capture-a", "capture-b"):
        episode = tmp_path / capture / "right"
        episode.mkdir(parents=True)
        (episode / "dcam_left.mp4").touch()

    def recording(episode, *, decode_video):
        errors = []
        if decode_video and episode.parent.name == "capture-a":
            errors.append("dcam_left.mp4 (dcam_left) is unreadable")
        return {"name": episode.name, "errors": errors, "warnings": [], "info": []}

    monkeypatch.setattr(check_dataset, "check_recording", recording)
    runner = CliRunner()
    result = runner.invoke(check_dataset.main, ["-i", str(tmp_path), "--decode-video"])
    assert result.exit_code == 0
    assert "ERROR capture-a/right" in result.output
    assert "OK    capture-b/right" in result.output
    assert "1/2 clean" in result.output

    quick = runner.invoke(check_dataset.main, ["-i", str(tmp_path)])
    assert quick.exit_code == 0
    assert quick.output.count("OK    right") == 2
