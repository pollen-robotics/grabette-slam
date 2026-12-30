"""Tier B — functional build_dataset round-trip against the installed lerobot.

Fabricates a tiny synthetic episode (two 4-frame videos + timestamps +
trajectory CSV + angles), runs dataset.build_dataset (the real create ->
add_frame -> save_episode -> finalize flow, incl. rgb_encoder h264 encoding),
then reloads the produced LeRobotDataset and asserts schema / counts / values.

This is the functional guard for a lerobot bump: if 0.x.0 breaks the builder,
this fails where the API-surface test can't. Skipped when lerobot is absent.
"""
import json
import os

import numpy as np
import pytest

pytest.importorskip("lerobot", reason="lerobot not installed (fast lane)")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2  # noqa: E402
import pandas as pd  # noqa: E402

from grabette_postprocess.dataset import build_dataset  # noqa: E402

N = 4
TS_MS = [0, 33, 66, 100]
COLS = ["frame_idx", "timestamp", "state", "is_lost", "is_keyframe",
        "x", "y", "z", "q_x", "q_y", "q_z", "q_w"]


def _write_video(path, n, w=128, h=96):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    assert vw.isOpened(), f"could not open VideoWriter for {path}"
    for i in range(n):
        frame = np.full((h, w, 3), (i * 30) % 256, dtype=np.uint8)  # distinct per frame
        vw.write(frame)
    vw.release()


def _make_episode(ep_dir, n=N, idle=0):
    ep_dir.mkdir(parents=True)
    ts_ms = TS_MS if n == N else [int(round(i * 1000 / 30)) for i in range(n)]
    _write_video(ep_dir / "raw_video.mp4", n)
    _write_video(ep_dir / "oakd_left.mp4", n)
    (ep_dir / "frame_timestamps.json").write_text(json.dumps(ts_ms))
    (ep_dir / "oakd_left_timestamps.json").write_text(
        json.dumps({"samples": [{"host_ms": t} for t in ts_ms]}))
    (ep_dir / "angle_data.json").write_text(json.dumps({"samples": [
        {"cts": t, "value": (
            [0.1 * i, 0.2 * i] if idle == 0 else
            [0.0, 0.0] if i < idle else
            [0.1 * (i - idle + 1), 0.2 * (i - idle + 1)])}
        for i, t in enumerate(ts_ms)]}))
    # trajectory: tracked frames, still for `idle` frames then moving along +x
    rows = [[i, ts_ms[i] / 1000.0, "OK", 0, 0,
             (0.01 * i if idle == 0 else
              0.0 if i < idle else 0.01 * (i - idle + 1)),
             0.0, 0.0, 0, 0, 0, 1]
            for i in range(n)]
    pd.DataFrame(rows, columns=COLS).to_csv(ep_dir / "camera_trajectory.csv", index=False)
    return ep_dir


def test_build_dataset_roundtrip(tmp_path):
    ep = _make_episode(tmp_path / "ep0")
    root = tmp_path / "ds"
    repo_id = "test/grabette_synthetic"

    build_dataset(repo_id, [ep], task="pick", fps=30, root=root, with_depth=False)

    # Reload the produced dataset and assert schema + counts + values.
    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset(repo_id, root=root)

    feats = ds.meta.features
    assert feats["observation.images.cam0"]["dtype"] == "video"
    assert feats["observation.images.dcam"]["dtype"] == "video"
    # an episode without right image / IMU → neither in the schema
    assert "observation.images.dcam_r" not in feats
    assert "imu" not in feats
    assert tuple(feats["action"]["shape"]) == (8,)
    assert "is_lost" in feats
    assert ds.meta.depth_keys == []

    assert ds.meta.total_episodes == 1
    assert ds.meta.total_frames == N
    assert ds.fps == 30

    # action[0] = [x,y,z, ax,ay,az, proximal, distal]; frame 0 -> zeros
    sample = ds[0]
    action = np.asarray(sample["action"]).ravel()
    assert action.shape == (8,)
    np.testing.assert_allclose(action[:6], 0.0, atol=1e-5)  # first pose = origin+identity
    # no metadata, no calib, no OAK-only stream → the camera can't be told
    assert ds.meta.episodes[0]["depth_camera"] == "unknown"


def test_build_dataset_trims_idle_start(tmp_path):
    # 20 frames, still for 10: onset at 10, margin 3 → drop 7, keep 13.
    ep = _make_episode(tmp_path / "ep0", n=20, idle=10)
    root = tmp_path / "ds"
    repo_id = "test/grabette_trim_idle"
    build_dataset(repo_id, [ep], task="pick", fps=30, root=root, with_depth=False,
                  trim_idle_start=True)

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset(repo_id, root=root)
    assert ds.meta.total_frames == 13
    first, last = ds[0], ds[12]
    assert int(first["frame_index"]) == 0
    np.testing.assert_allclose(float(first["timestamp"]), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(first["action"]).ravel()[0], 0.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(last["action"]).ravel()[0], 0.10, atol=1e-5)


def test_build_dataset_multi_trims_idle_start(tmp_path):
    from grabette_postprocess.dataset import build_dataset_multi

    # Right arm stays still; left arm onset at 10 → drop 7, keep 13.
    groups = {"rec0": {
        "left": _make_episode(tmp_path / "rec0" / "left", n=20, idle=10),
        "right": _make_episode(tmp_path / "rec0" / "right", n=20, idle=20),
    }}
    root = tmp_path / "ds"
    build_dataset_multi("test/grabette_trim_idle_multi", groups, ["left", "right"],
                        task="pick", fps=30, root=root, with_depth=False,
                        trim_idle_start=True)

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset("test/grabette_trim_idle_multi", root=root)
    assert ds.meta.total_frames == 13
    assert int(ds[0]["frame_index"]) == 0
    np.testing.assert_allclose(float(ds[0]["timestamp"]), 0.0, atol=1e-5)


# --- depth -----------------------------------------------------------------------
DEPTH_H, DEPTH_W = 48, 64


def _synthetic_depth(i):
    """uint16 mm: a ramp over grabette's useful range, an invalid (0) band and a
    far band beyond depth_max; shifted per frame so frames are distinguishable."""
    d = np.tile(np.linspace(90, 2900, DEPTH_W), (DEPTH_H, 1)) + 10 * i
    d[:8] = 0          # invalid pixels
    d[-8:] = 5000      # background beyond depth_max → saturates
    return d.astype(np.uint16)


def _write_depth_mkv(path, n):
    """Lossless FFV1 gray16le, like the grabette uploader produces."""
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("ffv1", rate=30)
        s.width, s.height, s.pix_fmt = DEPTH_W, DEPTH_H, "gray16le"
        for i in range(n):
            for pkt in s.encode(av.VideoFrame.from_ndarray(_synthetic_depth(i), format="gray16le")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _add_depth(ep_dir, legacy_png=False):
    samples = [{"seq": 100 + i, "host_ms": t} for i, t in enumerate(TS_MS)]
    if legacy_png:  # older recordings: oakd_depth/<seq>.png
        (ep_dir / "oakd_depth").mkdir()
        for i, s in enumerate(samples):
            cv2.imwrite(str(ep_dir / "oakd_depth" / f"{s['seq']:08d}.png"), _synthetic_depth(i))
        (ep_dir / "oakd_depth_timestamps.json").write_text(json.dumps({"samples": samples}))
    else:
        _write_depth_mkv(ep_dir / "dcam_depth.mkv", N)
        (ep_dir / "dcam_depth_timestamps.json").write_text(json.dumps({"samples": samples}))
    return ep_dir


def _assert_depth_roundtrip(ds, key):
    from grabette_postprocess.dataset import DEPTH_QUANTIZATION as Q

    info = ds.meta.features[key]["info"]
    assert info["is_depth_map"] is True
    assert info["video.depth_min"] == Q["depth_min"]
    assert info["video.depth_max"] == Q["depth_max"]
    assert info["video.use_log"] is True
    assert tuple(ds.meta.features[key]["shape"])[-2:] == (DEPTH_H, DEPTH_W) or \
        tuple(ds.meta.features[key]["shape"])[:2] == (DEPTH_H, DEPTH_W)

    for i in (0, N - 1):
        got = np.asarray(ds[i][key], dtype=np.float64).squeeze()  # mm (default unit)
        want = _synthetic_depth(i).astype(np.float64)
        assert got.shape == want.shape
        valid = (want > 0) & (want < Q["depth_max"] * 1000)
        # close range: well under a mm; whole valid range: ~0.1 % relative
        near = valid & (want < 1000)
        assert np.abs(got - want)[near].max() < 1.0
        assert (np.abs(got - want)[valid] / want[valid]).max() < 2e-3
        # invalid pixels come back at depth_min (code 0) — the documented sentinel
        np.testing.assert_allclose(got[want == 0], Q["depth_min"] * 1000, atol=1e-3)
        # beyond depth_max saturates to depth_max
        np.testing.assert_allclose(got[want == 5000], Q["depth_max"] * 1000, rtol=1e-4)


@pytest.mark.parametrize("legacy_png", [False, True], ids=["mkv", "legacy_png_dir"])
def test_build_dataset_depth_roundtrip(tmp_path, legacy_png):
    ep = _add_depth(_make_episode(tmp_path / "ep0"), legacy_png=legacy_png)
    root = tmp_path / "ds"
    repo_id = "test/grabette_depth"

    build_dataset(repo_id, [ep], task="pick", fps=30, root=root,
                  depth_size=(DEPTH_H, DEPTH_W))

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset(repo_id, root=root)
    assert ds.meta.total_frames == N
    assert ds.meta.depth_keys == ["observation.images.dcam_depth"]
    _assert_depth_roundtrip(ds, "observation.images.dcam_depth")


def test_build_dataset_skips_episode_without_depth(tmp_path):
    with_depth = _add_depth(_make_episode(tmp_path / "ep0"))
    without = _make_episode(tmp_path / "ep1")
    root = tmp_path / "ds"

    build_dataset("test/grabette_depth_skip", [with_depth, without], task="pick",
                  fps=30, root=root, depth_size=(DEPTH_H, DEPTH_W))

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset("test/grabette_depth_skip", root=root)
    assert ds.meta.total_episodes == 1


def test_build_dataset_multi_depth(tmp_path):
    from grabette_postprocess.dataset import build_dataset_multi

    groups = {"rec0": {r: _add_depth(_make_episode(tmp_path / "rec0" / r))
                       for r in ("left", "right")}}
    root = tmp_path / "ds"
    build_dataset_multi("test/grabette_depth_multi", groups, ["left", "right"],
                        task="pick", fps=30, root=root, depth_size=(DEPTH_H, DEPTH_W))

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset("test/grabette_depth_multi", root=root)
    assert sorted(ds.meta.depth_keys) == ["observation.images.left_dcam_depth",
                                          "observation.images.right_dcam_depth"]
    for key in ds.meta.depth_keys:
        _assert_depth_roundtrip(ds, key)


# --- right image, IMU, depth-camera model ------------------------------------------
IMU_DT_MS = 5  # ~200 Hz


def _add_oakd_streams(ep_dir):
    """What an OAK-D episode has on top of the shared streams: a right image and
    the BNO086 IMU (accel ramps with time, constant gyro, fixed rotation)."""
    _write_video(ep_dir / "dcam_right.mp4", N)
    (ep_dir / "dcam_right_timestamps.json").write_text(
        json.dumps({"samples": [{"host_ms": t} for t in TS_MS]}))
    samples = []
    for t in range(0, TS_MS[-1] + 1, IMU_DT_MS):
        samples += [
            {"kind": "accel", "host_ms": t, "value": [t / 1000.0, 0.0, 9.81]},
            {"kind": "gyro", "host_ms": t, "value": [0.0, 0.5, 0.0]},
            {"kind": "rotation", "host_ms": t, "value": [0.0, 0.0, 0.0, 1.0, 0.01]},
        ]
    (ep_dir / "dcam_imu.json").write_text(json.dumps({"samples": samples}))
    return ep_dir


def _set_camera(ep_dir, model):
    (ep_dir / "metadata.json").write_text(json.dumps({"depth_camera": {"model": model}}))
    return ep_dir


def test_build_dataset_right_and_imu(tmp_path):
    ep = _set_camera(_add_oakd_streams(_make_episode(tmp_path / "ep0")), "oakd")
    root = tmp_path / "ds"
    build_dataset("test/grabette_oakd", [ep], task="pick", fps=30, root=root,
                  with_depth=False)

    from lerobot.datasets import LeRobotDataset

    from grabette_postprocess.dataset import IMU_NAMES
    ds = LeRobotDataset("test/grabette_oakd", root=root)
    feats = ds.meta.features
    assert feats["observation.images.dcam_r"]["shape"] == feats[
        "observation.images.dcam"]["shape"]
    assert list(feats["imu"]["names"]) == IMU_NAMES
    assert ds.meta.total_frames == N

    for i, t in enumerate(TS_MS):
        imu = np.asarray(ds[i]["imu"]).ravel()
        np.testing.assert_allclose(imu[:3], [t / 1000.0, 0.0, 9.81], atol=1e-5)
        np.testing.assert_allclose(imu[3:6], [0.0, 0.5, 0.0], atol=1e-6)
        np.testing.assert_allclose(imu[6:], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    assert ds.meta.episodes[0]["depth_camera"] == "oakd"


def test_build_dataset_mixed_cameras_drops_optional_streams(tmp_path):
    """OAK-D + Gemini in one dataset: the schema can't hold a right image / IMU
    for every episode, so both are left out — and the camera column tells the
    episodes apart."""
    oak = _set_camera(_add_oakd_streams(_make_episode(tmp_path / "ep0")), "oakd")
    gemini = _set_camera(_make_episode(tmp_path / "ep1"), "gemini305")
    root = tmp_path / "ds"
    build_dataset("test/grabette_mixed", [oak, gemini], task="pick", fps=30,
                  root=root, with_depth=False)

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset("test/grabette_mixed", root=root)
    assert ds.meta.total_episodes == 2
    assert "observation.images.dcam_r" not in ds.meta.features
    assert "imu" not in ds.meta.features
    assert [ds.meta.episodes[i]["depth_camera"] for i in range(2)] == ["oakd", "gemini305"]


def test_build_dataset_multi_right_imu_camera(tmp_path):
    from grabette_postprocess.dataset import build_dataset_multi

    groups = {"rec0": {r: _set_camera(_add_oakd_streams(_make_episode(tmp_path / "rec0" / r)),
                                      "oakd")
                       for r in ("left", "right")}}
    root = tmp_path / "ds"
    build_dataset_multi("test/grabette_multi_oakd", groups, ["left", "right"],
                        task="pick", fps=30, root=root, with_depth=False)

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset("test/grabette_multi_oakd", root=root)
    feats = ds.meta.features
    for r in ("left", "right"):
        for cam in ("cam0", "dcam", "dcam_r"):
            assert f"observation.images.{r}_{cam}" in feats
        assert ds.meta.episodes[0][f"{r}_depth_camera"] == "oakd"
    assert tuple(feats["imu"]["shape"]) == (20,)
    assert feats["imu"]["names"][0] == "left_ax" and feats["imu"]["names"][10] == "right_ax"


def test_depth_camera_model_fallbacks(tmp_path):
    from grabette_postprocess.episode_files import depth_camera_model

    ep = tmp_path / "ep"
    ep.mkdir()
    assert depth_camera_model(ep) == "unknown"
    (ep / "dcam_calib.json").write_text(json.dumps({"name": "Orbbec Gemini 305"}))
    assert depth_camera_model(ep) == "gemini305"
    (ep / "dcam_calib.json").write_text(json.dumps({"productName": "OAK-D-SR"}))
    assert depth_camera_model(ep) == "oakd"
    (ep / "dcam_calib.json").unlink()
    (ep / "oakd_imu.json").write_text("{}")  # legacy name, OAK-only stream
    assert depth_camera_model(ep) == "oakd"
    _set_camera(ep, "gemini305")  # metadata wins
    assert depth_camera_model(ep) == "gemini305"


# --- ArUco fusion: casquette observer + fused trajectories ---------------------------

def _make_casquette(d):
    d.mkdir(parents=True)
    _write_video(d / "raw_video.mp4", N)
    (d / "frame_timestamps.json").write_text(json.dumps(TS_MS))
    return d


def test_build_dataset_multi_fused_poses(tmp_path):
    """With a casquette, actions come from the fused CSV when the fusion step
    wrote one, `pose_source` carries its per-frame codes, and an arm without a
    fused CSV is marked raw (-1) and makes the episode's pose_frame "raw"."""
    from grabette_postprocess.pose_sources import FUSED_CSV
    from grabette_postprocess.dataset import POSE_SOURCES, build_dataset_multi

    groups = {}
    for rec in ("rec0", "rec1", "rec2"):
        g = {r: _add_depth(_make_episode(tmp_path / rec / r)) for r in ("left", "right")}
        g["casquette"] = _make_casquette(tmp_path / rec / "casquette")
        groups[rec] = g
    # rec0: both arms fused (right shifted by 1 m, two cube-filled frames);
    # rec1: fusion failed, no fused CSV.
    for r in ("left", "right"):
        df = pd.read_csv(groups["rec0"][r] / "camera_trajectory.csv")
        df["source"] = "slam"
        if r == "right":
            df["y"] += 1.0
            df.loc[1:2, "source"] = "cube_direct"
        df.to_csv(groups["rec0"][r] / FUSED_CSV, index=False)
    # rec2: fused, but the right hand has no cube link (own world)
    for r in ("left", "right"):
        df = pd.read_csv(groups["rec2"][r] / "camera_trajectory.csv")
        df["source"] = "slam" if r == "left" else "unregistered"
        df.to_csv(groups["rec2"][r] / FUSED_CSV, index=False)

    root = tmp_path / "ds"
    build_dataset_multi("test/grabette_fused", groups, ["left", "right", "casquette"],
                        task="pick", fps=30, root=root, depth_size=(DEPTH_H, DEPTH_W))

    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset("test/grabette_fused", root=root)
    assert ds.meta.features["pose_source"]["names"] == ["left_pose_source",
                                                        "right_pose_source"]
    eps = [ds.meta.episodes[i] for i in range(3)]
    assert [e["pose_frame"] for e in eps] == ["fused", "raw", "raw"]

    cube = POSE_SOURCES.index("cube_direct")
    rows = [ds[i] for i in range(len(ds))]
    ep0 = [r for r in rows if int(r["episode_index"]) == 0]
    ep1 = [r for r in rows if int(r["episode_index"]) == 1]
    assert [float(r["pose_source"][1]) for r in ep0] == [0, cube, cube, 0]
    assert all(float(r["pose_source"][0]) == 0 for r in ep0)
    assert all(np.isclose(float(r["action"][9]), 1.0) for r in ep0)   # right y, fused
    assert all((r["pose_source"] == -1).all() for r in ep1)
    assert all(np.isclose(float(r["action"][9]), 0.0) for r in ep1)   # raw SLAM


def test_fused_csv_with_unknown_source_falls_back_to_raw(tmp_path):
    """A fused CSV whose `source` holds an unknown or empty label is not trusted:
    the arm keeps its raw SLAM poses (pose_source -1) instead of the recording
    being skipped or the whole build aborting."""
    from grabette_postprocess.pose_sources import FUSED_CSV
    from grabette_postprocess.dataset import _load_arm_streams

    ep = _add_depth(_make_episode(tmp_path / "left"))
    df = pd.read_csv(ep / "camera_trajectory.csv")
    df["y"] += 1.0
    df["source"] = "slam"
    df.loc[1, "source"] = "from_the_future"
    df.loc[2, "source"] = None
    df.to_csv(ep / FUSED_CSV, index=False)

    arm = _load_arm_streams(ep, (64, 64), fused=True)
    assert (arm["pose_source"] == -1).all()
    assert np.allclose(arm["actions"][:, 1], 0.0)        # raw y, not the fused +1 m


def test_dataset_import_does_not_need_cv2_aruco():
    """The builder only needs the fusion's names (pose_sources): importing it must
    not load the aruco_cube package, whose import requires cv2.aruco (contrib).
    Otherwise every build, casquette or not, breaks where cv2.aruco is missing."""
    import subprocess
    import sys
    code = ("import sys, grabette_postprocess.dataset; "
            "sys.exit('grabette_postprocess.aruco_cube' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# --- is_lost of a fused trajectory (fused_is_lost) ---------------------------------

def _fil(src, raw, dt=0.05):
    from grabette_postprocess.dataset import fused_is_lost
    return fused_is_lost(src, raw, np.arange(len(src)) * dt).astype(int).tolist()


def test_fused_is_lost_cube_filled_frames_are_tracked():
    assert _fil(["slam", "cube_direct", "cube_head", "slam"], [0, 1, 1, 0]) == [0, 0, 0, 0]


def test_fused_is_lost_held_and_unregistered_keep_raw_flag():
    assert _fil(["slam", "held", "slam"], [0, 1, 0]) == [0, 1, 0]
    assert _fil(["unregistered"] * 3, [0, 1, 0]) == [0, 1, 0]


def test_fused_is_lost_interp_trusted_only_short_and_anchored():
    # span between the bracketing poses: 2 * dt
    assert _fil(["slam", "interp", "slam"], [0, 1, 0], dt=0.1) == [0, 0, 0]    # 0.2 s
    assert _fil(["slam", "interp", "slam"], [0, 1, 0], dt=0.15) == [0, 1, 0]   # 0.3 s
    assert _fil(["slam", "interp", "interp", "slam"], [0, 1, 1, 0], dt=0.1
                ) == [0, 1, 1, 0]                                              # 0.3 s
    # short, but bracketed by a chained segment: the gap carries its offset
    assert _fil(["slam_aligned", "interp", "slam"], [0, 1, 0]) == [0, 1, 1]


def test_fused_is_lost_marks_both_junctions_of_a_chained_segment():
    src = ["slam", "slam", "held", "slam_unanchored", "slam_unanchored", "held",
           "slam", "slam"]
    raw = [0, 0, 1, 0, 0, 1, 0, 0]
    assert _fil(src, raw) == [0, 0, 1, 1, 0, 1, 1, 0]
    # two chained segments in a row: each start is a junction
    assert _fil(["slam_aligned", "held", "slam_aligned", "held", "slam"],
                [0, 1, 0, 1, 0]) == [0, 1, 1, 1, 1]
    # a chained segment opening the episode has no junction before it
    assert _fil(["slam_aligned", "slam_aligned", "held", "slam"], [0, 0, 1, 0]
                ) == [0, 0, 1, 1]


def test_fused_arm_is_lost_rewritten(tmp_path):
    """A fused arm's is_lost comes from its pose sources: cube-filled frames are
    tracked even though the raw SLAM lost them."""
    from grabette_postprocess.dataset import _load_arm_streams, fused_lost_mask
    from grabette_postprocess.pose_sources import FUSED_CSV

    ep = _add_depth(_make_episode(tmp_path / "left"))
    df = pd.read_csv(ep / "camera_trajectory.csv")
    df["is_lost"] = [0, 1, 1, 0]
    df["source"] = ["slam", "cube_direct", "cube_head", "slam"]
    df.to_csv(ep / FUSED_CSV, index=False)

    assert _load_arm_streams(ep, (64, 64), fused=True)["is_lost"].tolist() == [0, 0, 0, 0]
    assert fused_lost_mask(ep).tolist() == [False] * 4
    (ep / FUSED_CSV).unlink()
    assert fused_lost_mask(ep) is None
