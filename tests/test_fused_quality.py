"""pipeline.fused_quality: a trajectory check judges the arms on the trajectory the
dataset will be built from (ArUco-fused when the take has a casquette).

The fusion and the fused is_lost are stubbed: their own tests live in
grabette-postprocess. Run from the repo root:
    grabette-postprocess/.venv/bin/python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline  # noqa: E402
from grabette_postprocess import dataset  # noqa: E402
from grabette_postprocess.checks.trajectory import TrajectoryReport  # noqa: E402

EP = "20261208_095837"


def _rec(root, arms=("left", "right"), casquette=True):
    dirs = {}
    for role in arms:
        d = root / EP / role
        d.mkdir(parents=True)
        dirs[role] = d
    if casquette:
        c = root / EP / "casquette"
        c.mkdir()
        (c / "raw_video.mp4").write_bytes(b"")
    return dirs


def _bad():
    return TrajectoryReport(name="arm", n_frames=100, n_lost=40, n_tracked=60,
                            tracking_pct=60.0, warnings=["Low tracking: 60.0%"],
                            verdict="WARN")


@pytest.fixture
def stub(monkeypatch):
    """Stubbed fusion: `fusion` is its report (None = failed); masks, the fused
    is_lost per arm dir (missing = no trusted fused trajectory)."""
    state = {"fusion": {"hands": {}}, "masks": {}, "calls": 0}

    def fuse(groups, **kw):
        state["calls"] += 1
        return {ep: state["fusion"] for ep, g in groups.items() if "casquette" in g}

    monkeypatch.setattr(pipeline, "fuse_recordings", fuse)
    monkeypatch.setattr(dataset, "fused_lost_mask", lambda d: state["masks"].get(Path(d)))
    return state


def test_filled_gaps_make_the_take_usable(tmp_path, stub):
    arms = _rec(tmp_path)
    stub["masks"] = {d: np.zeros(100, dtype=bool) for d in arms.values()}
    fusion, reports, status = pipeline.fused_quality(
        [(d, _bad()) for d in arms.values()], roles=["casquette", "left", "right"])
    assert [r.verdict for _, r in reports] == ["GOOD", "GOOD"]
    assert [r.raw_tracking_pct for _, r in reports] == [60.0, 60.0]
    assert set(status.values()) == {"fused"} and EP in fusion


def _good():
    return TrajectoryReport(name="arm", n_frames=100, n_tracked=100, tracking_pct=100.0,
                            verdict="GOOD")


def test_a_failed_fusion_keeps_a_bimanual_take_and_flags_it(tmp_path, stub):
    # Kept, not dropped: a warning, so exclude_bad does not remove it.
    arms = _rec(tmp_path)
    stub["fusion"] = None
    _, reports, status = pipeline.fused_quality([(d, _good()) for d in arms.values()])
    assert all(r.verdict == "WARN" and not r.errors and "separate worlds" in r.warnings[-1]
               for _, r in reports)
    assert set(status.values()) == {"failed"}


def test_a_failed_fusion_only_warns_for_a_lone_arm(tmp_path, stub):
    arms = _rec(tmp_path, arms=("left",))
    stub["fusion"] = None
    _, reports, _ = pipeline.fused_quality([(arms["left"], _good())])
    assert reports[0][1].verdict == "WARN" and "gaps not filled" in reports[0][1].warnings[-1]


def test_an_unregistered_hand_is_kept_and_flagged(tmp_path, stub):
    arms = _rec(tmp_path)
    stub["fusion"] = {"hands": {"left": {"sources": {"slam": 100}},
                                "right": {"sources": {"slam": 90, "unregistered": 10}}}}
    stub["masks"] = {d: np.zeros(100, dtype=bool) for d in arms.values()}
    _, reports, _ = pipeline.fused_quality([(d, _bad()) for d in arms.values()])
    verdicts = {d.name: r.verdict for d, r in reports}
    assert verdicts == {"left": "GOOD", "right": "WARN"}
    right = dict((d.name, r) for d, r in reports)["right"]
    assert not right.errors and "not in the common frame" in right.warnings[-1]


def test_without_a_casquette_nothing_changes(tmp_path, stub):
    arms = _rec(tmp_path, casquette=False)
    results = [(d, _bad()) for d in arms.values()]
    fusion, reports, status = pipeline.fused_quality(results)
    assert (fusion, status, stub["calls"]) == ({}, {}, 0)
    assert reports == results


def test_the_build_reuses_the_fusion_it_is_given(tmp_path, stub, monkeypatch):
    arms = _rec(tmp_path)
    built = {}

    def no_second_fusion(*a, **kw):
        raise AssertionError("fused twice")

    def fake_build(**kw):
        built.update(kw)

    stub["masks"] = {d: np.zeros(100, dtype=bool) for d in arms.values()}
    fusion, reports, _ = pipeline.fused_quality([(d, _bad()) for d in arms.values()])
    monkeypatch.setattr(pipeline, "fuse_recordings", no_second_fusion)
    monkeypatch.setattr(dataset, "build_dataset_multi", fake_build)
    out = pipeline.build_recordings("me/ds", "task", tmp_path / "out", list(arms.values()),
                                    dict(reports), roles=["casquette", "left", "right"],
                                    log=lambda m: None, keep=[], fusion=fusion)
    assert out == [EP]
    # Tags come from the fused judgement: the casquette-filled take is not tracking_lost.
    assert not any("tracking_lost" in t for t in built["tags_by_recording"][EP])
