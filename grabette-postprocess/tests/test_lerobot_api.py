"""Tier A — lerobot API-surface tripwires.

Asserts the exact lerobot symbols/signatures grabette-postprocess (dataset.py)
depends on. Fails loudly + specifically when
a lerobot bump removes/renames/moves one — the class of change that has silently
broken the pipeline before (vcodec kwarg dropped, `datasets` moved to an extra).

Skipped entirely when lerobot isn't installed (the fast pure-Python CI lane).
"""
import inspect

import pytest

pytest.importorskip("lerobot", reason="lerobot not installed (fast lane)")


def test_lerobot_dataset_importable_from_top_level():
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata  # noqa: F401


def test_rgb_encoder_config_importable():
    from lerobot.configs import RGBEncoderConfig  # noqa: F401


def test_create_takes_rgb_encoder_not_vcodec():
    from lerobot.datasets import LeRobotDataset
    params = inspect.signature(LeRobotDataset.create).parameters
    assert "rgb_encoder" in params, f"create() params: {list(params)}"
    assert "vcodec" not in params, "vcodec still present — dataset.py migration mismatch"


def test_rgb_encoder_config_accepts_vcodec():
    from lerobot.configs import RGBEncoderConfig
    RGBEncoderConfig(vcodec="h264")


def test_create_takes_streaming_encoding():
    from lerobot.datasets import LeRobotDataset
    params = inspect.signature(LeRobotDataset.create).parameters
    assert "streaming_encoding" in params
    # 0.7.1+: offline conversion must be able to block instead of dropping frames.
    assert "encoder_drop_on_full" in params


def test_lerobot_dataset_importable_from_submodule():
    # dataset.py imports it from here, not from the package top level.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: F401


def test_hf_datasets_present():
    # `datasets` (HF) was historically moved to an extra; the pipeline needs it.
    import datasets  # noqa: F401
