"""Guards for the Grabette model-name registry (grabette_postprocess.grabette_names).

1. The vendored URDFs hold exactly the registry's names (root link included),
   and are byte copies of the device repo's models (2026-12-03 export with the
   dcam eyes moved -13.240 mm along their optical axis, 2026-12-07-dcam-depth).
2. No code spells a model name: quoted literals of registry names or of the
   retired pre-prefix names only appear in grabette_names.py.
"""
from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from grabette_postprocess import grabette_names as names
from grabette_postprocess.aruco_cube import default_urdf_path

PKG = Path(__file__).resolve().parents[1] / "grabette_postprocess"

# sha256 of pollen-robotics/grabette packages/grabette/urdf/grabette_<hand>/robot.urdf
# (branch refactor/grabette-side-names, = onshape_exports/2026-12-07-dcam-depth r_grabette /
# l_grabette: the 2026-12-03 export + grabette-policy dcam_depth.py, #42 D1).
SHA256 = {
    "right": "e5d943de9ea53c4a986ab2162c1c98bf00b02819ea7870e3588e064f7c280403",
    "left": "4a5f42db78800ef02b35b8799f8437507e622331c66b280e432d8efc11ed10e1",
}


@pytest.mark.parametrize("hand", ["right", "left"])
def test_vendored_urdf_names_are_exactly_the_registry(hand):
    side = names.side_of(hand)
    root = ET.parse(default_urdf_path(hand)).getroot()
    links = {lk.get("name") for lk in root.findall("link")}
    joints = {j.get("name") for j in root.findall("joint")}
    children = {j.find("child").get("link") for j in root.findall("joint")}
    assert links == set(names.links(side)) | set(names.frames(side))
    assert joints == set(names.joints(side)) | set(names.frame_joints(side))
    assert links - children == {names.root_link(side)}


@pytest.mark.parametrize("hand", ["right", "left"])
def test_vendored_urdf_is_the_device_model(hand):
    assert hashlib.sha256(default_urdf_path(hand).read_bytes()).hexdigest() == SHA256[hand]


def test_no_model_name_literals_outside_the_registry():
    model = set(names.RETIRED_NAMES)
    for s in names.SIDES:
        model |= {*names.links(s), *names.frames(s), *names.frame_joints(s), *names.joints(s)}
    pattern = re.compile(r"""["'](%s)["']""" % "|".join(sorted(map(re.escape, model))))
    hits = [f"{f.relative_to(PKG)}:{n}: {line.strip()}"
            for f in PKG.rglob("*.py") if f.name != "grabette_names.py"
            for n, line in enumerate(f.read_text().splitlines(), 1) if pattern.search(line)]
    assert not hits, "model names must come from grabette_names:\n" + "\n".join(hits)
