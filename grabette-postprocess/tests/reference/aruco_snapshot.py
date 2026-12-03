"""Snapshot of everything aruco_cube derives from the vendored Grabette URDFs,
name-agnostic (frames found by suffix), for before/after comparisons.

Per hand: every frame's pose in the root link, T_dcam_left<-aruco (the
grip<-cube extrinsic), and, for 20 seeded synthetic bimanual pairs
(T_C<-cubeL, T_C<-cubeR), the hand-to-hand pose T_dcamL<-dcamR that
bimanual.to_grip_relative returns with those extrinsics. Cube tracking itself
does not read the URDF, so synthetic pairs exercise all URDF-dependent code.

Usage: python tests/reference/aruco_snapshot.py <out.json>
       (run with the grabette-postprocess env of the tree being snapshotted)
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET

import numpy as np

from grabette_postprocess.aruco_cube import bimanual as bm
from grabette_postprocess.aruco_cube import default_urdf_path, frame_from_urdf


def _by_suffix(urdf, suffix):
    (name,) = [lk.get("name") for lk in ET.parse(urdf).getroot().findall("link")
               if lk.get("name") == suffix or lk.get("name").endswith("_" + suffix)]
    return name


def _root(urdf):
    r = ET.parse(urdf).getroot()
    child = {j.find("child").get("link") for j in r.findall("joint")}
    (root,) = [lk.get("name") for lk in r.findall("link") if lk.get("name") not in child]
    return root


def main() -> None:
    out = {}
    ext = {}
    for hand in ("left", "right"):
        urdf = str(default_urdf_path(hand))
        root = _root(urdf)
        frames = {}
        for base in ("camera", "gripper_base", "gripper_center", "thumb_tip",
                     "dcam_left", "dcam_right", "aruco"):
            frames[base] = frame_from_urdf(urdf, root, _by_suffix(urdf, base)).round(12).tolist()
        T = frame_from_urdf(urdf, _by_suffix(urdf, "dcam_left"), _by_suffix(urdf, "aruco"))
        ext[hand] = T
        out[hand] = {"root": root, "frames_in_root": frames, "T_dcam_left_aruco": T.round(12).tolist()}
    rng = np.random.default_rng(0)
    pairs = []
    for i in range(20):
        pL = {"rvec": rng.normal(0, 0.5, 3).tolist(), "tvec": (rng.normal(0, 0.2, 3) + [0, 0, 0.7]).tolist()}
        pR = {"rvec": rng.normal(0, 0.5, 3).tolist(), "tvec": (rng.normal(0, 0.2, 3) + [0, 0, 0.7]).tolist()}
        rel = bm.to_grip_relative({"T_C_cubeL": pL, "T_C_cubeR": pR}, ext["left"], ext["right"])
        pairs.append({"T_C_cubeL": pL, "T_C_cubeR": pR,
                      "T_dcamL_dcamR": bm.pose_to_mat(rel).round(12).tolist()})
    out["bimanual"] = pairs
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1)
    for hand in ("left", "right"):
        t = np.array(out[hand]["T_dcam_left_aruco"])[:3, 3]
        print(hand, out[hand]["root"], "T_dcam_left<-aruco xyz", np.round(t, 6).tolist())


if __name__ == "__main__":
    main()
