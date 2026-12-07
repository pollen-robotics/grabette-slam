"""Gate: aruco_snapshot_before.json (aruco-cube-pipeline URDFs) vs
aruco_snapshot_after.json (2026-12-03 side-prefixed export). Exit 1 on any
unexplained difference.

Expected: left identical; right identical except dcam_left/dcam_right swapped
(new dcam_left == old dcam_right), hence
  T_dcam_left<-aruco(right, new) == inv(old dcam_right) @ old aruco, and
  T_dcamL<-dcamR(new) == T_dcamL<-dcamR(old) @ D, D = inv(old dcam_left) @ new
  dcam_left (the move of the right's SLAM frame: 18 mm along x).

Usage: python tests/reference/aruco_diff.py   (paths relative to this file)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TOL = 1e-9


def main() -> int:
    b = json.loads((HERE / "aruco_snapshot_before.json").read_text())
    a = json.loads((HERE / "aruco_snapshot_after.json").read_text())
    A = lambda x: np.asarray(x, float)  # noqa: E731
    bad = []
    print(f"roots: left {b['left']['root']} -> {a['left']['root']}, right {b['right']['root']} -> {a['right']['root']}")
    for hand in ("left", "right"):
        swap = {"dcam_left": "dcam_right", "dcam_right": "dcam_left"} if hand == "right" else {}
        for f, T in b[hand]["frames_in_root"].items():
            d = np.abs(A(a[hand]["frames_in_root"][swap.get(f, f)]) - A(T)).max()
            if d > TOL:
                bad.append(f"{hand} frame {f}: {d}")
        Tb, Ta = A(b[hand]["T_dcam_left_aruco"]), A(a[hand]["T_dcam_left_aruco"])
        fb = {k: A(v) for k, v in b[hand]["frames_in_root"].items()}
        expect = np.linalg.inv(fb["dcam_left" if hand == "left" else "dcam_right"]) @ fb["aruco"]
        d = np.abs(Ta - expect).max()
        if d > TOL:
            bad.append(f"{hand} T_dcam_left<-aruco: {d}")
        print(f"{hand}: frames identical{' up to the eye swap' if swap else ''}; "
              f"T_dcam_left<-aruco xyz {np.round(Tb[:3, 3], 6).tolist()} -> {np.round(Ta[:3, 3], 6).tolist()}"
              f" (change {np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * 1e3:.3f} mm,"
              f" rot change {np.abs(Ta[:3, :3] - Tb[:3, :3]).max():.1e})")
    fb = {k: A(v) for k, v in b["right"]["frames_in_root"].items()}
    fa = {k: A(v) for k, v in a["right"]["frames_in_root"].items()}
    D = np.linalg.inv(fb["dcam_left"]) @ fa["dcam_left"]
    worst, dt, dr = 0.0, [], []
    for pb, pa in zip(b["bimanual"], a["bimanual"]):
        assert pb["T_C_cubeL"] == pa["T_C_cubeL"] and pb["T_C_cubeR"] == pa["T_C_cubeR"]
        Rb, Ra = A(pb["T_dcamL_dcamR"]), A(pa["T_dcamL_dcamR"])
        worst = max(worst, np.abs(Ra - Rb @ D).max())
        dt.append(np.linalg.norm(Ra[:3, 3] - Rb[:3, 3]) * 1e3)
        dr.append(np.abs(Ra[:3, :3] - Rb[:3, :3]).max())
    if worst > 1e-9:
        bad.append(f"bimanual: new != old @ D by {worst}")
    print(f"bimanual T_dcamL<-dcamR, 20 pairs: new == old @ D to {worst:.1e}; "
          f"D = translation {np.round(D[:3, 3] * 1e3, 4).tolist()} mm in the old right dcam_left frame, "
          f"rotation identity to {np.abs(D[:3, :3] - np.eye(3)).max():.1e}; "
          f"translation change {min(dt):.4f}..{max(dt):.4f} mm, rotation change max {max(dr):.1e}")
    if bad:
        print("UNEXPLAINED:\n  " + "\n  ".join(bad))
        return 1
    print("PASS: left identical; right = the eye swap (18 mm on the right only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
