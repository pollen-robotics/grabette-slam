"""Gate for the dcam depth move (#42 D1, corrected 2026-12-10): aruco_snapshot_after.json
(2026-12-03 export) vs aruco_snapshot_dcam_4p79.json (2026-12-10-dcam-depth export).
Exit 1 on any unexplained difference. (aruco_snapshot_d1.json is the record of D1,
2026-12-07-dcam-depth, 13.240 mm.)

Both eyes of both hands moved by Z = Trans(0, 0, -0.004790) in their own frame
(new = old . Z), nothing else. Hence, exactly:
  frames: dcam_left / dcam_right = old . Z, every other frame identical;
  T_dcam_left<-aruco(new) = Z^-1 . old (only z, +4.790 mm, in the eye frame);
  T_dcamL<-dcamR(new)     = Z^-1 . old . Z (the hand-to-hand pose of the eyes).

Usage: python tests/reference/aruco_depth_diff.py   (paths relative to this file)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TOL = 2e-12   # snapshots are rounded to 1e-12
DEPTH = 0.004790


def main() -> int:
    a = json.loads((HERE / "aruco_snapshot_after.json").read_text())
    b = json.loads((HERE / "aruco_snapshot_dcam_4p79.json").read_text())
    A = lambda x: np.asarray(x, float)  # noqa: E731
    Z = np.eye(4)
    Z[2, 3] = -DEPTH
    Zi = np.linalg.inv(Z)
    bad = []
    for hand in ("left", "right"):
        for f, T in a[hand]["frames_in_root"].items():
            want = A(T) @ Z if f.startswith("dcam_") else A(T)
            if np.abs(A(b[hand]["frames_in_root"][f]) - want).max() > TOL:
                bad.append(f"{hand} frame {f}")
        Ta, Tb = A(a[hand]["T_dcam_left_aruco"]), A(b[hand]["T_dcam_left_aruco"])
        if np.abs(Tb - Zi @ Ta).max() > TOL:
            bad.append(f"{hand} T_dcam_left<-aruco")
        print(f"{hand}: T_dcam_left<-aruco xyz {np.round(Ta[:3, 3], 6).tolist()} -> "
              f"{np.round(Tb[:3, 3], 6).tolist()}, rotation change {np.abs(Tb[:3, :3] - Ta[:3, :3]).max():.1e}")
    worst = 0.0
    for pa, pb in zip(a["bimanual"], b["bimanual"]):
        assert pa["T_C_cubeL"] == pb["T_C_cubeL"] and pa["T_C_cubeR"] == pb["T_C_cubeR"]
        worst = max(worst, np.abs(A(pb["T_dcamL_dcamR"]) - Zi @ A(pa["T_dcamL_dcamR"]) @ Z).max())
    if worst > 1e-9:
        bad.append(f"bimanual: new != Z^-1 old Z by {worst}")
    print(f"bimanual T_dcamL<-dcamR, 20 pairs: new == Z^-1 . old . Z to {worst:.1e}")
    if bad:
        print("UNEXPLAINED:\n  " + "\n  ".join(bad))
        return 1
    print(f"PASS: only the dcam eyes moved, by -{DEPTH * 1e3:.3f} mm along their own z")
    return 0


if __name__ == "__main__":
    sys.exit(main())
