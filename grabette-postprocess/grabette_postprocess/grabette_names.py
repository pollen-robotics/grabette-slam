"""THE registry of Grabette model names (URDF links/joints) for this repo.

Same convention as the device repo's `packages/grabette/grabette/names.py`
(pollen-robotics/grabette, 2026-12-03 export): every link, frame and joint of
a handheld Grabette carries its side prefix, `r_` (right) or `l_` (left); the
root link is `r_grip` / `l_grip`. Code never spells a model name literally:
it asks this module (tests/test_grabette_names.py enforces it).

NOT model names, never prefixed: the depth-camera STREAM files and keys
(`dcam_left.mp4`, `dcam_left_timestamps.json`, metadata `dcam`, legacy
`oakd_*`), the dataset feature / action names (`proximal`, `distal`), the
vendored file names `grabette_{left,right}.urdf`.

`dcam_left` is the depth camera's OWN left eye with the axes of the saved
image, i.e. the eye that records the stream `dcam_left.mp4` (the SLAM frame).
On a right Grabette the camera is mounted upside down and its images rotated
180 deg in capture; the 2026-12-03 model places `r_dcam_left` on that eye
(before, the right model had dcam_left/dcam_right swapped, 18 mm apart).
Depth: dcam frames moved 4.790 mm back along the optical axis by hand
(2026-12-10 rig calibration, both hands; D1's 13.240 mm of 2026-12-07 was
8.45 mm too deep); re-apply with
grabette-policy `robots/openarm/openarm_gripette_model/dcam_depth.py` after an
Onshape re-export, or move into Onshape.
"""

SIDES = ("r", "l")
# 'left' / 'right' (default_urdf_path, metadata "hand") -> side prefix.
HAND_TO_SIDE = {"right": "r", "left": "l"}

_FRAMES = ("camera", "gripper_base", "gripper_center", "thumb_tip",
           "finger_tip", "dcam_left", "dcam_right", "aruco")
_JOINTS = ("proximal", "distal")
_LINKS = ("grip", "proximal_bend", "distal")  # root first


def side_of(hand: str) -> str:
    if hand not in HAND_TO_SIDE:
        raise ValueError(f"hand must be one of {tuple(HAND_TO_SIDE)}, got {hand!r}")
    return HAND_TO_SIDE[hand]


def _p(side: str, base: str) -> str:
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    return f"{side}_{base}"


def frame(side: str, base: str) -> str:
    """One frame by its functional name, e.g. frame("r", "aruco")."""
    if base not in _FRAMES:
        raise ValueError(f"unknown frame {base!r}; known: {_FRAMES}")
    return _p(side, base)


def frames(side: str) -> tuple[str, ...]:
    return tuple(_p(side, b) for b in _FRAMES)


def frame_joints(side: str) -> tuple[str, ...]:
    """URDF fixed joints attaching each frame: `<frame>_frame`."""
    return tuple(f"{f}_frame" for f in frames(side))


def joints(side: str) -> tuple[str, ...]:
    return tuple(_p(side, b) for b in _JOINTS)


def links(side: str) -> tuple[str, ...]:
    return tuple(_p(side, b) for b in _LINKS)


def root_link(side: str) -> str:
    return _p(side, "grip")


# Pre-prefix names (aruco-cube-frame / OAK-era exports). No runtime code needs
# them; listed so the guard test catches a leftover literal.
RETIRED_NAMES = (
    "grip_r", "grip_l", "proximal_bend_r", "proximal_bend_l", "distal_r", "distal_l",
    "oak_l", "oak_r", *(f"{b}_frame" for b in _FRAMES),
)
