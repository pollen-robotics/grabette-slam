"""Names shared by the ArUco fusion and the dataset builder.

Kept dependency-free on purpose: importing grabette_postprocess.aruco_cube runs
its package __init__, which needs cv2.aruco (opencv-contrib). The dataset
builder only needs these names, so it must not pull that in: a build without a
casquette has to work even where cv2.aruco is missing.
"""

# Per-frame origin of a fused pose (see aruco_cube.slam_fusion).
# Append only: the dataset stores the index of each label (pose_source).
SOURCES = ("slam", "slam_aligned", "cube_direct", "cube_head", "interp", "held",
           "unregistered", "slam_unanchored")

# Written by the fusion step: next to each arm's SLAM trajectory, and in the
# casquette dir.
FUSED_CSV = "camera_trajectory_fused.csv"
REPORT_JSON = "aruco_fusion_report.json"
