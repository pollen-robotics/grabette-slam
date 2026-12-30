#!/usr/bin/env python3
"""Generate a LeRobot v3 dataset from processed episode directories."""

import click
from pathlib import Path

from grabette_postprocess.dataset import build_dataset
from grabette_postprocess.episode_manager import (find_processed_episodes,
                                                  find_trajectory_csv)
from grabette_postprocess.checks.trajectory import check_trajectory
from grabette_postprocess.checks.tags import episode_tags


@click.command()
@click.option("-i", "--input_dir", required=True, type=click.Path(exists=True),
              help="Parent directory containing episode subdirectories")
@click.option("--repo_id", required=True,
              help="Dataset identifier (e.g. '<user>/<dataset>')")
@click.option("--task", required=True,
              help="Task description (e.g. 'cup manipulation')")
@click.option("--fps", type=float, default=None,
              help="Video frame rate (default: 30fps)")
@click.option("--image_height", type=int, default=720)
@click.option("--image_width", type=int, default=960)
@click.option("--root", type=click.Path(), default=None,
              help="Local storage path (default: HF cache)")
@click.option("--depth/--no-depth", default=True, show_default=True,
              help="Include the depth map (observation.images.dcam_depth, 12-bit "
                   "log-quantized HEVC; see dataset.DEPTH_QUANTIZATION)")
@click.option("--trim_idle_start", is_flag=True,
              help="Drop each episode's idle lead-in, up to the first motion "
                   "(5 mm, 3 deg, 0.05 rad, keeping 3 frames before onset)")
@click.option("--idle_pos_m", type=float, default=0.005, show_default=True,
              help="Idle-start onset: Euclidean translation of the gripper "
                   "pose from the first tracked pose (m)")
@click.option("--idle_rot_deg", type=float, default=3.0, show_default=True,
              help="Idle-start onset: rotation angle from the first tracked "
                   "orientation (deg)")
@click.option("--idle_grip_rad", type=float, default=0.05, show_default=True,
              help="Idle-start onset: largest change of either finger joint "
                   "(proximal or distal) from the first tracked angles (rad)")
@click.option("--idle_margin_frames", type=int, default=3, show_default=True,
              help="Idle-start trim: still frames kept immediately before "
                   "motion onset, so the onset stays in the episode")
def main(input_dir, repo_id, task, fps, image_height, image_width, root, depth,
         trim_idle_start, idle_pos_m, idle_rot_deg, idle_grip_rad,
         idle_margin_frames):
    input_dir = Path(input_dir).expanduser().absolute()

    # Episode dirs that already carry a trajectory CSV (SLAM has run) and the
    # Arducam video build_dataset needs.
    episode_dirs = [ep for ep in find_processed_episodes(input_dir)
                    if (ep / "raw_video.mp4").is_file()]
    print(f"Found {len(episode_dirs)} episodes with trajectories")

    if not episode_dirs:
        raise click.ClickException(f"No processed episodes found under {input_dir}")

    # CLI keeps every episode (no WARN drop); per-episode tags flag quality issues.
    tags_by_recording = {}
    for ep in episode_dirs:
        traj = find_trajectory_csv(ep)
        report = check_trajectory(traj, ep / "slam_metadata.json") if traj else None
        tags = episode_tags(ep, report)
        tags_by_recording[ep.name] = tags
        if tags:
            print(f"  {ep.name}: {', '.join(tags)}")

    build_dataset(
        repo_id=repo_id,
        episode_dirs=episode_dirs,
        task=task,
        fps=fps,
        image_size=(image_height, image_width),
        root=Path(root) if root else None,
        tags_by_recording=tags_by_recording,
        with_depth=depth,
        trim_idle_start=trim_idle_start,
        idle_pos_m=idle_pos_m,
        idle_rot_deg=idle_rot_deg,
        idle_grip_rad=idle_grip_rad,
        idle_margin_frames=idle_margin_frames,
    )


if __name__ == "__main__":
    main()
