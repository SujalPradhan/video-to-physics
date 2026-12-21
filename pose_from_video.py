"""Step 1: pull a 3D body pose out of every frame of a video.

Uses Google MediaPipe Pose Landmarker (runs on CPU, no GPU needed).
For each frame it stores 33 body landmarks twice:
  * world: metric 3D coordinates (metres), centred between the hips
  * image: normalised 2D image coordinates (used later for the body's
    travel across the floor, which the world landmarks do not contain)

Usage:
  python pose_from_video.py clip.mp4 out/pose.npz [--model models/pose_landmarker_heavy.task]
"""
import argparse
import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))


def extract(video_path, model_path, max_seconds=None, rotate=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    world, image, vis, found = [], [], [], []
    size = None
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_seconds and i / fps > max_seconds:
                break
            if rotate is not None:
                frame = cv2.rotate(frame, rotate)
            size = frame.shape[1], frame.shape[0]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                int(round(i * 1000.0 / fps)),
            )
            if res.pose_world_landmarks:
                w = res.pose_world_landmarks[0]
                n = res.pose_landmarks[0]
                world.append([[p.x, p.y, p.z] for p in w])
                image.append([[p.x, p.y, p.z] for p in n])
                vis.append([p.visibility for p in n])
                found.append(True)
            else:
                world.append(np.full((33, 3), np.nan))
                image.append(np.full((33, 3), np.nan))
                vis.append(np.zeros(33))
                found.append(False)
            i += 1
    cap.release()
    return dict(
        world=np.asarray(world, float),
        image=np.asarray(image, float),
        visibility=np.asarray(vis, float),
        found=np.asarray(found, bool),
        fps=float(fps),
        width=size[0] if size else 0,
        height=size[1] if size else 0,
    )


ROTATIONS = {"90": cv2.ROTATE_90_CLOCKWISE, "180": cv2.ROTATE_180, "270": cv2.ROTATE_90_COUNTERCLOCKWISE}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--model", default=os.path.join(HERE, "models", "pose_landmarker_heavy.task"))
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--rotate", choices=list(ROTATIONS), default=None,
                    help="rotate frames clockwise by this many degrees if the clip comes out sideways")
    a = ap.parse_args()
    data = extract(a.video, a.model, a.max_seconds, ROTATIONS.get(a.rotate))
    if a.rotate:
        data["rotate"] = a.rotate
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **data)
    n = len(data["found"])
    print(f"{n} frames at {data['fps']:.1f} fps, person found in {data['found'].sum()} ({100 * data['found'].mean():.0f}%)")
