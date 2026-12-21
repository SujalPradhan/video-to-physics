"""Run the whole pipeline on one video: pose -> reference -> physics -> side-by-side video.

Usage:
  python run.py my_move.mp4                 # results go to runs/my_move/
  python run.py my_move.mp4 --in-place      # ignore travel across the floor
  python run.py my_move.mp4 --rotate 90     # if the phone clip comes out sideways

Outputs in the run folder:
  side_by_side.mp4    video beside the physics copy
  physics_motion.csv  the physically valid motion, 30 frames a second
                      (pelvis position + rotation, then every joint angle in degrees)
  summary.json        how well it matched, and how long each step took
  pose.npz, reference.npz, physics.npz   intermediate data
"""
import argparse
import json
import os
import platform
import time

if platform.system() == "Linux":
    os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GLOG_minloglevel", "2")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import pose_from_video  # noqa: E402
import render  # noqa: E402
import retarget  # noqa: E402
import track  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "humanoid.xml")
POSE_MODEL = os.path.join(HERE, "models", "pose_landmarker_heavy.task")


def export_csv(m, sim_q, dt, path, fps=30.0):
    names = [m.joint(i).name for i in range(1, m.njnt)]
    idx = np.arange(0, len(sim_q), max(1, int(round(1 / (fps * dt)))))
    with open(path, "w") as f:
        f.write("time_s,pelvis_x,pelvis_y,pelvis_z,pelvis_qw,pelvis_qx,pelvis_qy,pelvis_qz," + ",".join(f"{n}_deg" for n in names) + "\n")
        for k in idx:
            q = sim_q[k]
            row = [k * dt, *q[:7], *np.degrees(q[7:])]
            f.write(",".join(f"{v:.5f}" for v in row) + "\n")


QUALITY = {"fast": (48, (1.0,)), "balanced": (64, (1.0, 0.5)), "best": (128, (1.0, 0.5))}


def run(video, outdir, in_place=False, rotate=None, max_seconds=20.0, quality="balanced", progress=None):
    def say(frac, msg):
        print(msg, flush=True)
        if progress:
            progress(frac, msg)
    os.makedirs(outdir, exist_ok=True)
    times = {}
    t0 = time.time()
    say(0.02, "1/4 Finding the body in every frame (MediaPipe)...")
    pose = pose_from_video.extract(video, POSE_MODEL, max_seconds, pose_from_video.ROTATIONS.get(rotate))
    if rotate:
        pose["rotate"] = rotate
    if pose["found"].sum() < 10:
        raise RuntimeError("Couldn't find a person in this video. Keep the whole body in frame, in good light.")
    np.savez(os.path.join(outdir, "pose.npz"), **pose)
    times["pose_s"] = time.time() - t0

    t1 = time.time()
    say(0.30, "2/4 Turning the landmarks into joint angles...")
    Q, fps, errs = retarget.retarget(pose, MODEL, track_travel=not in_place)
    np.savez(os.path.join(outdir, "reference.npz"), qpos=Q, fps=fps, ik_error=errs)
    times["retarget_s"] = time.time() - t1

    t2 = time.time()
    say(0.40, "3/4 Simulated body re-performing the move with physics...")
    m = mujoco.MjModel.from_xml_path(MODEL)
    samples, rounds = QUALITY[quality]
    tr = track.Tracker(m, Q, fps, samples=samples, rounds=rounds)
    total = len(tr.ref)

    def cb(k):
        if progress:
            progress(0.40 + 0.45 * k / total, f"3/4 Physics: {k * tr.dt:.1f} of {total * tr.dt:.1f} s")
    sim_q, costs = tr.run(log_every=0, callback=cb)
    met = track.metrics(m, sim_q, tr.ref[: len(sim_q)])
    np.savez(os.path.join(outdir, "physics.npz"), qpos=sim_q, ref_qpos=tr.ref[: len(sim_q)], dt=m.opt.timestep, costs=costs)
    export_csv(m, sim_q, m.opt.timestep, os.path.join(outdir, "physics_motion.csv"))
    times["physics_s"] = time.time() - t2

    t3 = time.time()
    say(0.86, "4/4 Rendering the side-by-side video...")
    out_video = os.path.join(outdir, "side_by_side.mp4")
    render.render(video, os.path.join(outdir, "pose.npz"), os.path.join(outdir, "physics.npz"), out_video, MODEL)
    times["render_s"] = time.time() - t3

    summary = dict(
        video=os.path.basename(video), frames=int(len(pose["found"])), fps=float(pose["fps"]),
        person_found_pct=round(100 * float(pose["found"].mean()), 1),
        seconds=round(len(pose["found"]) / float(pose["fps"]), 2),
        quality=quality, **met, **{k: round(v, 1) for k, v in times.items()}, total_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    say(1.0, "Done.")
    return out_video, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default=None)
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--rotate", choices=["90", "180", "270"], default=None)
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--quality", choices=list(QUALITY), default="balanced",
                    help="physics effort: best balances better on hard moves and takes about twice as long")
    a = ap.parse_args()
    out = a.out or os.path.join(HERE, "runs", os.path.splitext(os.path.basename(a.video))[0])
    video, summary = run(a.video, out, a.in_place, a.rotate, a.max_seconds, a.quality)
    print(json.dumps(summary, indent=2))
