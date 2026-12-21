"""Step 4: side-by-side video.

Left:  the original clip, with the body landmarks MediaPipe found.
Right: the physics simulation. The solid body is the simulated one; the
       faint green "ghost" is the kinematic reference it is trying to copy.
       Where they differ, physics overruled the video (feet stay on the
       floor, the body keeps its balance, nothing moves faster than its
       muscles allow).

Usage:
  python render.py clip.mp4 out/pose.npz out/physics.npz out/side_by_side.mp4
"""
import argparse
import os
import platform

if platform.system() == "Linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless Linux; macOS uses its own default

import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32), (0, 11), (0, 12)]
ROT = {"90": cv2.ROTATE_90_CLOCKWISE, "180": cv2.ROTATE_180, "270": cv2.ROTATE_90_COUNTERCLOCKWISE}


def draw_skeleton(img, lm, vis):
    h, w = img.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y in lm[:, :2]]
    th = max(2, h // 240)
    for a, b in EDGES:
        if vis[a] > 0.3 and vis[b] > 0.3:
            col = (60, 200, 255) if (a % 2 == 1 and b % 2 == 1) else (255, 120, 60) if (a % 2 == 0 and b % 2 == 0 and a) else (230, 230, 230)
            cv2.line(img, pts[a], pts[b], col, th, cv2.LINE_AA)
    for k in range(11, 33):
        if vis[k] > 0.3:
            cv2.circle(img, pts[k], th + 1, (255, 255, 255), -1, cv2.LINE_AA)


def label(img, text, y=34, scale=0.8):
    cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def render(video, pose_path, physics_path, out, model_path, height=720, ghost=True):
    pose = np.load(pose_path)
    phys = np.load(physics_path)
    fps = float(pose["fps"])
    rot = ROT.get(str(pose["rotate"])) if "rotate" in pose else None
    sim_q, ref_q, dt = phys["qpos"], phys["ref_qpos"], float(phys["dt"])
    m = mujoco.MjModel.from_xml_path(model_path)
    d, dr = mujoco.MjData(m), mujoco.MjData(m)
    S = height
    r = mujoco.Renderer(m, S, S)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 4.4, 180, -3
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    cap = cv2.VideoCapture(video)
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    look = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= len(pose["found"]):
            break
        if rot is not None:
            frame = cv2.rotate(frame, rot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if pose["found"][i]:
            draw_skeleton(frame, pose["image"][i], pose["visibility"][i])
        h, w = frame.shape[:2]
        left = cv2.resize(frame, (int(round(w * S / h)) // 2 * 2, S), interpolation=cv2.INTER_AREA)
        label(left, "video + MediaPipe pose")

        k = min(int(round(i / fps / dt)), len(sim_q) - 1)
        d.qpos[:] = sim_q[k]
        dr.qpos[:] = ref_q[k]
        dr.qpos[:2] = d.qpos[:2]  # show the target pose where the body is, to compare shapes
        mujoco.mj_forward(m, d)
        mujoco.mj_forward(m, dr)
        target = np.array([d.qpos[0], d.qpos[1], 0.82])
        look = target if look is None else 0.92 * look + 0.08 * target
        cam.lookat[:] = look
        r.update_scene(d, cam)
        if ghost:
            n0 = r.scene.ngeom
            mujoco.mjv_addGeoms(m, dr, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, r.scene)
            for g in range(n0, r.scene.ngeom):
                r.scene.geoms[g].rgba[:] = [0.25, 0.85, 0.45, 0.28]
        right = r.render().copy()
        label(right, "MuJoCo physics copy (green = target)")
        label(right, f"t = {i / fps:4.1f} s", y=S - 18, scale=0.6)
        writer.append_data(np.concatenate([left, right], axis=1))
        i += 1
    writer.close()
    cap.release()
    print(f"wrote {out} ({i} frames)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("pose")
    ap.add_argument("physics")
    ap.add_argument("out")
    ap.add_argument("--model", default=os.path.join(HERE, "humanoid.xml"))
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-ghost", action="store_true")
    a = ap.parse_args()
    render(a.video, a.pose, a.physics, a.out, a.model, a.height, not a.no_ghost)
