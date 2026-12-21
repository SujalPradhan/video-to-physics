"""Make a self-made test clip: an animated mannequin doing a short routine.

This exists only because the build machine could not download stock footage.
The clip is plain pixels; the pipeline does not get to see the joint angles
used to animate it (they are saved separately, only to measure accuracy).
Swap in any real phone video and skip this step.

Usage:
  python make_test_clip.py samples/test_routine.mp4
"""
import os
import sys

import imageio.v2 as imageio
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 30

# Keyframes: (time in s, {joint: degrees}). Joints not listed are 0.
SQUAT = {"l_hip_y": -95, "r_hip_y": -95, "l_knee": 115, "r_knee": 115, "l_ankle_y": -22, "r_ankle_y": -22,
         "spine_y": 28, "l_shoulder_y": -85, "r_shoulder_y": -85}
JACK_OPEN = {"l_shoulder_x": 165, "r_shoulder_x": -165, "l_hip_x": 18, "r_hip_x": -18,
             "l_ankle_x": -18, "r_ankle_x": 18, "l_elbow": -15, "r_elbow": -15}
GUARD = {"l_shoulder_y": -40, "r_shoulder_y": -40, "l_elbow": -110, "r_elbow": -110,
         "l_shoulder_x": 10, "r_shoulder_x": -10, "l_knee": 15, "r_knee": 15, "l_hip_y": -12, "r_hip_y": -12,
         "l_ankle_y": -3, "r_ankle_y": -3}
KICK_CHAMBER = dict(GUARD, r_hip_y=-85, r_knee=110, r_ankle_y=20, spine_y=-8, l_knee=20, l_hip_y=-10)
KICK_OUT = dict(GUARD, r_hip_y=-80, r_knee=8, r_ankle_y=30, spine_y=-14, l_knee=18, l_hip_y=-8)
WAVE_UP = {"r_shoulder_x": -150, "r_elbow": -40, "l_shoulder_x": 20, "spine_x": 6}
WAVE_L = dict(WAVE_UP, r_shoulder_z=40)
WAVE_R = dict(WAVE_UP, r_shoulder_z=-30)

KEYS = [
    (0.0, {}), (0.8, {}),
    (1.8, SQUAT), (2.3, SQUAT), (3.2, {}),
    (3.8, JACK_OPEN), (4.4, {}), (5.0, JACK_OPEN), (5.6, {}),
    (6.2, GUARD), (6.8, KICK_CHAMBER), (7.15, KICK_OUT), (7.5, KICK_CHAMBER), (8.0, GUARD),
    (8.6, WAVE_UP), (8.9, WAVE_L), (9.2, WAVE_R), (9.5, WAVE_L), (9.8, WAVE_R), (10.3, {}), (10.8, {}),
]


def pose_at(m, t):
    names = [m.joint(i).name for i in range(1, m.njnt)]
    for (t0, a), (t1, b) in zip(KEYS[:-1], KEYS[1:]):
        if t0 <= t <= t1:
            s = (t - t0) / (t1 - t0)
            s = s * s * (3 - 2 * s)  # ease in/out
            return {n: (1 - s) * a.get(n, 0) + s * b.get(n, 0) for n in names}
    return {n: KEYS[-1][1].get(n, 0) for n in names}


def set_pose(m, d, pose):
    d.qpos[:] = 0
    d.qpos[3] = 1
    for n, deg in pose.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = np.radians(deg)
    d.qpos[2] = 1.0
    mujoco.mj_kinematics(m, d)
    low = min(d.site_xpos[m.site(s).id][2] for s in ("l_toe", "r_toe", "l_heel", "r_heel"))
    d.qpos[2] -= low
    # keep the feet planted: slide the body so the standing foot (or both) stays put
    feet = {f: d.site_xpos[[m.site(f + "_toe").id, m.site(f + "_heel").id]] for f in ("l", "r")}
    heights = {f: p[:, 2].max() for f, p in feet.items()}
    down = [f for f in feet if heights[f] < 0.03] or [min(heights, key=heights.get)]
    centre = np.mean([feet[f][:, :2].mean(0) - HOME[f] for f in down], axis=0)
    d.qpos[:2] -= centre
    mujoco.mj_forward(m, d)


HOME = {"l": np.array([0.05, 0.09]), "r": np.array([0.05, -0.09])}


def main(out):
    xml = open(os.path.join(HERE, "humanoid.xml")).read()
    # Give the "actor" its own look so it is easy to tell apart from the simulated body.
    xml = (xml.replace('name="shirt" rgba=".16 .42 .78 1"', 'name="shirt" rgba=".80 .22 .20 1"')
              .replace('name="pants" rgba=".2 .22 .28 1"', 'name="pants" rgba=".25 .30 .38 1"')
              .replace('rgb1=".86 .87 .89" rgb2=".78 .79 .82"', 'rgb1=".62 .52 .42" rgb2=".58 .48 .39"'))
    m = mujoco.MjModel.from_xml_string(xml.replace('<compiler angle="degree" autolimits="true"/>',
                                                   f'<compiler angle="degree" autolimits="true" meshdir="{HERE}"/>'))
    d = mujoco.MjData(m)
    W, H = 540, 720
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.88]
    cam.distance, cam.azimuth, cam.elevation = 3.9, 175, -4
    T = KEYS[-1][0]
    frames, truth = [], []
    for i in range(int(T * FPS)):
        set_pose(m, d, pose_at(m, i / FPS))
        truth.append(d.qpos.copy())
        r.update_scene(d, cam)
        frames.append(r.render())
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    imageio.mimwrite(out, frames, fps=FPS, codec="libx264", quality=8, macro_block_size=1)
    np.save(os.path.splitext(out)[0] + "_truth_qpos.npy", np.array(truth))
    print(f"wrote {out}: {len(frames)} frames")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "samples", "test_routine.mp4"))
