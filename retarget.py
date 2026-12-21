"""Step 2: turn the video landmarks into joint angles for the simulated body.

MediaPipe gives 33 points per frame on a person of unknown size. The
simulated body has its own bone lengths, so instead of copying point
positions we copy *bone directions* (thigh points this way, forearm that
way...) and lay the model's own bones along them. Inverse kinematics then
finds the joint angles that put the model's joints on those targets.

The result is a kinematic reference: a pose per frame with no physics yet.
It can float, slide its feet or lean in ways nobody could hold.
Step 3 (track.py) is what makes it physically real.

Usage:
  python retarget.py out/pose.npz out/reference.npz
"""
import argparse
import os

import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))

# MediaPipe landmark ids
NOSE, LSH, RSH, LEL, REL, LWR, RWR = 0, 11, 12, 13, 14, 15, 16
LHIP, RHIP, LKN, RKN, LAN, RAN, LHE, RHE, LTO, RTO = 23, 24, 25, 26, 27, 28, 29, 30, 31, 32

# Which model sites are tracked, and how much each one counts in IK.
SITES = ["pelvis", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
         "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_toe", "r_toe", "l_heel", "r_heel"]
WEIGHTS = {"pelvis": 3, "head": .5, "l_toe": .7, "r_toe": .7, "l_heel": .7, "r_heel": .7}

# MediaPipe world frame: x = image right, y = down, z = away from camera.
# Sim frame: x = forward (toward camera), y = body's left, z = up.
TO_SIM = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], float)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def fill_and_smooth(x, found, fps, seconds=0.2):
    """Interpolate frames where nobody was found, then smooth jitter."""
    T = len(x)
    idx = np.flatnonzero(found)
    if len(idx) < 2:
        raise SystemExit("Pose was found in fewer than 2 frames; try a clearer clip.")
    f = interp1d(idx, x[idx], axis=0, bounds_error=False, fill_value=(x[idx[0]], x[idx[-1]]))
    x = f(np.arange(T))
    win = max(5, int(round(fps * seconds)) | 1)
    if seconds > 0 and T > win:
        x = savgol_filter(x, win, 2, axis=0)
    return x


def model_lengths(m, d):
    mujoco.mj_resetData(m, d)
    mujoco.mj_kinematics(m, d)
    p = {s: d.site_xpos[m.site(s).id].copy() for s in SITES + ["chest"]}
    L = {
        "hip_half": np.linalg.norm(p["l_hip"] - p["r_hip"]) / 2,
        "sh_half": np.linalg.norm(p["l_shoulder"] - p["r_shoulder"]) / 2,
        "spine": np.linalg.norm((p["l_shoulder"] + p["r_shoulder"]) / 2 - p["pelvis"]),
        "thigh": np.linalg.norm(p["l_knee"] - p["l_hip"]),
        "shin": np.linalg.norm(p["l_ankle"] - p["l_knee"]),
        "upper": np.linalg.norm(p["l_elbow"] - p["l_shoulder"]),
        "fore": np.linalg.norm(p["l_wrist"] - p["l_elbow"]),
        "toe": np.linalg.norm(p["l_toe"] - p["l_ankle"]),
        "heel": np.linalg.norm(p["l_heel"] - p["l_ankle"]),
        "head": np.linalg.norm(p["head"] - (p["l_shoulder"] + p["r_shoulder"]) / 2),
    }
    return L


def targets_from_landmarks(w, L):
    """w: (33,3) landmarks in sim frame, hip-centred. Returns {site: target position}."""
    t = {}
    hip_mid = (w[LHIP] + w[RHIP]) / 2
    w = w - hip_mid
    across = unit(w[LHIP] - w[RHIP])
    t["pelvis"] = np.zeros(3)
    t["l_hip"], t["r_hip"] = L["hip_half"] * across, -L["hip_half"] * across
    for s, H, K, A, HE, TO in (("l", LHIP, LKN, LAN, LHE, LTO), ("r", RHIP, RKN, RAN, RHE, RTO)):
        t[f"{s}_knee"] = t[f"{s}_hip"] + L["thigh"] * unit(w[K] - w[H])
        t[f"{s}_ankle"] = t[f"{s}_knee"] + L["shin"] * unit(w[A] - w[K])
        t[f"{s}_toe"] = t[f"{s}_ankle"] + L["toe"] * unit(w[TO] - w[A])
        t[f"{s}_heel"] = t[f"{s}_ankle"] + L["heel"] * unit(w[HE] - w[A])
    sh_mid_w = (w[LSH] + w[RSH]) / 2
    sh_mid = L["spine"] * unit(sh_mid_w)
    sh_across = unit(w[LSH] - w[RSH])
    t["l_shoulder"], t["r_shoulder"] = sh_mid + L["sh_half"] * sh_across, sh_mid - L["sh_half"] * sh_across
    for s, S, E, W in (("l", LSH, LEL, LWR), ("r", RSH, REL, RWR)):
        t[f"{s}_elbow"] = t[f"{s}_shoulder"] + L["upper"] * unit(w[E] - w[S])
        t[f"{s}_wrist"] = t[f"{s}_elbow"] + L["fore"] * unit(w[W] - w[E])
    t["head"] = sh_mid + L["head"] * unit(w[NOSE] - sh_mid_w)
    return t


BONES = [  # (parent, child, model length key); -1 = hip centre, -2 = shoulder centre
    (-1, LHIP, "hip_half"), (-1, RHIP, "hip_half"),
    (LHIP, LKN, "thigh"), (LKN, LAN, "shin"), (LAN, LTO, "toe"), (LAN, LHE, "heel"),
    (RHIP, RKN, "thigh"), (RKN, RAN, "shin"), (RAN, RTO, "toe"), (RAN, RHE, "heel"),
    (-1, -2, "spine"), (-2, LSH, "sh_half"), (-2, RSH, "sh_half"),
    (LSH, LEL, "upper"), (LEL, LWR, "fore"), (RSH, REL, "upper"), (REL, RWR, "fore"),
    (-2, NOSE, "head"),
]


LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
            (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def fix_left_right(world, image, found):
    """Undo frames where the pose model mixed up the body's left and right.

    A mix-up looks like the body spinning 180 degrees for a few frames, which
    real people don't do at 30 fps. We pick, per frame, "as given" or
    "swapped" so the facing direction changes as little as possible (a 2-state
    Viterbi pass), with a mild preference for facing the phone.
    """
    def yaw(w):
        across = (w[:, LHIP] - w[:, RHIP]) + (w[:, LSH] - w[:, RSH])
        return np.arctan2(-across[:, 0], across[:, 1])  # facing = across rotated -90 deg about up
    y0 = yaw(world)
    y = np.stack([y0, y0 + np.pi])  # state 0 = as given, 1 = swapped
    def angdiff(a, b):
        return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    T = len(y0)
    prior = 0.4 * angdiff(y, 0.0) / np.pi + np.array([[0.0], [0.15]])
    cost = prior[:, 0].copy()
    back = np.zeros((T, 2), int)
    for t in range(1, T):
        trans = cost[:, None] + angdiff(y[:, t - 1][:, None], y[:, t][None, :]) * 2.0
        back[t] = trans.argmin(0)
        cost = trans.min(0) + (prior[:, t] if found[t] else 0)
    state = np.zeros(T, int)
    state[-1] = cost.argmin()
    for t in range(T - 1, 0, -1):
        state[t - 1] = back[t, state[t]]
    perm = np.arange(33)
    for a, b in LR_PAIRS:
        perm[a], perm[b] = b, a
    sw = state == 1
    world, image = world.copy(), image.copy()
    world[sw] = world[sw][:, perm]
    image[sw] = image[sw][:, perm]
    return world, image, int(sw.sum())


def lift_2d(image, world, L, W, H):
    """Rebuild 3D landmarks from the accurate 2D image points plus known bone lengths.

    MediaPipe's 2D points are much more precise than its depth guess. If we know
    how long a bone is, its depth follows from how short it looks on screen
    (a forearm pointed at the camera looks short). MediaPipe's own 3D guess is
    only used for the sign: toward or away from the camera.
    """
    T = len(image)
    def ext(a):  # add hip centre (-1) and shoulder centre (-2) as extra points
        hc = (a[:, LHIP] + a[:, RHIP]) / 2
        sc = (a[:, LSH] + a[:, RSH]) / 2
        return np.concatenate([a, sc[:, None], hc[:, None]], axis=1)  # index -2, -1
    px = ext(image[:, :, :2] * [W, H])
    wd = ext(world)
    # metres per pixel: the torso is rarely pointed at the camera, so the frames
    # where it looks longest give the scale (rolling, so walking toward the camera works).
    torso_px = np.linalg.norm(px[:, -2] - px[:, -1], axis=1) / L["spine"]
    width_px = np.linalg.norm(px[:, LSH] - px[:, RSH], axis=1) / (2 * L["sh_half"])
    ref = torso_px
    k = max(1, T // 8)
    scale = np.array([1.0 / max(np.percentile(ref[max(0, i - k):i + k + 1], 85), 1e-6) for i in range(T)])
    out = np.zeros_like(wd)
    for p, c, key in BONES:
        if key in ("hip_half", "sh_half"):
            # Across-the-body bones: landmark spacing differs a lot from person to
            # person, so length-based depth is unreliable. Use MediaPipe's 3D direction.
            out[:, c] = out[:, p] + L[key] * unit(wd[:, c] - wd[:, p])
            continue
        d2 = (px[:, c] - px[:, p]) * scale[:, None]           # metres, image plane
        y, z = d2[:, 0], -d2[:, 1]                             # image right -> +y, image down -> -z
        Lb = L[key]
        n = np.sqrt(y ** 2 + z ** 2)
        shrink = np.minimum(1.0, Lb / np.maximum(n, 1e-9))     # longer than the bone? clip to it
        y, z = y * shrink, z * shrink
        depth = np.sqrt(np.maximum(Lb ** 2 - y ** 2 - z ** 2, 0))
        sign = np.sign(wd[:, c, 0] - wd[:, p, 0] + 1e-9)
        out[:, c] = out[:, p] + np.stack([sign * depth, y, z], axis=1)
    return out[:, :33]


def root_orientation(w):
    """Pelvis orientation from the hip and shoulder lines (avoids IK flipping the body around)."""
    hc = (w[LHIP] + w[RHIP]) / 2
    sc = (w[LSH] + w[RSH]) / 2
    up = unit(sc - hc)
    across = unit(w[LHIP] - w[RHIP]) + unit(w[LSH] - w[RSH])
    across = unit(across - up * (across @ up))
    fwd = np.cross(across, up)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([fwd, across, up], axis=1).ravel())
    return q


class IK:
    def __init__(self, m):
        self.m, self.d = m, mujoco.MjData(m)
        self.sid = [m.site(s).id for s in SITES]
        self.w = np.array([WEIGHTS.get(s, 1.0) for s in SITES])
        self.lo = m.jnt_range[1:, 0]
        self.hi = m.jnt_range[1:, 1]
        self.jac = np.zeros((3, m.nv))

    def solve(self, q, targets, iters=20, lam=1e-2, reg=2e-3, extra=None):
        m, d = self.m, self.d
        q = q.copy()
        q[:3] = 0  # root position fixed at the hip centre; orientation is free
        for _ in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            J, e = [], []
            for k, s in enumerate(self.sid):
                mujoco.mj_jacSite(m, d, self.jac, None, s)
                J.append(self.w[k] * self.jac)
                e.append(self.w[k] * (targets[k] - d.site_xpos[s]))
            if extra is not None:
                Je, ee = extra(m, d)
                J.append(Je)
                e.append(ee)
            J = np.vstack(J)[:, 3:]  # drop root translation
            e = np.concatenate(e)
            # Gentle pull of the joints toward the neutral pose resolves twists
            # that points alone cannot pin down (e.g. a straight arm's roll).
            nj = m.nv - 6
            R = np.zeros((nj, m.nv - 3))
            R[:, 3:] = np.eye(nj)
            A = J.T @ J + lam * np.eye(m.nv - 3) + reg * R.T @ R
            b = J.T @ e - reg * R.T @ (q[7:])
            dq = np.zeros(m.nv)
            dq[3:] = np.linalg.solve(A, b)
            mujoco.mj_integratePos(m, q, dq, 1.0)
            q[7:] = np.clip(q[7:], self.lo, self.hi)
            q[:3] = 0
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        err = np.linalg.norm(np.array(targets) - d.site_xpos[self.sid], axis=1).mean()
        return q, err


def lowest_foot(m, d, q):
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    return min(d.site_xpos[m.site(s).id][2] for s in ("l_toe", "r_toe", "l_heel", "r_heel")) - 0.0


def retarget(pose, model_path, track_travel=True, lift=True):
    m = mujoco.MjModel.from_xml_path(model_path)
    d = mujoco.MjData(m)
    L = model_lengths(m, d)
    fps = float(pose["fps"])
    found = pose["found"]
    n = len(found)
    world = fill_and_smooth(pose["world"].reshape(n, -1), found, fps, 0).reshape(-1, 33, 3) @ TO_SIM.T
    image = fill_and_smooth(pose["image"].reshape(n, -1), found, fps, 0).reshape(-1, 33, 3)
    # fix left/right mix-ups before smoothing, so the two sides never get blended
    world, image, n_swapped = fix_left_right(world, image, found)
    if n_swapped:
        print(f"fixed a left/right mix-up in {n_swapped} frames")
    ones = np.ones(n, bool)
    world = fill_and_smooth(world.reshape(n, -1), ones, fps).reshape(-1, 33, 3)
    image = fill_and_smooth(image.reshape(n, -1), ones, fps, 0.3).reshape(-1, 33, 3)
    T = len(world)
    W, H = float(pose["width"]), float(pose["height"])
    if lift:
        world = lift_2d(image, world, L, W, H)

    ik = IK(m)
    q = np.zeros(m.nq)
    q[3] = 1
    Q, errs = [], []
    for i in range(T):
        tg = targets_from_landmarks(world[i], L)
        q[3:7] = root_orientation(world[i])
        q, err = ik.solve(q, [tg[s] for s in SITES], iters=150 if i == 0 else 25)
        Q.append(q.copy())
        errs.append(err)
    Q = np.array(Q)

    # Second pass with two physical hints: a foot on the floor lies flat on it,
    # and while standing, the body's centre of mass sits over the feet.
    z0 = np.array([-lowest_foot(m, d, Q[i]) for i in range(T)])
    feet_ids = {"l": [m.site("l_toe").id, m.site("l_heel").id], "r": [m.site("r_toe").id, m.site("r_heel").id]}
    jac = np.zeros((3, m.nv))
    for i in range(T):
        d.qpos[:] = Q[i]
        mujoco.mj_kinematics(m, d)
        stance = [f for f, ids in feet_ids.items() if d.site_xpos[ids, 2].min() + z0[i] < 0.04]
        if not stance:
            continue
        floor = -z0[i]
        def extra(m, d, stance=stance, floor=floor):
            Js, es = [], []
            for f in stance:
                for sid in feet_ids[f]:
                    mujoco.mj_jacSite(m, d, jac, None, sid)
                    Js.append(3.0 * jac[2:3].copy())
                    es.append(3.0 * np.array([floor - d.site_xpos[sid, 2]]))
            sup = np.mean([d.site_xpos[feet_ids[f]].mean(0)[:2] for f in stance], axis=0)
            jc = np.zeros((3, m.nv))
            mujoco.mj_jacSubtreeCom(m, d, jc, 1)
            Js.append(1.5 * jc[:2])
            es.append(1.5 * (sup - d.subtree_com[1, :2]))
            return np.vstack(Js), np.concatenate(es)
        tg = targets_from_landmarks(world[i], L)
        Q[i], errs[i] = ik.solve(Q[i], [tg[s] for s in SITES], iters=15, extra=extra)

    # Smooth the body's overall heading: frame-to-frame wobble here is depth noise, not motion.
    quats = Q[:, 3:7].copy()
    for i in range(1, T):
        if quats[i] @ quats[i - 1] < 0:
            quats[i] = -quats[i]
    win = max(5, int(round(fps * 0.2)) | 1)
    if T > win:
        quats = savgol_filter(quats, win, 2, axis=0)
    Q[:, 3:7] = quats / np.linalg.norm(quats, axis=1, keepdims=True)

    # Root height: keep the lowest foot point on the floor...
    z_contact = np.array([-lowest_foot(m, d, Q[i]) for i in range(T)])
    # ...and use the hips' travel in the image for sideways motion and jumps.
    hip_px = (image[:, LHIP, :2] + image[:, RHIP, :2]) / 2 * [W, H]
    sh_px = (image[:, LSH, :2] + image[:, RSH, :2]) / 2 * [W, H]
    torso_px = np.linalg.norm(sh_px - hip_px, axis=1)
    torso_m = np.linalg.norm((world[:, LSH] + world[:, RSH]) / 2 - (world[:, LHIP] + world[:, RHIP]) / 2, axis=1)
    mpp = np.median(torso_m / np.maximum(torso_px, 1))  # metres per pixel
    if track_travel:
        y = (hip_px[:, 0] - hip_px[0, 0]) * mpp  # image right = body's left = +y
        z_img = z_contact[0] + (hip_px[0, 1] - hip_px[:, 1]) * mpp
        airborne = z_img - z_contact > 0.06
        z = np.where(airborne, z_img, z_contact)
    else:
        y = np.zeros(T)
        z = z_contact
    win = max(5, int(round(fps * 0.15)) | 1)
    if T > win:
        z = savgol_filter(z, win, 2)
    Q[:, 2] = np.maximum(z, z_contact - 0.01)
    Q[:, :2] = plant_feet(m, d, Q, y if track_travel else np.zeros(T), fps)
    return Q, fps, np.array(errs)


def plant_feet(m, d, Q, y_img, fps):
    """Move the body across the floor so that a foot on the ground stays put.

    Single-camera pose has no reliable sense of where the body is in the room,
    and depth noise makes feet skate. Here, whichever foot is on the floor is
    treated as an anchor and the pelvis is moved to keep it still. While both
    feet are in the air (a jump), the sideways travel seen in the image is used.
    """
    T = len(Q)
    feet = {"l": [m.site("l_toe").id, m.site("l_heel").id], "r": [m.site("r_toe").id, m.site("r_heel").id]}
    rel, low = {f: [] for f in feet}, {f: [] for f in feet}
    for q in Q:
        qq = q.copy()
        qq[:2] = 0
        d.qpos[:] = qq
        mujoco.mj_kinematics(m, d)
        for f, ids in feet.items():
            rel[f].append(d.site_xpos[ids, :2].mean(0))
            low[f].append(d.site_xpos[ids, 2].min())
    rel = {f: np.array(v) for f, v in rel.items()}
    low = {f: np.array(v) for f, v in low.items()}
    root = np.zeros((T, 2))
    dy_img = np.diff(y_img, prepend=y_img[0])
    for t in range(1, T):
        moves = []
        for f in feet:
            if low[f][t] < 0.035 and low[f][t - 1] < 0.035:   # this foot is on the floor
                w = 1.0 / (0.005 + low[f][t])
                moves.append((w, -(rel[f][t] - rel[f][t - 1])))
        if moves:
            wsum = sum(w for w, _ in moves)
            step = sum(w * v for w, v in moves) / wsum
        else:
            step = np.array([0.0, dy_img[t]])
        root[t] = root[t - 1] + step
    win = max(5, int(round(fps * 0.2)) | 1)
    if T > win:
        root = savgol_filter(root, win, 2, axis=0)
    return root


def site_positions(m, Q):
    d = mujoco.MjData(m)
    out = []
    for q in Q:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        out.append(d.site_xpos[[m.site(s).id for s in SITES]].copy())
    return np.array(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pose")
    ap.add_argument("out")
    ap.add_argument("--model", default=os.path.join(HERE, "humanoid.xml"))
    ap.add_argument("--no-travel", action="store_true", help="keep the body in place (ignore travel across the frame)")
    ap.add_argument("--no-lift", action="store_true", help="use MediaPipe's own 3D guess instead of 2D + bone lengths")
    ap.add_argument("--truth", default=None, help="ground-truth qpos .npy (only for the self-made test clip)")
    a = ap.parse_args()
    pose = dict(np.load(a.pose))
    Q, fps, errs = retarget(pose, a.model, not a.no_travel, not a.no_lift)
    np.savez(a.out, qpos=Q, fps=fps, ik_error=errs)
    print(f"retargeted {len(Q)} frames, mean IK fit error {100 * errs.mean():.1f} cm")
    if a.truth:
        m = mujoco.MjModel.from_xml_path(a.model)
        truth = np.load(a.truth)[: len(Q)]
        P, G = site_positions(m, Q), site_positions(m, truth)
        # compare body shape with both pelvises aligned (travel is judged separately)
        e = np.linalg.norm((P - P[:, :1]) - (G - G[:, :1]), axis=2)
        print(f"vs ground truth: mean joint error {100 * e.mean():.1f} cm, pelvis height error "
              f"{100 * np.abs(P[:, 0, 2] - G[:, 0, 2]).mean():.1f} cm")
