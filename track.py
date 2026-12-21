"""Step 3: make a physically simulated body re-perform the reference motion.

The body is a 72 kg MuJoCo humanoid. Its pelvis is free-floating and NOT
driven: there is no invisible hand holding it up. Every joint has a servo with
a human-scale torque limit, and the only thing pushing the body around is
gravity and the floor under its feet.

Copying the joint angles alone would make it fall over within a second.
So a small planner (predictive sampling MPC, in the style of DeepMind's
MuJoCo MPC) runs every 20 ms: it tries ~64 slightly different tweaks of
the joint targets for the next 0.3 s in parallel copies of the physics, keeps
the one whose simulated future best matches the reference while staying
upright, applies its first step, and repeats. That is how the body "figures
out" how to keep its balance while copying the move.

Usage:
  python track.py out/reference.npz out/physics.npz [--samples 64]
"""
import argparse
import os
import time

import mujoco
import numpy as np
from mujoco import rollout

HERE = os.path.dirname(os.path.abspath(__file__))

N_SITES = 19          # framepos sensors at the top of the model's sensor list
SITE_W = np.array([8, 3, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3], float)  # pelvis, chest, head, ...


def resample_reference(m, ref_q, fps, dt):
    """Reference at the simulator's time step (hinges linear, root rotation slerp)."""
    T = len(ref_q)
    t_src = np.arange(T) / fps
    t = np.arange(0, t_src[-1], dt)
    out = np.zeros((len(t), m.nq))
    idx = np.clip(np.searchsorted(t_src, t, side="right") - 1, 0, T - 2)
    a = ((t - t_src[idx]) * fps)[:, None]
    out[:] = (1 - a) * ref_q[idx] + a * ref_q[idx + 1]
    for i, (k, s) in enumerate(zip(idx, a[:, 0])):
        q0, q1 = ref_q[k, 3:7], ref_q[k + 1, 3:7]
        if q0 @ q1 < 0:
            q1 = -q1
        q = (1 - s) * q0 + s * q1
        out[i, 3:7] = q / np.linalg.norm(q)
    return out


def reference_sensors(m, ref_q):
    d = mujoco.MjData(m)
    out = np.zeros((len(ref_q), m.nsensordata))
    for i, q in enumerate(ref_q):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        out[i] = d.sensordata
    return out


class Tracker:
    def __init__(self, m, ref_q, fps, samples=64, horizon=0.5, replan=0.02, lead=0.0, seed=0, threads=None, rounds=(1.0, 0.5)):
        self.m = m
        self.dt = m.opt.timestep
        self.ref = resample_reference(m, ref_q, fps, self.dt)
        self.sens = reference_sensors(m, self.ref)
        self.H = int(round(horizon / self.dt))
        self.every = max(1, int(round(replan / self.dt)))
        self.lead = int(round(lead / self.dt))
        self.N = samples
        self.rounds = rounds
        self.rng = np.random.default_rng(seed)
        self.act_q = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        jr = m.jnt_range[m.actuator_trnid[:, 0]]
        self.lo, self.hi = jr[:, 0], jr[:, 1]
        names = [m.actuator(i).name for i in range(m.nu)]
        self.sigma = np.array([0.04 if ("shoulder" in n or "elbow" in n) else 0.07 for n in names])
        self.knots = np.linspace(0, self.H - 1, 3)
        self.best = np.zeros((3, m.nu))
        nthread = threads or os.cpu_count() or 4
        self.datas = [mujoco.MjData(m) for _ in range(nthread)]
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS

    def nominal(self, k0, H):
        idx = np.clip(np.arange(k0, k0 + H) + self.lead, 0, len(self.ref) - 1)
        return self.ref[idx][:, self.act_q]

    def controls(self, k0, residual_knots):
        nom = self.nominal(k0, self.H)                      # (H, nu)
        t = np.arange(self.H)
        res = np.stack([np.stack([np.interp(t, self.knots, rk[:, j]) for j in range(self.m.nu)], 1)
                        for rk in residual_knots])           # (N, H, nu)
        return np.clip(nom[None] + res, self.lo, self.hi)

    def cost(self, sensordata, k0):
        idx = np.clip(np.arange(k0 + 1, k0 + 1 + self.H), 0, len(self.sens) - 1)
        ref = self.sens[idx]
        S = N_SITES * 3
        p = sensordata[:, :, :S].reshape(self.N, self.H, N_SITES, 3)
        r = ref[:, :S].reshape(self.H, N_SITES, 3)
        # body shape: every tracked point relative to the pelvis
        shape = (np.sum(((p - p[:, :, :1]) - (r - r[:, :1])[None]) ** 2, -1) * SITE_W).sum(-1)
        # where the body is: height matters a lot, drifting across the floor only a little
        height = 30.0 * (p[:, :, 0, 2] - r[None, :, 0, 2]) ** 2
        drift = 8.0 * np.sum((p[:, :, 0, :2] - r[None, :, 0, :2]) ** 2, -1)
        feet = 15.0 * ((p[:, :, 15:19, 2] - r[None, :, 15:19, 2]) ** 2).sum(-1)
        up = sensordata[:, :, S + 3:S + 6]
        upright = 6.0 * (1 - np.sum(up * ref[None, :, S + 3:S + 6], -1))
        fwd = sensordata[:, :, S + 6:S + 9]
        upright += 3.0 * (1 - np.sum(fwd * ref[None, :, S + 6:S + 9], -1))   # facing the same way
        fallen = 50.0 * (sensordata[:, :, 2] < ref[None, :, 2] - 0.25)   # pelvis far below where it should be
        w = np.linspace(1, 2, self.H)                        # care a bit more about the end
        return ((shape + height + drift + feet + upright + fallen) * w).sum(-1)

    def plan(self, d, k0):
        state = np.zeros(mujoco.mj_stateSize(self.m, self.spec))
        mujoco.mj_getState(self.m, d, state, self.spec)
        init = state[None].repeat(self.N, 0)
        # warm start: previous best, shifted forward in time
        shift = self.every / (self.H - 1) * (len(self.knots) - 1)
        prev = np.stack([np.interp(np.arange(3) + shift, np.arange(3), self.best[:, j]) for j in range(self.m.nu)], 1)
        center, best, best_c, best_u = prev, None, np.inf, None
        for rnd, scale in enumerate(self.rounds):
            cand = np.repeat(center[None], self.N, 0)
            cand[1:] += self.rng.normal(size=(self.N - 1, 3, self.m.nu)) * self.sigma * scale
            cand[2] = 0  # always also try "no correction"
            if best is not None:
                cand[3] = best
            ctrl = self.controls(k0, cand)
            _, sens = rollout.rollout(self.m, self.datas, init, ctrl, persistent_pool=True)
            c = self.cost(sens, k0)
            b = int(np.argmin(c))
            if c[b] < best_c:
                best, best_c, best_u = cand[b].copy(), c[b], ctrl[b]
            elite = np.argsort(c)[: max(2, self.N // 10)]
            center = cand[elite].mean(0)  # next round searches around the best few (cross-entropy style)
        self.best = best
        return best_u, best_c

    def run(self, log_every=1.0, callback=None):
        m = self.m
        d = mujoco.MjData(m)
        d.qpos[:] = self.ref[0]
        d.qpos[2] += 0.002
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        K = len(self.ref)
        qpos, costs = [d.qpos.copy()], []
        t0 = time.time()
        k = 0
        while k < K - 1:
            u, c = self.plan(d, k)
            costs.append(c / self.H)
            for j in range(min(self.every, K - 1 - k)):
                d.ctrl[:] = u[j]
                mujoco.mj_step(m, d)
                qpos.append(d.qpos.copy())
                k += 1
            if callback and k % 50 < self.every:
                callback(k)
            if log_every and k % int(log_every / self.dt) < self.every:
                print(f"  t={k * self.dt:5.2f}s  pelvis height {d.qpos[2]:.2f} m  cost {costs[-1]:.3f}  "
                      f"({time.time() - t0:.0f}s elapsed)", flush=True)
        return np.array(qpos), np.array(costs)


def metrics(m, sim_q, ref_q):
    """How closely the physics copy follows the reference."""
    d = mujoco.MjData(m)
    sid = [m.site(s).id for s in ("pelvis", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist",
                                  "r_wrist", "l_knee", "r_knee", "l_ankle", "r_ankle")]
    def sites(Q):
        out = []
        for q in Q:
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            out.append(d.site_xpos[sid].copy())
        return np.array(out)
    P, R = sites(sim_q), sites(ref_q)
    pose = np.linalg.norm((P - P[:, :1]) - (R - R[:, :1]), axis=2).mean()
    drift = np.linalg.norm(P[:, 0, :2] - R[:, 0, :2], axis=1)
    return dict(pose_error_cm=round(100 * float(pose), 1),
                height_error_cm=round(100 * float(np.abs(P[:, 0, 2] - R[:, 0, 2]).mean()), 1),
                floor_drift_cm=round(100 * float(drift.mean()), 1),
                fell=bool((sim_q[:, 2] < ref_q[:, 2] - 0.3).any()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("out")
    ap.add_argument("--model", default=os.path.join(HERE, "humanoid.xml"))
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--horizon", type=float, default=0.5)
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(a.model)
    ref = np.load(a.reference)
    tr = Tracker(m, ref["qpos"], float(ref["fps"]), samples=a.samples, horizon=a.horizon)
    t0 = time.time()
    sim_q, costs = tr.run()
    met = metrics(m, sim_q, tr.ref[: len(sim_q)])
    np.savez(a.out, qpos=sim_q, ref_qpos=tr.ref[: len(sim_q)], dt=m.opt.timestep, costs=costs, **met)
    print(f"done in {time.time() - t0:.0f}s: {met}")
