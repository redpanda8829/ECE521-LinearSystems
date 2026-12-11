"""Tune the PID gains of the 5-DOF arm with recursive least squares (RLS).

1. Excite the arm around the home pose and record joint velocities and torques.
2. Identify the arm's inertia M and damping D from that data with RLS.
3. Turn M and D into PID gains by pole placement, one joint at a time.
4. Simulate a grid of pole choices and keep the best one.
5. Save the gains to pid_gains.xml.

Run in the roboArm conda env:   python pid_rls_tuning.py
"""

import argparse
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import pid_demo
from pid_demo import HERE, HOME, JOINTS, N, PID, TORQUE_LIMIT, build_model, parse_pose

# Moves in degrees (start, goal). Gains are chosen on TRAIN and checked on TEST.
TRAIN = [([0, 0, -17, -17, 0], [30, -20, -30, 0, 0]),
         ([0, 0, -17, -17, 0], [-45, -40, -60, 30, 45]),
         ([40, -50, -30, 20, -30], [-20, -20, -50, -10, 30])]
TEST = [([0, 0, -17, -17, 0], [60, -30, -40, 20, 0]),
        ([-30, -60, -30, 0, -45], [20, -20, -60, 45, 15]),
        ([50, -35, -70, 10, 60], [10, -60, -20, -20, 0])]
MOVE_TIME = 2.0     # s, time given to reach the goal
LOAD_TIME = 1.5     # s, then a load the controller does not know about is applied
LOAD_TORQUE = 0.2   # N m on every joint, roughly a 100 g payload at 20 cm

# Cost = tracking error + OVERSHOOT_WEIGHT * overshoot + effort weight * torque^2 (in deg s).
# The effort term plays the role of R in LQR: without it, the highest gains on the grid always win.
OVERSHOOT_WEIGHT = 0.1
EFFORT_WEIGHT = 2.0  # design choice: larger means gentler control

OMEGAS = np.array([15, 20, 25, 30, 35, 40, 50, 60, 80])    # fast pole speed, rad/s
RATIOS = np.array([0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6])  # integral pole speed / fast pole speed


# ------------------------------------------------------------------ 1-2. identification
class RLS:
    """Recursive least squares for y = Theta^T phi (Theta: parameters, phi: regressor)."""

    def __init__(self, n_inputs, n_outputs, forgetting=1.0):
        self.theta = np.zeros((n_inputs, n_outputs))
        self.P = 1e6 * np.eye(n_inputs)  # large: the initial guess is not trusted
        self.forgetting = forgetting

    def update(self, phi, y):
        Pphi = self.P @ phi
        gain = Pphi / (self.forgetting + phi @ Pphi)
        error = y - self.theta.T @ phi                          # prediction error
        self.theta += np.outer(gain, error)                     # correct the parameters
        self.P = (self.P - np.outer(gain, Pphi)) / self.forgetting
        self.P = (self.P + self.P.T) / 2                        # keep it symmetric
        return error


def identify(model, duration, seed=0):
    """Identify M and D around the home pose.

    With gravity compensated (tau = g(q) + w), the arm near rest obeys M dv/dt = w - D v.
    MuJoCo steps this as (M + hD) v[k+1] = M v[k] + h w[k], which is linear in the unknowns:

        v[k+1] = Phi v[k] + Gam w[k],   Gam = h (M + hD)^-1,   Phi = (M + hD)^-1 M

    RLS estimates [Phi Gam]; then M = h Gam^-1 Phi and D = Gam^-1 (I - Phi).
    """
    rng = np.random.default_rng(seed)
    data, h = mujoco.MjData(model), model.opt.timestep
    data.qpos[:N] = HOME
    mujoco.mj_forward(model, data)
    gravity = PID(model, 0, 0, 0).gravity
    rls = RLS(2 * N, N)
    kick, switch = np.zeros(N), np.zeros(N, dtype=int)
    for k in range(int(duration / h)):
        new = k >= switch  # random +/- torque on each joint, held for 10-80 ms
        kick = np.where(new, rng.choice([-0.5, 0.5], N), kick)
        switch = np.where(new, k + rng.integers(5, 41, N), switch)
        g = gravity(data.qpos)
        tau = np.clip(g + kick - 5.0 * (data.qpos[:N] - HOME), -TORQUE_LIMIT, TORQUE_LIMIT)  # weak pull to home
        v = data.qvel[:N].copy()
        data.ctrl[:N] = tau
        mujoco.mj_step(model, data)
        rls.update(np.concatenate([v, tau - g]), data.qvel[:N].copy())
    Phi, Gam = rls.theta[:N].T, rls.theta[N:].T
    Gam_inv = np.linalg.inv(Gam)
    return h * Gam_inv @ Phi, Gam_inv @ (np.eye(N) - Phi)


# ------------------------------------------------------------------ 3. pole placement
def place_poles(m, b, omega, ratio):
    """PID gains for every joint m q'' + b q' = u, with poles at -w, -w and -ratio*w.

    Match  m s^3 + (b + Kd) s^2 + Kp s + Ki  =  m (s + w)^2 (s + ratio*w).
    A slow joint pole would need Kd < 0 (cancelling natural damping), so w is raised until Kd >= 0.
    """
    w = np.maximum(omega, b / (m * (2 + ratio)))
    kp = m * w ** 2 * (1 + 2 * ratio)
    ki = m * w ** 3 * ratio
    kd = np.maximum(m * w * (2 + ratio) - b, 0.0)  # max() only removes round-off
    return kp, ki, kd


def closed_loop_poles(M, D, kp, ki, kd):
    """Poles of all joints together, including the coupling ignored by place_poles."""
    Z, I, Mi = np.zeros((N, N)), np.eye(N), np.linalg.inv(M)
    return np.linalg.eigvals(np.block([
        [Z, I, Z],
        [-Mi @ np.diag(kp), -Mi @ (D + np.diag(kd)), -Mi @ np.diag(ki)],
        [I, Z, Z]]))


# ------------------------------------------------------------------ 4. simulation score
def simulate(model, gains, q_start, q_goal, effort_weight):
    """Run one move, then apply the load. Returns cost and performance numbers."""
    h = model.opt.timestep
    data, pid = mujoco.MjData(model), PID(model, *gains)
    data.qpos[:N] = q_start
    mujoco.mj_forward(model, data)
    n_move, n = int(MOVE_TIME / h), int((MOVE_TIME + LOAD_TIME) / h)
    q, effort, hit = np.zeros((n, N)), 0.0, False
    for k in range(n):
        if k == n_move:
            data.qfrc_applied[:N] = -LOAD_TORQUE
        gravity = pid.gravity(data.qpos).copy()
        data.ctrl[:N] = pid(data, q_goal)
        effort += np.mean((data.ctrl[:N] - gravity) ** 2) * h  # torque beyond holding the arm up
        mujoco.mj_step(model, data)
        q[k] = data.qpos[:N]
        hit |= data.ncon > 0
    error = np.rad2deg(q - q_goal)
    direction = np.sign(q_goal - q_start)
    overshoot = np.maximum((direction * error[:n_move]).max(axis=0), 0)
    outside = np.abs(error[:n_move]).max(axis=1) > 1.0
    iae = np.abs(error).sum(axis=0).mean() * h  # integral of |error|, average over joints
    return dict(cost=iae + OVERSHOOT_WEIGHT * overshoot.mean() + effort_weight * effort, overshoot=overshoot.max(),
                settling=(np.flatnonzero(outside)[-1] + 1) * h if outside.any() else 0.0,
                load_error=np.abs(error[n_move:]).max(), hit=hit)


def score(model, gains, moves, effort_weight):
    """Average results over the moves (worst case for overshoot, settling and load error)."""
    runs = [simulate(model, gains, *move, effort_weight) for move in moves]
    out = {"cost": float(np.mean([r["cost"] for r in runs]))}
    out.update({key: float(max(r[key] for r in runs)) for key in ("overshoot", "settling", "load_error")})
    out["hit"] = any(r["hit"] for r in runs)
    return out


# ------------------------------------------------------------------ 5. output
def save_xml(path, gains, M, D, omega, ratio, result, effort_weight):
    root = ET.Element("pid_gains", method="RLS identification + pole placement + grid search")
    root.append(ET.Comment(" tau = g(q) + kp*e + ki*integral(e) - kd*qdot;  kp [Nm/rad], ki [Nm/(rad s)], kd [Nm s/rad] "))
    for j, name in enumerate(JOINTS):
        ET.SubElement(root, "joint", name=name, **{k: f"{g[j]:.6g}" for k, g in zip(("kp", "ki", "kd"), gains)})
    info = ET.SubElement(root, "identified_model")
    for j, name in enumerate(JOINTS):
        ET.SubElement(info, "joint", name=name, inertia=f"{M[j, j]:.6g}", damping=f"{D[j, j]:.6g}")
    ET.SubElement(root, "tuning", omega=f"{omega:g}", integral_ratio=f"{ratio:g}", cost=f"{result['cost']:.6g}",
                  effort_weight=f"{effort_weight:g}")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=os.path.join(HERE, "pid_gains.xml"), help="where to save the gains")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds of identification data")
    parser.add_argument("--effort", type=float, default=EFFORT_WEIGHT, help="torque penalty; larger = gentler gains")
    args = parser.parse_args()
    np.set_printoptions(precision=4, suppress=True)

    model = build_model()
    train, test = ([tuple(parse_pose(model, "Move", p, False) for p in move) for move in moves] for moves in (TRAIN, TEST))

    print(f"1. Identifying the arm with RLS ({args.duration:g} s of data)...")
    M, D = identify(model, args.duration)
    data, M_full = mujoco.MjData(model), np.zeros((model.nv, model.nv))
    data.qpos[:N] = HOME
    mujoco.mj_forward(model, data)
    mujoco.mj_fullM(model, M_full, data.qM)
    M_true, D_true = M_full[:N, :N], np.diag(model.dof_damping[:N])
    err = lambda a, b: 100 * np.linalg.norm(a - b) / np.linalg.norm(b)
    print("   inertia M (diagonal):", np.diag(M), "  MuJoCo:", np.diag(M_true))
    print("   damping D (diagonal):", np.diag(D), "  MuJoCo:", np.diag(D_true))
    print(f"   error of the full matrices: M {err(M, M_true):.2f}%, D {err(D, D_true):.2f}%")

    print(f"2. Searching {len(OMEGAS) * len(RATIOS)} pole choices in simulation...")
    m, b, best = np.diag(M), np.diag(D), None
    for omega in OMEGAS:
        for ratio in RATIOS:
            gains = place_poles(m, b, omega, ratio)
            if closed_loop_poles(M, D, *gains).real.max() >= 0:
                continue  # unstable
            result = score(model, gains, train, args.effort)
            if not result["hit"] and (best is None or result["cost"] < best[0]["cost"]):
                best = (result, gains, omega, ratio)
    if best is None:
        raise SystemExit("No stable, collision-free gains found.")
    result, gains, omega, ratio = best
    print(f"   best: fast poles {omega} rad/s, integral pole {ratio} x that")
    for value, grid, name in ((omega, OMEGAS, "fast pole"), (ratio, RATIOS, "integral pole ratio")):
        if value in (grid[0], grid[-1]):
            print(f"   note: the best {name} is at the edge of the search range")

    print(f"\n{'joint':<15}{'Kp':>9}{'Ki':>9}{'Kd':>9}")
    for j, name in enumerate(JOINTS):
        print(f"{name:<15}{gains[0][j]:>9.3f}{gains[1][j]:>9.3f}{gains[2][j]:>9.3f}")
    print("slowest closed-loop pole, all joints together:", f"{closed_loop_poles(M, D, *gains).real.max():.2f} 1/s")

    print("\n3. Comparison (cost: average; others: largest over all joints and moves)")
    print(f"{'':<24}{'cost':>8}{'overshoot':>12}{'settling':>11}{'load error':>13}")
    baseline = (pid_demo.KP, pid_demo.KI, pid_demo.KD)
    for label, moves in (("training", train), ("test", test)):
        for who, g in (("pid_demo gains", baseline), ("tuned", gains)):
            r = score(model, g, moves, args.effort)
            print(f"{label + ', ' + who:<24}{r['cost']:>8.3f}{r['overshoot']:>8.2f} deg{r['settling']:>9.2f} s"
                  f"{r['load_error']:>9.2f} deg" + ("  HIT TABLE" if r["hit"] else ""))

    save_xml(args.output, gains, M, D, omega, ratio, result, args.effort)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
