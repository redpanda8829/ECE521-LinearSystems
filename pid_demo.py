"""PID position control of the 5-DOF arm in MuJoCo.

Moves the arm from a start pose to a goal pose with one PID per joint plus gravity compensation:

    tau = g(q) + Kp e + Ki * integral(e) - Kd qdot,     e = q_goal - q

The gains are placeholders, NOT tuned. Run in the roboArm conda env:

    python pid_demo.py                                              # asks for both poses
    python pid_demo.py --start 0 0 -17 -17 0 --goal 60 -30 -40 20 0  # joint angles [deg]
    python pid_demo.py --xyz --start 0.2 -0.15 0.55 --goal 0.1 0.0 0.6  # gripper position [m], world frame
    python pid_demo.py ... --kp 40 --ki 10 --kd 1                    # try other gains

Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll.
In the viewer, press R to replay. Close the window to quit.
"""

import argparse
import os
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "sim-engine", "assets", "so101_scene.xml")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
N = len(JOINTS)
HOME = np.array([0.0, 0.0, -0.3, -0.3, 0.0])  # rad, the pose the model was linearized at

KP, KI, KD = 20.0, 5.0, 0.05  # placeholder gains, same for every joint
TORQUE_LIMIT = 3.35          # N m, STS3215 servo limit from the official SO-101 model
HOLD_TIME = 1.0              # s, hold the start pose before stepping the reference to the goal


def build_model():
    """Load the simulator scene with torque motors on the arm and no loose objects."""
    root = ET.parse(SCENE).getroot()
    world = root.find("worldbody")
    for name in ("box", "bowl"):
        world.remove(world.find(f"body[@name='{name}']"))

    # The arm can hit the table and floor, but ignores its own (overlapping) links.
    base = world.find("body[@name='base_link']")
    for geom in base.iter("geom"):
        geom.set("contype", "2")
        geom.set("conaffinity", "1")
    base.find("geom").attrib.update(contype="0", conaffinity="0")  # base is bolted to the table

    actuators = root.find("actuator")
    for act in list(actuators):
        if act.get("joint") in JOINTS:  # position servo -> torque motor (fingers keep their servos)
            actuators.remove(act)
    for i, name in enumerate(JOINTS):
        actuators.insert(i, ET.Element("motor", name=name, joint=name, gear="1",
                                       ctrlrange=f"{-TORQUE_LIMIT} {TORQUE_LIMIT}"))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class PID:
    """Independent PID per joint, gravity compensation, torque limit and anti-windup."""

    def __init__(self, model, kp, ki, kd):
        self.model, self.kp, self.ki, self.kd = model, kp, ki, kd
        self.scratch = mujoco.MjData(model)  # used only to evaluate g(q)
        self.reset()

    def reset(self):
        self.integral = np.zeros(N)

    def gravity(self, qpos):
        self.scratch.qpos[:] = qpos
        self.scratch.qvel[:] = 0  # no Coriolis terms, so qfrc_bias is g(q)
        mujoco.mj_forward(self.model, self.scratch)
        return self.scratch.qfrc_bias[:N]

    def __call__(self, data, q_ref):
        error = q_ref - data.qpos[:N]
        new_integral = self.integral + error * self.model.opt.timestep
        tau = self.gravity(data.qpos) + self.kp * error + self.ki * new_integral - self.kd * data.qvel[:N]
        # Anti-windup: stop integrating a joint while its motor is saturated.
        self.integral = np.where(np.abs(tau) < TORQUE_LIMIT, new_integral, self.integral)
        return np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)


class Simulation:
    def __init__(self, model, pid, q_start, q_goal):
        self.model, self.pid, self.q_start, self.q_goal = model, pid, q_start, q_goal
        self.data = mujoco.MjData(model)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:N] = self.q_start
        mujoco.mj_forward(self.model, self.data)
        self.pid.reset()
        self.t, self.q, self.hit = [], [], False

    def step(self):
        ref = self.q_start if self.data.time < HOLD_TIME else self.q_goal
        self.data.ctrl[:N] = self.pid(self.data, ref)
        mujoco.mj_step(self.model, self.data)
        self.hit |= self.data.ncon > 0
        self.t.append(self.data.time)
        self.q.append(self.data.qpos[:N].copy())

    def report(self):
        t, q = np.array(self.t) - HOLD_TIME, np.rad2deg(self.q)
        goal, start = np.rad2deg(self.q_goal), np.rad2deg(self.q_start)
        after = t >= 0
        t, q = t[after], q[after]
        print(f"\n{'joint':<15}{'start':>8}{'goal':>8}{'final':>8}{'error':>8}{'overshoot':>11}{'settling':>10}")
        for j, name in enumerate(JOINTS):
            overshoot = max(0.0, (np.sign(goal[j] - start[j]) * (q[:, j] - goal[j])).max())
            outside = np.flatnonzero(np.abs(q[:, j] - goal[j]) > 1.0)
            if len(outside) == 0:
                settle = "0.00 s"
            else:
                settle = "never" if outside[-1] == len(t) - 1 else f"{t[outside[-1] + 1]:.2f} s"
            print(f"{name:<15}{start[j]:>8.1f}{goal[j]:>8.1f}{q[-1, j]:>8.1f}{goal[j] - q[-1, j]:>8.2f}"
                  f"{overshoot:>11.2f}{settle:>10}")
        print("All angles in degrees. Settling = time to stay within 1 degree of the goal.")
        if self.hit:
            print("WARNING: the arm hit the table or floor during the motion.")


def solve_ik(model, xyz):
    """Joint angles that put the gripper at xyz (damped least squares, several starting guesses)."""
    data, site = mujoco.MjData(model), model.site("ee_site").id
    lo, hi = model.jnt_range[:N].T
    rng = np.random.default_rng(0)
    for guess in [HOME] + list(rng.uniform(np.maximum(lo, -1.5), np.minimum(hi, 1.5), (30, N))):
        data.qpos[:N] = guess
        data.qpos[4] = 0  # keep the wrist level
        for _ in range(300):
            mujoco.mj_forward(model, data)
            error = xyz - data.site_xpos[site]
            if np.linalg.norm(error) < 1e-4:
                if data.ncon == 0:
                    return data.qpos[:N].copy()
                break
            jac = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jac, None, site)
            J = jac[:, :4]
            dq = J.T @ np.linalg.solve(J @ J.T + 0.02 ** 2 * np.eye(3), error)
            data.qpos[:4] = np.clip(data.qpos[:4] + 0.5 * dq, lo[:4], hi[:4])
    raise ValueError(f"position {xyz} m is out of reach or touches the table")


def parse_pose(model, label, values, use_xyz):
    """Turn user input into valid joint angles in radians."""
    count = 3 if use_xyz else N
    if len(values) != count or not np.all(np.isfinite(values)):
        raise ValueError(f"{label}: expected {count} numbers, got {values}")
    if use_xyz:
        return solve_ik(model, np.array(values))
    q = np.deg2rad(values)
    for j, name in enumerate(JOINTS):
        lo, hi = np.rad2deg(model.jnt_range[j])
        if not lo - 0.01 <= values[j] <= hi + 0.01:
            raise ValueError(f"{label}: {name} = {values[j]} deg is outside [{lo:.0f}, {hi:.0f}]")
    data = mujoco.MjData(model)
    data.qpos[:N] = q
    mujoco.mj_forward(model, data)
    if data.ncon > 0:
        raise ValueError(f"{label}: this pose touches the table or floor")
    return q


def ask_pose(label, use_xyz):
    what = "gripper x y z [m]" if use_xyz else "5 joint angles [deg] (pan lift elbow wrist_flex wrist_roll)"
    return [float(v) for v in input(f"{label} position, {what}: ").replace(",", " ").split()]


def run_viewer(sim, q_goal):
    ghost = mujoco.MjData(sim.model)  # only used to find where the gripper should end up
    ghost.qpos[:N] = q_goal
    mujoco.mj_forward(sim.model, ghost)
    target = ghost.site("ee_site").xpos.copy()

    replay = [False]

    def on_key(key):
        if key == ord("R"):
            replay[0] = True

    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key) as viewer:
        viewer.cam.lookat[:] = [0, -0.1, 0.5]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.1, 120, -20
        with viewer.lock():  # green sphere at the goal
            mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0],
                                target, np.eye(3).ravel(), np.array([0.1, 0.9, 0.2, 0.6], dtype=np.float32))
            viewer.user_scn.ngeom = 1
        clock, reported = time.time(), False
        while viewer.is_running():
            if replay[0]:
                replay[0] = False
                with viewer.lock():
                    sim.reset()
                clock, reported = time.time(), False
            with viewer.lock():
                deadline = time.time() + 0.02  # never block the window if the computer falls behind
                while sim.data.time < time.time() - clock and time.time() < deadline:
                    sim.step()
            if not reported and sim.data.time > HOLD_TIME + 5:
                sim.report()
                print("Press R in the viewer to replay, or close the window to quit.")
                reported = True
            viewer.sync()
            time.sleep(1 / 120)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=float, nargs="+", help="start pose (5 joint angles in deg, or x y z with --xyz)")
    parser.add_argument("--goal", type=float, nargs="+", help="goal pose, same format")
    parser.add_argument("--xyz", action="store_true", help="poses are gripper positions in metres")
    parser.add_argument("--kp", type=float, default=KP)
    parser.add_argument("--ki", type=float, default=KI)
    parser.add_argument("--kd", type=float, default=KD)
    parser.add_argument("--headless", action="store_true", help="simulate 5 s without a window and print the results")
    args = parser.parse_args()

    model = build_model()
    try:
        q_start = parse_pose(model, "Start", args.start or ask_pose("Start", args.xyz), args.xyz)
        q_goal = parse_pose(model, "Goal", args.goal or ask_pose("Goal", args.xyz), args.xyz)
    except ValueError as err:
        parser.error(str(err))

    print("start [deg]:", np.rad2deg(q_start).round(1), "  goal [deg]:", np.rad2deg(q_goal).round(1))
    print(f"gains: Kp={args.kp}  Ki={args.ki}  Kd={args.kd}")
    sim = Simulation(model, PID(model, args.kp, args.ki, args.kd), q_start, q_goal)
    if args.headless:
        while sim.data.time < HOLD_TIME + 5:
            sim.step()
        sim.report()
    else:
        run_viewer(sim, q_goal)


if __name__ == "__main__":
    main()
