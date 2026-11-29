"""
Classical walking reference for XBot-L: periodic footsteps, a Linear Inverted
Pendulum (LIPM) centre-of-mass trajectory from a ZMP reference, and numerical
leg IK. Output is PD position targets in MujocoHumanoidEnv's action format.

For a constant commanded speed the ZMP is periodic in the moving frame, so the
LIPM equation  c - (h/g) c'' = p  is solved exactly with a Fourier series (no
preview controller is needed). Forward walking only: cmd_vy and cmd_dyaw are
ignored.

Balance feedback is limited to an optional capture-point shift of the swing
foot. There is no torso or ankle stabiliser.
"""
import math

import mujoco
import numpy as np

from humanoid.mujoco_rl.mujoco_humanoid_env import JOINT_NAMES, ACTION_SCALE, CLIP_ACTIONS, CYCLE_TIME

FEET = ('left_ankle_roll_link', 'right_ankle_roll_link')  # first half cycle: left stance
BASE = 'base_link'
GRAVITY = 9.81
SOLE_BELOW_ORIGIN = 0.0064  # m, ground height below z = 0 of the foot mesh at the zero pose


def smootherstep(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (s * (s * 6.0 - 15.0) + 10.0)


class GaitPlan:
    """
    Footprints, ZMP and CoM in a frame where x is distance along the walking
    direction and y = 0 is midway between the feet. Footprints are ankle
    positions; the ZMP reference sits on them.
    """

    def __init__(self, speed, com_height, half_width, cycle_time=CYCLE_TIME,
                 double_support=0.2, step_height=0.05, samples=640):
        self.speed = speed
        self.half_width = half_width
        self.cycle_time = cycle_time
        self.half = cycle_time / 2.0
        self.ds = double_support * self.half
        self.step_height = step_height
        self.com_height = com_height
        self.omega0 = math.sqrt(GRAVITY / com_height)

        self._t = np.arange(samples) * cycle_time / samples
        deviation = np.array([self.zmp(t) - (speed * t, 0.0) for t in self._t])
        k = 2.0 * math.pi * np.arange(samples // 2 + 1) / cycle_time
        gain = 1.0 / (1.0 + (k / self.omega0) ** 2)
        spectrum = np.fft.rfft(deviation, axis=0) * gain[:, None]
        self._com_dev = np.fft.irfft(spectrum, n=samples, axis=0)
        self._com_dev_vel = np.fft.irfft(spectrum * (1j * k)[:, None], n=samples, axis=0)

    def footprint(self, foot, n):
        """Ankle (x, y) of the n-th footprint of foot 0 (left) or 1 (right)."""
        centre = n * self.cycle_time + foot * self.half + (self.ds + self.half) / 2.0
        y = self.half_width if foot == 0 else -self.half_width
        return np.array([self.speed * centre, y])

    def _phase(self, t):
        """(cycle index, stance foot, time into the half cycle)."""
        n = math.floor(t / self.cycle_time)
        local = t - n * self.cycle_time
        stance = 0 if local < self.half else 1
        return n, stance, local - stance * self.half

    def zmp(self, t):
        n, stance, local = self._phase(t)
        current = self.footprint(stance, n)
        if local >= self.ds:
            return current
        previous = self.footprint(1, n - 1) if stance == 0 else self.footprint(0, n)
        return previous + (current - previous) * (local / self.ds)

    def _interp(self, table, t):
        return np.array([np.interp(t, self._t, table[:, i], period=self.cycle_time) for i in range(2)])

    def com(self, t):
        return self._interp(self._com_dev, t) + (self.speed * t, 0.0)

    def com_velocity(self, t):
        return self._interp(self._com_dev_vel, t) + (self.speed, 0.0)

    def feet(self, t):
        """
        Returns (positions (2, 3), swing foot index or None, swing progress).
        z is the lift above the standing ankle height.
        """
        n, stance, local = self._phase(t)
        swing = 1 - stance
        pos = np.zeros((2, 3))
        pos[stance, :2] = self.footprint(stance, n)
        # The other foot's last footprint, and the one it is moving to.
        start = self.footprint(swing, n - 1 if swing == 1 else n)
        goal = self.footprint(swing, n if swing == 1 else n + 1)
        if local < self.ds:
            pos[swing, :2] = start
            return pos, None, 0.0
        s = (local - self.ds) / (self.half - self.ds)
        pos[swing, :2] = start + (goal - start) * smootherstep(s)
        pos[swing, 2] = self.step_height * math.sin(math.pi * s) ** 2
        return pos, swing, s


class LegIK:
    """Damped least-squares IK for both legs with the pelvis held upright."""

    def __init__(self, model, iterations=30, damping=1e-3):
        self.model = model
        self.data = mujoco.MjData(model)
        self.iterations, self.damping = iterations, damping
        joints = [model.joint(n) for n in JOINT_NAMES]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.vadr = np.array([j.dofadr[0] for j in joints])
        self.range = np.array([j.range for j in joints])
        self.foot_ids = [model.body(n).id for n in FEET]

        mujoco.mj_resetData(model, self.data)
        mujoco.mj_forward(model, self.data)
        self.ankle0 = np.array([self.data.xpos[i].copy() for i in self.foot_ids])
        self.quat0 = [self.data.xquat[i].copy() for i in self.foot_ids]
        self.com0 = self.data.subtree_com[model.body(BASE).id].copy()

    def solve(self, targets, seed):
        """
        targets: ankle positions (2, 3) in the world of the standing zero pose
        (pelvis fixed there). Returns (q (12,), position error per foot in m).
        """
        q = np.array(seed, dtype=np.float64)
        errors = np.zeros(2)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        conj, q_err, rot_err = np.zeros(4), np.zeros(4), np.zeros(3)
        for foot, bid in enumerate(self.foot_ids):
            leg = slice(6 * foot, 6 * foot + 6)
            for iteration in range(self.iterations + 1):
                self.data.qpos[self.qadr] = q
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
                pos_err = targets[foot] - self.data.xpos[bid]
                mujoco.mju_negQuat(conj, self.data.xquat[bid])
                mujoco.mju_mulQuat(q_err, self.quat0[foot], conj)
                mujoco.mju_quat2Vel(rot_err, q_err, 1.0)
                errors[foot] = np.linalg.norm(pos_err)
                if iteration == self.iterations or (errors[foot] < 1e-5 and np.linalg.norm(rot_err) < 1e-4):
                    break
                mujoco.mj_jacBody(self.model, self.data, jacp, jacr, bid)
                J = np.vstack([jacp[:, self.vadr[leg]], jacr[:, self.vadr[leg]]])
                err = np.concatenate([pos_err, rot_err])
                step = J.T @ np.linalg.solve(J @ J.T + self.damping ** 2 * np.eye(6), err)
                q[leg] = np.clip(q[leg] + step, self.range[leg, 0], self.range[leg, 1])
        return q, errors


class LipmWalker:
    """Time -> action for MujocoHumanoidEnv."""

    def __init__(self, model, speed, settle_time=0.5, ramp_time=CYCLE_TIME,
                 capture_gain=0.0, max_capture_shift=0.08, **gait_kwargs):
        self.ik = LegIK(model)
        com_height = self.ik.com0[2] - (-SOLE_BELOW_ORIGIN)
        half_width = (self.ik.ankle0[0, 1] - self.ik.ankle0[1, 1]) / 2.0
        self.plan = GaitPlan(speed, com_height, half_width, **gait_kwargs)
        self.settle_time, self.ramp_time = settle_time, ramp_time
        self.capture_gain, self.max_capture_shift = capture_gain, max_capture_shift
        self.reset()

    def reset(self):
        self.q_ref = np.zeros(12)

    def targets(self, t, com_vel=None):
        """Ankle targets relative to the standing pose at time t (s since reset)."""
        targets = self.ik.ankle0.copy()
        tau = t - self.settle_time
        if tau <= 0.0:
            return targets
        alpha = smootherstep(tau / self.ramp_time)
        com = self.plan.com(tau)
        feet, swing, progress = self.plan.feet(tau)
        for foot in range(2):
            side = self.plan.half_width if foot == 0 else -self.plan.half_width
            offset = np.array([feet[foot, 0] - com[0], feet[foot, 1] - side - com[1], feet[foot, 2]])
            targets[foot] += alpha * offset
        if swing is not None and com_vel is not None and self.capture_gain:
            # Capture-point error: how much further the pendulum will travel than planned.
            error = (np.asarray(com_vel[:2]) - alpha * self.plan.com_velocity(tau)) / self.plan.omega0
            shift = np.clip(self.capture_gain * error, -self.max_capture_shift, self.max_capture_shift)
            targets[swing, :2] += alpha * smootherstep(progress) * shift
        return targets

    def action(self, t, com_vel=None):
        """
        com_vel: measured CoM velocity (x, y) in the walking frame, only used
        with capture_gain > 0. Returns (action, q_ref, IK position error per foot).
        """
        self.q_ref, errors = self.ik.solve(self.targets(t, com_vel), self.q_ref)
        action = np.clip(self.q_ref / ACTION_SCALE, -CLIP_ACTIONS, CLIP_ACTIONS)
        return action.astype(np.float32), self.q_ref.copy(), errors
