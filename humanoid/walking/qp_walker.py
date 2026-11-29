"""
Torque-level whole-body QP walker for XBot-L, tracking the LIPM gait plan.

The position-target walker cannot walk: the env's ankle springs are too soft to
move the weight onto one foot, so the swing foot keeps dragging. This controller
sets joint torques directly (within the env's torque limits). Each solve picks
joint accelerations, torques and foot corner forces that satisfy the equations
of motion while tracking:
  * the CoM, with feedback on the divergent component of motion (capture point)
    applied through the commanded ZMP,
  * the swing foot, whose landing point also moves with the capture-point error,
  * an upright, forward-facing torso, and zero acceleration of stance feet.
Flat ground and a time-based contact schedule are assumed.
"""
import mujoco
import numpy as np
import osqp
import scipy.sparse as sp

from humanoid.mujoco_rl.mujoco_humanoid_env import JOINT_NAMES, TAU_LIMIT
from humanoid.walking.lipm_walker import BASE, FEET, GaitPlan, LegIK, SOLE_BELOW_ORIGIN, smootherstep

MU = 0.6
FZ_MIN, FZ_MAX = 2.0, 800.0
SOLE_X = (-0.074, 0.134)  # m, sole extent relative to the ankle
SOLE_HALF_WIDTH = 0.044
SOLE_MARGIN = 0.8  # fraction of the sole the corner forces may use


class QPWalker:
    def __init__(self, model, speed, settle_time=1.0, ramp_time=1.28, dcm_gain=1.0, foot_gain=1.0,
                 max_foot_shift=0.10, horizon=40.0, **gait_kwargs):
        self.model = model
        self.speed = speed
        self.settle_time, self.ramp_time = settle_time, ramp_time
        self.dcm_gain, self.foot_gain, self.max_foot_shift = dcm_gain, foot_gain, max_foot_shift

        ik = LegIK(model)
        self.ankle0, self.quat0, self.com0 = ik.ankle0, ik.quat0, ik.com0
        self.com_height = self.com0[2] + SOLE_BELOW_ORIGIN
        self.half_width = (self.ankle0[0, 1] - self.ankle0[1, 1]) / 2.0
        self.plan = GaitPlan(speed, self.com_height, self.half_width, **gait_kwargs)

        self.base = model.body(BASE).id
        self.feet = [model.body(n).id for n in FEET]
        self.nv, self.nu = model.nv, model.nu
        self.B = np.zeros((self.nv, self.nu))
        for i in range(self.nu):
            self.B[model.jnt_dofadr[model.actuator_trnid[i, 0]], i] = 1.0
        names = [model.joint(model.actuator_trnid[i, 0]).name for i in range(self.nu)]
        self.tau_limit = np.array([TAU_LIMIT[JOINT_NAMES.index(n)] for n in names])
        self.jadr = np.array([model.jnt_qposadr[model.actuator_trnid[i, 0]] for i in range(self.nu)])
        self.vadr = np.array([model.jnt_dofadr[model.actuator_trnid[i, 0]] for i in range(self.nu)])

        # Sole corners in each foot body's frame, from the standing pose.
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        centre_x = sum(SOLE_X) / 2.0
        half_x = (SOLE_X[1] - SOLE_X[0]) / 2.0 * SOLE_MARGIN
        self.corners = []
        for foot, body in enumerate(self.feet):
            rot = data.xmat[body].reshape(3, 3)
            self.corners.append([
                rot.T @ (np.array([self.ankle0[foot, 0] + centre_x + sx * half_x,
                                   self.ankle0[foot, 1] + sy * SOLE_HALF_WIDTH * SOLE_MARGIN,
                                   -SOLE_BELOW_ORIGIN]) - data.xpos[body])
                for sx in (-1, 1) for sy in (-1, 1)])
        self._scratch = mujoco.MjData(model)
        self._build_com_reference(horizon)
        self.reset()

    def reset(self):
        self.tau = np.zeros(self.nu)
        self.failed_solves = 0

    # ---------------------------------------------------------------- reference
    def _travel(self, tau):
        """Planned forward distance: speed ramps from 0 to full over ramp_time."""
        if tau <= 0.0:
            return 0.0
        s = min(tau / self.ramp_time, 1.0)
        ramped = self.ramp_time * s ** 4 * (s * (s - 3.0) + 2.5)  # integral of smootherstep
        return self.speed * (ramped + max(tau - self.ramp_time, 0.0))

    def footprint_x(self, foot, n):
        """Planned forward position of a footprint: the travel at its mid-stance time."""
        if not self.speed:
            return 0.0
        return self._travel(self.plan.footprint(foot, n)[0] / self.speed)

    def zmp(self, tau):
        """ZMP (x, y): between the feet before the gait starts, then under the stance foot."""
        centre = np.array([self.com0[0], 0.0])
        if tau <= 0.0:
            return centre
        n, stance, local = self.plan._phase(tau)

        def under(foot, k):
            return centre + (self.footprint_x(foot, k), self.plan.footprint(foot, k)[1])

        if local >= self.plan.ds:
            return under(stance, n)
        if n == 0 and stance == 0:
            previous = centre
        else:
            previous = under(1, n - 1) if stance == 0 else under(0, n)
        return previous + (under(stance, n) - previous) * (local / self.plan.ds)

    def _build_com_reference(self, horizon, dt=0.002):
        """
        LIPM reference from rest. The divergent component xi is integrated backwards
        (xi' = w (xi - zmp)) so the CoM starts shifting before each ZMP move, then
        the CoM follows it forwards (c' = w (xi - c)).
        """
        omega = self.plan.omega0
        self._t = np.arange(-self.settle_time - 1.0, horizon, dt)
        zmp = np.array([self.zmp(t) for t in self._t])
        decay = np.exp(-omega * dt)
        xi = zmp.copy()
        for i in range(len(self._t) - 2, -1, -1):
            xi[i] = zmp[i] + (xi[i + 1] - zmp[i]) * decay
        com = zmp.copy()
        for i in range(1, len(self._t)):
            com[i] = xi[i - 1] + (com[i - 1] - xi[i - 1]) * decay
        self._xi, self._com = xi, com

    def com_reference(self, tau):
        """CoM (x, y), divergent component (x, y) and ZMP at gait time tau."""
        com = np.array([np.interp(tau, self._t, self._com[:, i]) for i in range(2)])
        xi = np.array([np.interp(tau, self._t, self._xi[:, i]) for i in range(2)])
        return com, xi, self.zmp(tau)

    def swing_reference(self, tau):
        """(swing foot or None, ankle position, progress)."""
        if tau <= 0.0:
            return None, None, 0.0
        _, swing, s = self.plan.feet(tau)
        if swing is None:
            return None, None, 0.0
        n = int(np.floor(tau / self.plan.cycle_time))
        steps = (n - 1, n) if swing == 1 else (n, n + 1)
        start, goal = (self.footprint_x(swing, k) for k in steps)
        position = self.ankle0[swing].copy()
        position[0] += start + (goal - start) * smootherstep(s)
        position[2] += self.plan.step_height * np.sin(np.pi * s) ** 2
        return swing, position, s

    # ---------------------------------------------------------------- dynamics
    def _jacobians(self, data):
        """CoM Jacobian, then (6, nv) pose Jacobians of the base and both feet."""
        com = np.zeros((3, self.nv))
        mujoco.mj_jacSubtreeCom(self.model, data, com, self.base)
        poses = []
        for body in [self.base] + self.feet:
            jacp, jacr = np.zeros((3, self.nv)), np.zeros((3, self.nv))
            mujoco.mj_jacBody(self.model, data, jacp, jacr, body)
            poses.append(np.vstack([jacp, jacr]))
        return com, poses

    def _bias_accelerations(self, data, com, poses, eps=1e-6):
        """Jdot * qvel for the same Jacobians, by finite difference along qvel."""
        s = self._scratch
        s.qpos[:] = data.qpos
        mujoco.mj_integratePos(self.model, s.qpos, data.qvel, eps)
        mujoco.mj_kinematics(self.model, s)
        mujoco.mj_comPos(self.model, s)
        com2, poses2 = self._jacobians(s)
        return ((com2 - com) @ data.qvel / eps,
                [(b - a) @ data.qvel / eps for a, b in zip(poses, poses2)])

    def _orientation_error(self, quat, target):
        conj, err, rotvec = np.zeros(4), np.zeros(4), np.zeros(3)
        mujoco.mju_negQuat(conj, quat)
        mujoco.mju_mulQuat(err, target, conj)
        mujoco.mju_quat2Vel(rotvec, err, 1.0)
        return rotvec

    def torques(self, data, t):
        """Joint torques (actuator order) at time t since reset."""
        nv, nu = self.nv, self.nu
        tau_gait = t - self.settle_time
        omega = self.plan.omega0
        swing, swing_pos, progress = self.swing_reference(tau_gait)
        stance = [f for f in (0, 1) if f != swing]

        com_j, poses = self._jacobians(data)
        com_bias, pose_bias = self._bias_accelerations(data, com_j, poses)
        com = data.subtree_com[self.base].copy()
        com_vel = com_j @ data.qvel

        # Capture-point feedback through the commanded ZMP, kept inside the support area.
        h = 1e-4
        _, xi_ref, zmp_ref = self.com_reference(tau_gait)
        dcm_error = com[:2] + com_vel[:2] / omega - xi_ref
        zmp = zmp_ref + (1.0 + self.dcm_gain) * dcm_error
        corner_xy = np.array([(data.xpos[self.feet[f]] + data.xmat[self.feet[f]].reshape(3, 3) @ c)[:2]
                              for f in stance for c in self.corners[f]])
        zmp = np.clip(zmp, corner_xy.min(axis=0), corner_xy.max(axis=0))
        com_acc = np.zeros(3)
        com_acc[:2] = omega ** 2 * (com[:2] - zmp)
        com_acc[2] = 100.0 * (self.com0[2] - com[2]) - 20.0 * com_vel[2]

        contacts = [(f, c) for f in stance for c in self.corners[f]]
        nz = nv + nu + 3 * len(contacts)
        P = np.zeros((nz, nz))
        q = np.zeros(nz)

        def task(jac, target, weight):
            P[:nv, :nv] += weight * jac.T @ jac
            q[:nv] -= weight * jac.T @ target

        task(com_j, com_acc - com_bias, 100.0)

        velocity = poses[0] @ data.qvel
        torso = 200.0 * self._orientation_error(data.xquat[self.base], np.array([1.0, 0, 0, 0])) - 30.0 * velocity[3:]
        task(poses[0][3:], torso - pose_bias[0][3:], 20.0)

        for f in stance:
            jac = poses[1 + f]
            task(jac, -20.0 * (jac @ data.qvel) - pose_bias[1 + f], 1000.0)

        if swing is not None:
            f, jac = swing, poses[1 + swing]
            body = self.feet[f]
            shift = np.clip(self.foot_gain * dcm_error, -self.max_foot_shift, self.max_foot_shift)
            target = swing_pos.copy()
            target[:2] += smootherstep(progress) * shift
            duration = self.plan.half - self.plan.ds
            lead = min(progress * duration + h, duration) / duration - progress
            ahead = self.swing_reference(tau_gait + lead * duration)[1]
            target_vel = (ahead - swing_pos) / (lead * duration) if ahead is not None and lead > 0 else np.zeros(3)
            vel = jac @ data.qvel
            acc = np.concatenate([
                400.0 * (target - data.xpos[body]) + 40.0 * (target_vel - vel[:3]),
                200.0 * self._orientation_error(data.xquat[body], self.quat0[f]) - 30.0 * vel[3:]])
            task(jac[:3], acc[:3] - pose_bias[1 + f][:3], 100.0)
            task(jac[3:], acc[3:] - pose_bias[1 + f][3:], 10.0)

        posture = -50.0 * data.qpos[self.jadr] - 10.0 * data.qvel[self.vadr]
        task(self.B.T, posture, 0.1)
        P[:nv, :nv] += 1e-4 * np.eye(nv)
        P[nv:nv + nu, nv:nv + nu] += 1e-4 * np.eye(nu)
        P[nv + nu:, nv + nu:] += 1e-5 * np.eye(nz - nv - nu)

        mass = np.zeros((nv, nv))
        mujoco.mj_fullM(self.model, mass, data.qM)
        dynamics = np.zeros((nv, nz))
        dynamics[:, :nv] = mass
        dynamics[:, nv:nv + nu] = -self.B
        for i, (f, corner) in enumerate(contacts):
            body = self.feet[f]
            point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ corner
            jacp = np.zeros((3, nv))
            mujoco.mj_jac(self.model, data, jacp, None, point, body)
            dynamics[:, nv + nu + 3 * i:nv + nu + 3 * i + 3] = -jacp.T
        rhs = data.qfrc_passive - data.qfrc_bias

        cone, lower, upper = [], [], []
        for i in range(len(contacts)):
            x = nv + nu + 3 * i
            for axis in (x, x + 1):
                for sign in (1.0, -1.0):
                    row = np.zeros(nz)
                    row[axis], row[x + 2] = sign, -MU
                    cone.append(row)
                    lower.append(-np.inf)
                    upper.append(0.0)
            row = np.zeros(nz)
            row[x + 2] = 1.0
            cone.append(row)
            lower.append(FZ_MIN)
            upper.append(FZ_MAX)
        limits = np.zeros((nu, nz))
        limits[:, nv:nv + nu] = np.eye(nu)

        A = sp.csc_matrix(np.vstack([dynamics, limits, cone]))
        low = np.concatenate([rhs, -self.tau_limit, lower])
        high = np.concatenate([rhs, self.tau_limit, upper])
        solver = osqp.OSQP()
        solver.setup(sp.csc_matrix(P), q, A, low, high, verbose=False, eps_abs=1e-4, eps_rel=1e-4)
        result = solver.solve()
        if result.info.status_val in (1, 2):
            self.tau = np.clip(result.x[nv:nv + nu], -self.tau_limit, self.tau_limit)
        else:
            self.failed_solves += 1
        return self.tau
