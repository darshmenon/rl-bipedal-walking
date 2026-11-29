"""
Standing stabiliser on top of MujocoHumanoidEnv's position control.

Holding the zero pose with action = 0 falls over, for two reasons:
  * the two ankle pitch springs (KP 15) give 30 Nm/rad, far below the roughly
    360 Nm/rad at which gravity topples the body;
  * the joints sag under body weight (the knees most), which moves the centre of
    mass, so stiffer ankles alone just make the robot fall the other way.
This adds a static gravity feed-forward to the position targets and ankle
feedback on torso lean (IMU angle and rate). The environment's gains and torque
limits are unchanged.
"""
import mujoco
import numpy as np

from humanoid.mujoco_rl.mujoco_humanoid_env import (
    ACTION_SCALE, CLIP_ACTIONS, JOINT_NAMES, KP, quat_to_euler)

FEET = ('left_ankle_roll_link', 'right_ankle_roll_link')
ANKLE_PITCH = [JOINT_NAMES.index(f'{s}_ankle_pitch_joint') for s in ('left', 'right')]
ANKLE_ROLL = [JOINT_NAMES.index(f'{s}_ankle_roll_joint') for s in ('left', 'right')]
GRAVITY_JOINTS = [i for i in range(len(JOINT_NAMES)) if i not in ANKLE_PITCH + ANKLE_ROLL]


class StandingStabiliser:
    """add() turns reference joint angles into a stabilised env action."""

    def __init__(self, model, pitch_gain=15.0, pitch_rate_gain=2.0, roll_gain=10.0, roll_rate_gain=1.0,
                 gravity_scale=1.0):
        self.pitch_gain, self.pitch_rate_gain = pitch_gain, pitch_rate_gain
        self.roll_gain, self.roll_rate_gain = roll_gain, roll_rate_gain

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        joints = [model.joint(n).id for n in JOINT_NAMES]
        vadr = [model.jnt_dofadr[j] for j in joints]
        # Which way each ankle joint turns in the world at the standing pose.
        self.pitch_sign = np.sign([data.xaxis[joints[i]][1] for i in ANKLE_PITCH])
        self.roll_sign = np.sign([data.xaxis[joints[i]][0] for i in ANKLE_ROLL])

        # Static double support: joint torque = gravity torque minus what each foot's
        # half of the weight supplies, with the centre of pressure under the CoM.
        weight = float(model.body_mass.sum()) * 9.81
        com = data.subtree_com[model.body('base_link').id]
        torque = data.qfrc_bias.copy()
        jacp = np.zeros((3, model.nv))
        for foot in FEET:
            body = model.body(foot).id
            point = np.array([com[0], data.xpos[body][1], 0.0])
            mujoco.mj_jac(model, data, jacp, None, point, body)
            torque -= jacp.T @ np.array([0.0, 0.0, weight / 2.0])
        self.feedforward = np.zeros(len(JOINT_NAMES))
        self.feedforward[GRAVITY_JOINTS] = gravity_scale * torque[vadr][GRAVITY_JOINTS] / KP[GRAVITY_JOINTS]

    def offsets(self, roll, pitch, roll_rate, pitch_rate):
        """Joint target offsets (rad) for the given torso angles and rates."""
        offset = self.feedforward.copy()
        offset[ANKLE_PITCH] += self.pitch_sign * (self.pitch_gain * pitch + self.pitch_rate_gain * pitch_rate)
        offset[ANKLE_ROLL] += self.roll_sign * (self.roll_gain * roll + self.roll_rate_gain * roll_rate)
        return offset

    def add(self, env, q_ref):
        _, _, quat_xyzw, omega = env._get_state()
        roll, pitch, _ = quat_to_euler(quat_xyzw)
        target = np.asarray(q_ref) + self.offsets(roll, pitch, omega[0], omega[1])
        return np.clip(target / ACTION_SCALE, -CLIP_ACTIONS, CLIP_ACTIONS).astype(np.float32)
