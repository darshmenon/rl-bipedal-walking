"""Heading-hold yaw command, as used when the Isaac Gym policies were trained."""
import math

import numpy as np

from humanoid.mujoco_rl.mujoco_humanoid_env import NUM_SINGLE_OBS, OBS_SCALES

DYAW_OBS_INDEX = 4


def yaw_of(quat_wxyz):
    w, x, y, z = quat_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def apply_heading_command(env, obs, target=0.0, gain=0.5):
    """
    Set env.cmd_dyaw = clip(gain * wrap(target - yaw), -1, 1) and write it into
    the newest frame of obs (which was built with the previous command).
    Returns the updated obs.
    """
    error = math.remainder(target - yaw_of(env.data.qpos[3:7]), 2 * math.pi)
    env.cmd_dyaw = float(np.clip(gain * error, -1.0, 1.0))
    value = env.cmd_dyaw * OBS_SCALES['ang_vel']
    env.hist_obs[-1][DYAW_OBS_INDEX] = value
    obs = obs.copy()
    obs[-NUM_SINGLE_OBS + DYAW_OBS_INDEX] = value
    return obs
