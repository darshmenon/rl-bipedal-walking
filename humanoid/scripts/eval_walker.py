"""
Walking gate for the LIPM walker, and for a policy on the same metrics.

Gate (per command, over all episodes):
  survival   at least 80% of episodes last the full time
  distance   mean dx / (cmd * survived time) in [0.7, 1.3] (non-zero commands)
  heading    every surviving episode ends within 15 deg of its start heading
Also reported for the walker: largest foot IK error and RMS joint tracking error.

Usage:
    python humanoid/scripts/eval_walker.py
    python humanoid/scripts/eval_walker.py --capture_gain 1.0
    python humanoid/scripts/eval_walker.py --stabilise
    python humanoid/scripts/eval_walker.py --torque
    python humanoid/scripts/eval_walker.py --model logs/XBot_ppo/exported/policies/policy_example.pt
"""
import argparse
import math
import os
import sys

sys.modules['tensorflow'] = None  # see train_mujoco.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import mujoco
import numpy as np

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import (
    MujocoHumanoidEnv, FALL_HEIGHT, FALL_ROLL_PITCH, quat_to_euler)
from humanoid.walking.heading import apply_heading_command, yaw_of
from humanoid.walking.lipm_walker import LipmWalker
from humanoid.walking.stabiliser import StandingStabiliser

MIN_SURVIVAL = 0.8
DISP_RATIO_RANGE = (0.7, 1.3)
MAX_HEADING_DEG = 15.0


def gate(episodes, cmd):
    """episodes: dicts with fell, dx, alive_s, heading_deg."""
    if not episodes:
        raise ValueError('gate needs at least one episode')
    survivors = [e for e in episodes if not e['fell']]
    survival = len(survivors) / len(episodes)
    alive = sum(e['alive_s'] for e in episodes)
    ratio = sum(e['dx'] for e in episodes) / (cmd * alive) if cmd else float('nan')
    heading = max((abs(e['heading_deg']) for e in survivors), default=float('nan'))
    passed = (survival >= MIN_SURVIVAL
              and (not cmd or DISP_RATIO_RANGE[0] <= ratio <= DISP_RATIO_RANGE[1])
              and heading < MAX_HEADING_DEG)
    return dict(cmd=cmd, survival=survival, disp_ratio=ratio, max_heading_deg=heading,
                alive_s=alive / len(episodes), passed=bool(passed))


def run_episode(env, controller, seed):
    """controller(env, obs) -> (action, q_ref or None, ik_error or None)."""
    obs, _ = env.reset(seed=seed)
    dt = env.sim_dt * env.decimation
    x0 = env.data.xpos[env.base_bid][0]
    prev_yaw = yaw_of(env.data.qpos[3:7])
    turned, steps, terminated, truncated = 0.0, 0, False, False
    sq_err, ik_max = [], 0.0
    while not (terminated or truncated):
        action, q_ref, ik_error = controller(env, obs)
        obs, _, terminated, truncated, _ = env.step(action)
        steps += 1
        yaw = yaw_of(env.data.qpos[3:7])
        turned += math.remainder(yaw - prev_yaw, 2 * math.pi)
        prev_yaw = yaw
        if q_ref is not None:
            sq_err.append((env.data.qpos[env.joint_qpos_adr] - q_ref) ** 2)
            ik_max = max(ik_max, float(np.max(ik_error)))
    return dict(fell=bool(terminated), alive_s=steps * dt, dx=float(env.data.xpos[env.base_bid][0] - x0),
                heading_deg=math.degrees(turned),
                track_rms=float(np.sqrt(np.mean(sq_err))) if sq_err else float('nan'),
                ik_max=ik_max if sq_err else float('nan'))


def run_torque_episode(env, walker, seed, qp_every=5):
    """
    Like run_episode for a QPWalker: torques go straight to the simulator (no PD
    targets), solved every qp_every substeps. Same reset, length and fall test.
    """
    env.reset(seed=seed)
    walker.reset()
    x0 = env.data.xpos[env.base_bid][0]
    prev_yaw = yaw_of(env.data.qpos[3:7])
    turned, steps, fell = 0.0, 0, False
    while not fell and steps < env.max_steps:
        for sub in range(env.decimation):
            if sub % qp_every == 0:
                mujoco.mj_forward(env.model, env.data)
                env.data.ctrl[:] = walker.torques(env.data, (steps * env.decimation + sub) * env.sim_dt)
            mujoco.mj_step(env.model, env.data)
        steps += 1
        _, _, quat_xyzw, _ = env._get_state()
        roll, pitch, _ = quat_to_euler(quat_xyzw)
        fell = bool(env.data.xpos[env.base_bid][2] < FALL_HEIGHT
                    or abs(roll) > FALL_ROLL_PITCH or abs(pitch) > FALL_ROLL_PITCH)
        yaw = yaw_of(env.data.qpos[3:7])
        turned += math.remainder(yaw - prev_yaw, 2 * math.pi)
        prev_yaw = yaw
    return dict(fell=fell, alive_s=steps * env.decimation * env.sim_dt,
                dx=float(env.data.xpos[env.base_bid][0] - x0), heading_deg=math.degrees(turned),
                track_rms=float('nan'), ik_max=float('nan'))


def walker_controller(walker, stabiliser=None):
    com_jac = None

    def controller(env, obs):
        nonlocal com_jac
        if env.count == 0:
            walker.reset()
        if com_jac is None:
            com_jac = np.zeros((3, env.model.nv))
        mujoco.mj_jacSubtreeCom(env.model, env.data, com_jac, env.base_bid)
        vel = com_jac @ env.data.qvel
        yaw = yaw_of(env.data.qpos[3:7])
        heading_frame = (math.cos(yaw) * vel[0] + math.sin(yaw) * vel[1],
                         -math.sin(yaw) * vel[0] + math.cos(yaw) * vel[1])
        action, q_ref, ik_error = walker.action(env.count * env.sim_dt * env.decimation, heading_frame)
        if stabiliser is not None:
            action = stabiliser.add(env, q_ref)
        return action, q_ref, ik_error
    return controller


def policy_controller(policy):
    """A learned policy with the heading-error yaw command used in Isaac training."""
    def controller(env, obs):
        return policy(apply_heading_command(env, obs)), None, None
    return controller


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', help='evaluate this policy instead of the walker')
    parser.add_argument('--commands', type=float, nargs='+', default=[0.0, 0.2])
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--episode_length_s', type=float, default=10.0)
    parser.add_argument('--capture_gain', type=float, default=0.0)
    parser.add_argument('--stabilise', action='store_true', help='add StandingStabiliser to the walker')
    parser.add_argument('--torque', action='store_true', help='use the torque-level QP walker')
    parser.add_argument('--first_seed', type=int, default=0)
    parser.add_argument('--step_height', type=float, default=0.05)
    parser.add_argument('--double_support', type=float, default=0.2)
    args = parser.parse_args()

    env = MujocoHumanoidEnv(f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml',
                            episode_length_s=args.episode_length_s)
    policy = None
    if args.model:
        from humanoid.scripts.eval_commands import load_policy
        policy = load_policy(args.model)

    print(f'{"cmd":>6} {"survive":>8} {"alive_s":>8} {"disp/cmd":>9} {"head_deg":>9} '
          f'{"ik_mm":>7} {"track_rad":>10} {"gate":>5}')
    all_passed = True
    for cmd in args.commands:
        env.cmd_vx = cmd
        seeds = range(args.first_seed, args.first_seed + args.episodes)
        torque = args.torque and not policy
        if torque:
            from humanoid.walking.qp_walker import QPWalker  # needs osqp
            walker = QPWalker(env.model, cmd, step_height=args.step_height, double_support=args.double_support)
        elif policy:
            controller = policy_controller(policy)
        else:
            controller = walker_controller(LipmWalker(
                env.model, cmd, capture_gain=args.capture_gain,
                step_height=args.step_height, double_support=args.double_support),
                StandingStabiliser(env.model) if args.stabilise else None)
        if torque:
            episodes = [run_torque_episode(env, walker, seed) for seed in seeds]
        else:
            episodes = [run_episode(env, controller, seed) for seed in seeds]
        r = gate(episodes, cmd)
        all_passed &= r['passed']
        ik_mm = 1000 * max(e['ik_max'] for e in episodes)
        track = float(np.mean([e['track_rms'] for e in episodes]))
        print(f'{cmd:>6.2f} {r["survival"]:>8.0%} {r["alive_s"]:>8.1f} {r["disp_ratio"]:>9.2f} '
              f'{r["max_heading_deg"]:>9.1f} {ik_mm:>7.2f} {track:>10.3f} {"pass" if r["passed"] else "FAIL":>5}',
              flush=True)
    env.close()
    return 0 if all_passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
