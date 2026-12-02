"""
Controller-agnostic locomotion evaluation (simulation only), a thin wrapper over
eval_walker.py. Any controller that maps (env, obs) -> action, or is the torque
QP walker, is scored the same way: the eval_walker gate plus push robustness.

Pass rule (written before the script was first run):
  A controller passes when BOTH hold.
  1. Gate, per command in --commands (default 0.0 0.2), seeds 0..episodes-1,
     10 s episodes: eval_walker.gate passes (survival >= 80%, displacement ratio
     in [0.7, 1.3] for non-zero commands, surviving heading drift < 15 deg).
  2. Pushes, at the first non-zero command in --commands (0.2 by default) or
     standing if there is none: a 0.1 s force of --push_n newtons (default 50)
     on the pelvis at t = 4 s, in each of forward, back, left and right, on
     seeds 100..100+push_episodes-1 (default 5). At least 80% of the episodes
     stay upright to 10 s in every direction.
  Reported per run: survival, alive time, displacement ratio, heading drift,
  upright count per push direction. A fall is the environment's termination test.
  Exit code 0 only if the controller passes.

Usage:
    python humanoid/scripts/eval_locomotion.py --controller lipm_stab
    python humanoid/scripts/eval_locomotion.py --controller qp          # needs osqp
    python humanoid/scripts/eval_locomotion.py --controller policy --model PATH
"""
import argparse
import os
import sys

sys.modules['tensorflow'] = None  # see train_mujoco.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import MujocoHumanoidEnv
from humanoid.scripts.eval_walker import (
    gate, policy_controller, run_episode, run_torque_episode, walker_controller)
from humanoid.walking.lipm_walker import LipmWalker
from humanoid.walking.stabiliser import StandingStabiliser

PUSH_START_S = 4.0
PUSH_DURATION_S = 0.1
PUSH_SEED = 100
MIN_PUSH_UPRIGHT = 0.8
DIRECTIONS = {'forward': (1, 0), 'back': (-1, 0), 'left': (0, 1), 'right': (0, -1)}


def push_force(direction, newtons, t):
    """World-frame (fx, fy) at time t."""
    on = PUSH_START_S <= t < PUSH_START_S + PUSH_DURATION_S
    return np.array(DIRECTIONS[direction], dtype=float) * newtons if on else np.zeros(2)


def pushed_controller(controller, direction, newtons):
    """Wrap a (env, obs) controller so the pelvis is pushed at the push time."""
    def wrapped(env, obs):
        t = env.count * env.sim_dt * env.decimation
        env.data.xfrc_applied[env.base_bid, :2] = push_force(direction, newtons, t)
        return controller(env, obs)
    return wrapped


class PushedWalker:
    """Wrap a torque walker the same way (its torques() is called with the sim time)."""

    def __init__(self, walker, env, direction, newtons):
        self.walker, self.env, self.direction, self.newtons = walker, env, direction, newtons

    def reset(self):
        self.walker.reset()

    def torques(self, data, t):
        data.xfrc_applied[self.env.base_bid, :2] = push_force(self.direction, self.newtons, t)
        return self.walker.torques(data, t)


def argument_error(args):
    """A message if the arguments would give a meaningless or crashing run, else None."""
    if args.episodes < 1:
        return '--episodes must be at least 1'
    if args.seed_offset < 0:
        return '--seed_offset must not be negative'
    if args.push_episodes < 1:
        return '--push_episodes must be at least 1'
    if args.episode_length_s <= PUSH_START_S + PUSH_DURATION_S + 1.0:
        return (f'--episode_length_s must exceed {PUSH_START_S + PUSH_DURATION_S + 1.0:g} s '
                'so the push happens and its recovery is observed')
    if args.controller == 'policy':
        if not args.model:
            return '--controller policy needs --model'
        if not os.path.isfile(args.model):
            return f'--model file not found: {args.model}'
    return None


def push_passes(upright_counts, episodes):
    """upright_counts: {direction: episodes that stayed upright}."""
    return all(n / episodes >= MIN_PUSH_UPRIGHT for n in upright_counts.values())


def verdict(gate_results, upright_counts, push_episodes):
    """Overall pass: every gate passed and the push rule holds."""
    return bool(all(r['passed'] for r in gate_results) and push_passes(upright_counts, push_episodes))


def make_runner(kind, env, cmd, model=None, qp_kwargs=None, stab_kwargs=None):
    """Return run(seed, direction=None, newtons=0) -> episode dict for the controller kind."""
    if kind == 'qp':
        from humanoid.walking.qp_walker import QPWalker  # needs osqp
        walker = QPWalker(env.model, cmd, **(qp_kwargs or {}))

        def run(seed, direction=None, newtons=0.0):
            w = PushedWalker(walker, env, direction, newtons) if direction else walker
            try:
                return run_torque_episode(env, w, seed)
            finally:
                env.data.xfrc_applied[:] = 0.0
        return run
    if kind == 'policy':
        from humanoid.scripts.eval_commands import load_policy
        controller = policy_controller(load_policy(model))
    else:
        controller = walker_controller(LipmWalker(env.model, cmd),
                                       StandingStabiliser(env.model, **(stab_kwargs or {})) if kind == 'lipm_stab' else None)

    def run(seed, direction=None, newtons=0.0):
        c = pushed_controller(controller, direction, newtons) if direction else controller
        try:
            return run_episode(env, c, seed)
        finally:
            env.data.xfrc_applied[:] = 0.0
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--controller', choices=['lipm', 'lipm_stab', 'qp', 'policy'], required=True)
    parser.add_argument('--model', help='policy .pt or .zip (controller policy)')
    parser.add_argument('--commands', type=float, nargs='+', default=[0.0, 0.2])
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--episode_length_s', type=float, default=10.0)
    parser.add_argument('--qp_dcm_gain', type=float, default=1.0)
    parser.add_argument('--qp_foot_gain', type=float, default=1.0)
    parser.add_argument('--push_n', type=float, default=50.0)
    parser.add_argument('--push_episodes', type=int, default=5)
    parser.add_argument('--seed_offset', type=int, default=0,
                        help='added to every gate and push seed, for held-out seeds (default 0 keeps 0.. and 100..)')
    parser.add_argument('--stab_roll_gain', type=float, default=10.0,
                        help='lipm_stab only: ankle roll feedback gain on torso roll (roll rate gain is a tenth of it)')
    args = parser.parse_args()
    error = argument_error(args)
    if error:
        parser.error(error)

    qp = dict(dcm_gain=args.qp_dcm_gain, foot_gain=args.qp_foot_gain)
    stab = dict(roll_gain=args.stab_roll_gain, roll_rate_gain=args.stab_roll_gain / 10.0)
    print('simulation only: MuJoCo, no hardware')
    env = MujocoHumanoidEnv(f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml',
                            episode_length_s=args.episode_length_s)
    results = []
    for cmd in args.commands:
        env.cmd_vx = cmd
        run = make_runner(args.controller, env, cmd, args.model, qp, stab)
        r = gate([run(args.seed_offset + seed) for seed in range(args.episodes)], cmd)
        results.append(r)
        print(f'cmd {cmd:+.2f} survive {r["survival"]:.0%} alive {r["alive_s"]:.1f}s disp/cmd {r["disp_ratio"]:.2f} '
              f'heading {r["max_heading_deg"]:.1f} deg {"pass" if r["passed"] else "FAIL"}', flush=True)

    push_cmd = next((c for c in args.commands if c), 0.0)
    env.cmd_vx = push_cmd
    run = make_runner(args.controller, env, push_cmd, args.model, qp, stab)
    upright = {}
    for direction in DIRECTIONS:
        eps = [run(args.seed_offset + PUSH_SEED + i, direction, args.push_n) for i in range(args.push_episodes)]
        upright[direction] = sum(not e['fell'] for e in eps)
        print(f'push {args.push_n:g} N {direction:8s} upright {upright[direction]}/{args.push_episodes} '
              f'at cmd {push_cmd:+.2f}', flush=True)
    env.close()
    passed = verdict(results, upright, args.push_episodes)
    print(f'{args.controller}: {"PASS" if passed else "FAIL"} (simulation)')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
