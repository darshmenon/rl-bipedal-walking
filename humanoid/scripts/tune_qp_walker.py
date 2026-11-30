"""
Grid search of the QP walker's dcm_gain and foot_gain (simulation only).

Pass rule (written before the first run, not to be changed afterwards):
  Tune: every pair in DCM_GAINS x FOOT_GAINS runs --episodes (default 6) 10 s
  episodes at command 0.2 on seeds 200.., which are not used by any gate. The best
  pair is the one with highest survival, ties broken by |disp/cmd - 1|.
  Verify: the best pair is then scored once by eval_locomotion.py with the
  default seeds (gate seeds 0-9, pushes seeds 100-104). This counts as a new
  attempt; the walker passes only if that run prints PASS. The tune result alone
  is never a pass.

    python humanoid/scripts/tune_qp_walker.py
"""
import argparse
import itertools
import os
import sys

sys.modules['tensorflow'] = None  # see train_mujoco.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import MujocoHumanoidEnv
from humanoid.scripts.eval_locomotion import make_runner
from humanoid.scripts.eval_walker import gate

DCM_GAINS = (0.5, 1.0, 2.0)
FOOT_GAINS = (0.5, 1.0, 1.5)
TUNE_SEED = 200
CMD = 0.2


def best_pair(results):
    """results: {(dcm, foot): gate dict} -> pair with top survival, then closest ratio to 1."""
    return min(results, key=lambda k: (-results[k]['survival'], abs(results[k]['disp_ratio'] - 1.0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--episodes', type=int, default=6)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be at least 1')
    env = MujocoHumanoidEnv(f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml',
                            episode_length_s=10.0, cmd_vx=CMD)
    results = {}
    for dcm, foot in itertools.product(DCM_GAINS, FOOT_GAINS):
        run = make_runner('qp', env, CMD, qp_kwargs=dict(dcm_gain=dcm, foot_gain=foot))
        r = gate([run(TUNE_SEED + i) for i in range(args.episodes)], CMD)
        results[(dcm, foot)] = r
        print(f'dcm {dcm} foot {foot}: survive {r["survival"]:.0%} disp/cmd {r["disp_ratio"]:.2f} '
              f'heading {r["max_heading_deg"]:.1f}', flush=True)
    dcm, foot = best_pair(results)
    print(f'best: --qp_dcm_gain {dcm} --qp_foot_gain {foot}')
    env.close()


if __name__ == '__main__':
    main()
