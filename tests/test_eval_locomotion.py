import numpy as np

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import MujocoHumanoidEnv
from humanoid.scripts.eval_locomotion import (
    PUSH_DURATION_S, PUSH_START_S, PushedWalker, push_force, push_passes, pushed_controller, verdict)

GOOD = dict(passed=True)
BAD = dict(passed=False)
ALL_UP = dict(forward=5, back=5, left=5, right=5)


def test_push_force_window_and_direction():
    assert push_force('back', 50, PUSH_START_S - 0.01).tolist() == [0, 0]
    assert push_force('back', 50, PUSH_START_S).tolist() == [-50, 0]
    assert push_force('left', 50, PUSH_START_S + 0.05).tolist() == [0, 50]
    assert push_force('right', 50, PUSH_START_S + PUSH_DURATION_S).tolist() == [0, 0]


def test_push_rule_needs_80_percent_in_every_direction():
    assert push_passes(ALL_UP, 5)
    assert push_passes(dict(ALL_UP, left=4), 5)
    assert not push_passes(dict(ALL_UP, left=3), 5)


def test_verdict_needs_gates_and_pushes():
    assert verdict([GOOD, GOOD], ALL_UP, 5)
    assert not verdict([GOOD, BAD], ALL_UP, 5)
    assert not verdict([GOOD], dict(ALL_UP, back=0), 5)


def test_wrappers_apply_the_force_in_the_window_and_delegate():
    env = MujocoHumanoidEnv(f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml')
    env.reset(seed=0)
    seen = []

    def controller(e, obs):
        seen.append(e.data.xfrc_applied[e.base_bid, :2].copy())
        return np.zeros(12, np.float32), None, None
    wrapped = pushed_controller(controller, 'forward', 40)
    env.count = int(PUSH_START_S / (env.sim_dt * env.decimation)) + 1
    wrapped(env, None)
    env.count = 0
    wrapped(env, None)
    assert seen[0].tolist() == [40, 0] and seen[1].tolist() == [0, 0]

    class Walker:
        resets = 0

        def reset(self):
            self.resets += 1

        def torques(self, data, t):
            return data.xfrc_applied[env.base_bid, :2].copy()
    walker = Walker()
    pushed = PushedWalker(walker, env, 'left', 30)
    pushed.reset()
    assert walker.resets == 1
    assert pushed.torques(env.data, PUSH_START_S + 0.01).tolist() == [0, 30]
    assert pushed.torques(env.data, 0.0).tolist() == [0, 0]
    env.close()


def test_tuning_picks_survival_then_distance():
    from humanoid.scripts.tune_qp_walker import best_pair
    results = {(1, 1): dict(survival=0.8, disp_ratio=1.0), (2, 1): dict(survival=1.0, disp_ratio=0.6),
               (3, 1): dict(survival=1.0, disp_ratio=0.9)}
    assert best_pair(results) == (3, 1)


def test_argument_validation_rejects_vacuous_runs(tmp_path):
    from argparse import Namespace
    from humanoid.scripts.eval_locomotion import argument_error
    ok = Namespace(controller='lipm', model=None, episodes=10, push_episodes=5, episode_length_s=10.0,
                   commands=[0.0, 0.2], seed_offset=0)
    assert argument_error(ok) is None
    assert 'episodes' in argument_error(Namespace(**dict(vars(ok), episodes=0)))
    assert 'seed_offset' in argument_error(Namespace(**dict(vars(ok), seed_offset=-1)))
    assert 'push_episodes' in argument_error(Namespace(**dict(vars(ok), push_episodes=-1)))
    assert 'episode_length_s' in argument_error(Namespace(**dict(vars(ok), episode_length_s=3.0)))
    assert '--model' in argument_error(Namespace(**dict(vars(ok), controller='policy')))
    assert 'none.pt' in argument_error(Namespace(**dict(vars(ok), controller='policy', model=str(tmp_path / 'none.pt'))))


def test_gate_refuses_an_empty_episode_list():
    from humanoid.scripts.eval_walker import gate
    import pytest
    with pytest.raises(ValueError):
        gate([], 0.2)
