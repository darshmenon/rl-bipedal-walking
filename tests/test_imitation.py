"""No simulator stepping here: rollouts use a stand-in environment."""
import os
import sys

sys.modules['tensorflow'] = None  # see train_mujoco.py

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn as nn
from gymnasium import spaces

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.imitation.bc_dagger import actor_modules, collect, copy_actor, dagger, fit, make_student
from humanoid.mujoco_rl.mujoco_humanoid_env import MujocoHumanoidEnv, NUM_SINGLE_OBS, OBS_SCALES
from humanoid.scripts.imitate import student_matches
from humanoid.walking.heading import DYAW_OBS_INDEX, apply_heading_command

SMALL = dict(pi=[16, 8], vf=[8])


class StubEnv(gym.Env):
    observation_space = spaces.Box(-18, 18, (6,), np.float32)
    action_space = spaces.Box(-1, 1, (2,), np.float32)
    clip_actions = 1.0

    def __init__(self):
        self.actions, self.resets = [], 0

    def reset(self, *, seed=None, options=None):
        self.rng, self.count = np.random.default_rng(seed), 0
        self.resets += 1
        return self._obs(), {}

    def _obs(self):
        return self.rng.uniform(-1, 1, 6).astype(np.float32)

    def step(self, action):
        self.actions.append(np.array(action))
        self.count += 1
        return self._obs(), 0.0, self.count == 7, False, {}


def small_teacher(seed=1):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(6, 16), nn.ELU(), nn.Linear(16, 8), nn.ELU(), nn.Linear(8, 2))
    return torch.jit.trace(net.eval(), torch.zeros(1, 6))


def same_obs(env, obs):
    return obs


def outputs(model, x):
    with torch.no_grad():
        return actor_modules(model)(x)


def test_copy_actor_reproduces_the_teacher_through_predict():
    env, teacher = StubEnv(), small_teacher()
    model = make_student(env, net_arch=SMALL)
    copy_actor(model, teacher)
    x = torch.randn(20, 6)
    with torch.no_grad():
        expected = teacher(x)
    torch.testing.assert_close(outputs(model, x), expected)
    predicted = model.predict(x.numpy(), deterministic=True)[0]
    np.testing.assert_allclose(predicted, np.clip(expected.numpy(), -1, 1), rtol=1e-5)


def test_copy_actor_rejects_a_different_network():
    model = make_student(StubEnv(), net_arch=dict(pi=[16], vf=[8]))
    with pytest.raises(ValueError):
        copy_actor(model, small_teacher())


def test_collect_labels_with_the_teacher_whoever_drives():
    env, teacher = StubEnv(), small_teacher()
    model = make_student(env, net_arch=SMALL)
    for beta in (1.0, 0.0):
        env.actions = []
        obs, labels, falls = collect(env, teacher, model, 20, beta, np.random.default_rng(0), observe=same_obs)
        with torch.no_grad():
            expected = np.clip(teacher(torch.from_numpy(obs)).numpy(), -1, 1)
        np.testing.assert_allclose(labels, expected, rtol=1e-5)
        driver = expected if beta == 1.0 else model.predict(obs, deterministic=True)[0]
        np.testing.assert_allclose(np.array(env.actions), driver, rtol=1e-5)
        assert falls == 2  # the stub ends every 7 steps


def test_collect_needs_a_student_below_beta_one():
    with pytest.raises(ValueError):
        collect(StubEnv(), small_teacher(), None, 5, 0.5, np.random.default_rng(0), observe=same_obs)


def test_fit_reduces_the_loss():
    model = make_student(StubEnv(), net_arch=SMALL)
    x = np.random.default_rng(0).uniform(-1, 1, (512, 6)).astype(np.float32)
    y = np.stack([x[:, 0], -x[:, 1]], axis=1)
    history = fit(model, x, y, epochs=30, batch_size=64, lr=1e-2)
    assert history[-1] < 0.2 * history[0]


def test_dagger_aggregates_and_the_saved_student_loads(tmp_path):
    env, teacher = StubEnv(), small_teacher()
    model = make_student(env, net_arch=SMALL)
    records = dagger(env, teacher, model, rounds=3, first_steps=64, round_steps=32, epochs=1, observe=same_obs)
    assert [r['samples'] for r in records] == [64, 96, 128]
    model.save(tmp_path / 'student')
    loaded = type(model).load(tmp_path / 'student', env=env, device='cpu')
    x = torch.randn(4, 6)
    torch.testing.assert_close(outputs(loaded, x), outputs(model, x))


def test_heading_command_updates_only_the_newest_frame():
    env = MujocoHumanoidEnv(f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml')
    obs, _ = env.reset(seed=0)
    yaw = 0.4
    env.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    new = apply_heading_command(env, obs)
    index = len(obs) - NUM_SINGLE_OBS + DYAW_OBS_INDEX
    assert env.cmd_dyaw == pytest.approx(-0.2)
    assert new[index] == pytest.approx(-0.2)
    assert env.hist_obs[-1][DYAW_OBS_INDEX] == pytest.approx(-0.2)
    np.testing.assert_array_equal(np.delete(new, index), np.delete(obs, index))
    env.close()


def test_student_gate():
    teacher = dict(survival=1.0, disp_ratio=0.94, max_heading_deg=3.0)
    assert student_matches(teacher, dict(teacher, disp_ratio=0.86))
    assert not student_matches(teacher, dict(teacher, disp_ratio=0.80))
    assert not student_matches(teacher, dict(teacher, survival=0.9))
    assert not student_matches(teacher, dict(teacher, max_heading_deg=8.0))


def test_example_policy_copies_exactly():
    path = f'{LEGGED_GYM_ROOT_DIR}/logs/XBot_ppo/exported/policies/policy_example.pt'
    if not os.path.exists(path):
        pytest.skip('example policy not present')
    teacher = torch.jit.load(path, map_location='cpu').eval()
    env = MujocoHumanoidEnv(f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml')
    model = make_student(env)
    copy_actor(model, teacher)
    x = torch.randn(8, env.observation_space.shape[0])
    with torch.no_grad():
        torch.testing.assert_close(outputs(model, x), teacher(x))
    env.close()


def test_heading_hold_wrapper_commands_a_yaw_correction_every_step():
    from humanoid.walking.heading import HeadingHold
    env = HeadingHold(MujocoHumanoidEnv(f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml'))
    obs, _ = env.reset(seed=0)
    base = env.unwrapped
    base.data.qpos[3:7] = [np.cos(0.2), 0, 0, np.sin(0.2)]  # yaw 0.4
    obs, *_ = env.step(np.zeros(12, np.float32))
    assert base.cmd_dyaw < 0
    assert obs[-NUM_SINGLE_OBS + DYAW_OBS_INDEX] == pytest.approx(base.cmd_dyaw * OBS_SCALES['ang_vel'])
    env.close()
