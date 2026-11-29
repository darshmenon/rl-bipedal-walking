import mujoco
import numpy as np
import pytest

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import MujocoHumanoidEnv

pytest.importorskip('osqp')
from humanoid.scripts.eval_walker import gate, run_torque_episode  # noqa: E402
from humanoid.walking.qp_walker import QPWalker  # noqa: E402

XML_PATH = f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml'


@pytest.fixture(scope='module')
def model():
    return mujoco.MjModel.from_xml_path(XML_PATH)


@pytest.mark.parametrize('speed', [0.0, 0.2])
def test_reference_starts_at_rest_and_follows_the_pendulum(model, speed):
    w = QPWalker(model, speed, horizon=8.0)
    start, _, _ = w.com_reference(-w.settle_time)
    np.testing.assert_allclose(start, [w.com0[0], 0.0], atol=1e-2)
    omega, dt = w.plan.omega0, 0.002
    for tau in np.arange(0.0, 5.0, 0.05):
        com, xi, zmp = w.com_reference(tau)
        vel = (w.com_reference(tau + dt)[0] - w.com_reference(tau - dt)[0]) / (2 * dt)
        np.testing.assert_allclose(com + vel / omega, xi, atol=0.004)
        assert abs(com[1]) < w.half_width
    travelled = w.com_reference(5.0)[0][0] - w.com_reference(3.0)[0][0]
    assert travelled == pytest.approx(2.0 * speed, abs=0.03)


def test_weight_moves_towards_the_first_stance_foot_before_it_lifts(model):
    w = QPWalker(model, 0.0, horizon=4.0)
    assert w.com_reference(w.plan.ds)[0][1] > 0.01  # left stance first, left is +y


def test_swing_reference_lifts_one_foot_and_lands_on_the_ground(model):
    w = QPWalker(model, 0.2, horizon=4.0)
    assert w.swing_reference(0.0)[0] is None
    foot, position, progress = w.swing_reference(w.plan.ds + (w.plan.half - w.plan.ds) / 2)
    assert foot == 1 and progress == pytest.approx(0.5)
    assert position[2] - w.ankle0[1, 2] == pytest.approx(w.plan.step_height)
    _, position, _ = w.swing_reference(w.plan.half - 1e-6)
    assert position[2] == pytest.approx(w.ankle0[1, 2], abs=1e-6)


def test_torques_respect_the_env_limits(model):
    env = MujocoHumanoidEnv(XML_PATH)
    w = QPWalker(env.model, 0.2, horizon=4.0)
    env.reset(seed=0)
    for t in (0.0, 1.2):
        tau = w.torques(env.data, t)
        assert np.all(np.abs(tau) <= w.tau_limit + 1e-9)
    env.close()


@pytest.mark.parametrize('speed', [0.0, 0.2])
def test_walks_for_five_seconds(speed):
    env = MujocoHumanoidEnv(XML_PATH, episode_length_s=5.0, cmd_vx=speed)
    episode = run_torque_episode(env, QPWalker(env.model, speed, horizon=8.0), seed=300)
    assert not episode['fell'] and abs(episode['heading_deg']) < 15.0
    if speed:
        assert episode['dx'] > 0.5 * speed * 5.0
    assert gate([episode], 0.0)['passed']
    env.close()
