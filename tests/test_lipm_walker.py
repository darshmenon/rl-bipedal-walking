import mujoco
import numpy as np
import pytest

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import ACTION_SCALE, CLIP_ACTIONS
from humanoid.scripts.eval_walker import gate
from humanoid.walking.lipm_walker import GaitPlan, LipmWalker

XML_PATH = f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml'


@pytest.fixture(scope='module')
def model():
    return mujoco.MjModel.from_xml_path(XML_PATH)


def plan(speed):
    return GaitPlan(speed, com_height=0.75, half_width=0.117)


@pytest.mark.parametrize('speed', [-0.2, 0.0, 0.2])
def test_com_satisfies_pendulum_equation(speed):
    p, dt = plan(speed), 0.001
    t = np.arange(0.0, 2 * p.cycle_time, 0.005)
    acc = np.array([(p.com_velocity(s + dt) - p.com_velocity(s - dt)) / (2 * dt) for s in t])
    com = np.array([p.com(s) for s in t])
    zmp = np.array([p.zmp(s) for s in t])
    np.testing.assert_allclose(com - acc / p.omega0 ** 2, zmp, atol=0.006)


def test_com_is_continuous_periodic_and_between_the_feet():
    p = plan(0.2)
    t = np.arange(0.0, p.cycle_time, 0.001)
    com = np.array([p.com(s) for s in t])
    assert np.abs(np.diff(com, axis=0)).max() < 0.002
    np.testing.assert_allclose(p.com(0.1 + p.cycle_time) - p.com(0.1), [0.2 * p.cycle_time, 0.0], atol=1e-9)
    assert np.abs(com[:, 1]).max() < p.half_width
    assert com[t < p.half, 1].mean() > 0 > com[t >= p.half, 1].mean()  # leans over the stance foot


def test_planted_feet_do_not_move_and_swing_foot_is_continuous():
    p = plan(0.2)
    previous, previous_swing = p.feet(0.0)[:2]
    for t in np.arange(0.001, 3 * p.cycle_time, 0.001):
        feet, swing, _ = p.feet(t)
        move = np.linalg.norm(feet - previous, axis=1)
        assert move.max() < 0.005
        for foot in range(2):
            if foot != swing and foot != previous_swing:
                assert move[foot] < 1e-9
        previous, previous_swing = feet, swing


@pytest.mark.parametrize('speed', [-0.2, 0.0, 0.2, 0.4])
def test_ik_reaches_targets_within_joint_limits(model, speed):
    walker = LipmWalker(model, speed)
    for t in np.arange(0.0, 3.0, 0.01):
        action, q, errors = walker.action(t)
        assert errors.max() < 0.005
        assert np.all(q >= walker.ik.range[:, 0] - 1e-9) and np.all(q <= walker.ik.range[:, 1] + 1e-9)
        assert np.abs(q / ACTION_SCALE).max() <= CLIP_ACTIONS
        np.testing.assert_allclose(action, q / ACTION_SCALE, atol=1e-5)


def test_standing_before_the_gait_starts(model):
    walker = LipmWalker(model, 0.2)
    action, _, _ = walker.action(0.0)
    np.testing.assert_allclose(action, 0.0, atol=1e-3)


def test_capture_gain_moves_only_the_swing_foot_along_the_velocity_error(model):
    walker = LipmWalker(model, 0.0, capture_gain=1.0)
    t = walker.settle_time + 2 * walker.plan.cycle_time + 0.25
    swing = walker.plan.feet(t - walker.settle_time)[1]
    assert swing is not None
    nominal = walker.targets(t)
    pushed = walker.targets(t, com_vel=walker.plan.com_velocity(t - walker.settle_time) + [0.3, 0.0])
    assert pushed[swing, 0] > nominal[swing, 0]
    np.testing.assert_allclose(pushed[1 - swing], nominal[1 - swing])


def episode(**kw):
    return dict(dict(fell=False, alive_s=10.0, dx=2.0, heading_deg=3.0), **kw)


def test_gate():
    assert gate([episode()] * 10, 0.2)['passed']
    assert gate([episode()] * 8 + [episode(fell=True)] * 2, 0.2)['passed']
    assert not gate([episode()] * 7 + [episode(fell=True)] * 3, 0.2)['passed']
    assert not gate([episode(dx=1.0)] * 10, 0.2)['passed']
    assert not gate([episode(heading_deg=-20.0)] * 10, 0.2)['passed']
    assert gate([episode(dx=0.3)] * 10, 0.0)['passed']
    assert not gate([episode(fell=True)] * 10, 0.0)['passed']
