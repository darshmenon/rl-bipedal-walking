import numpy as np

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import KP, RANDOMIZATION, MujocoHumanoidEnv

XML = f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml'


def test_off_by_default_leaves_the_model_nominal():
    env = MujocoHumanoidEnv(XML)
    mass, friction = env.model.body_mass.copy(), env.model.geom_friction.copy()
    for seed in range(3):
        env.reset(seed=seed)
    np.testing.assert_array_equal(env.model.body_mass, mass)
    np.testing.assert_array_equal(env.model.geom_friction, friction)
    np.testing.assert_array_equal(env.kp, KP)
    assert not env.delay
    env.close()


def test_randomization_stays_in_range_and_varies_and_is_seeded():
    env = MujocoHumanoidEnv(XML, randomize_dynamics=True)
    nominal = env._nominal['mass'].sum()
    seen = []
    for seed in range(8):
        env.reset(seed=seed)
        s = env.dynamics_scale
        for key in ('friction', 'mass', 'kp'):
            assert RANDOMIZATION[key][0] <= s[key] <= RANDOMIZATION[key][1]
        assert env.model.body_mass.sum() == np.float64(nominal * s['mass']) or \
            abs(env.model.body_mass.sum() - nominal * s['mass']) < 1e-9
        np.testing.assert_allclose(env.kp, KP * s['kp'])
        seen.append((s['mass'], env.delay))
    assert len({m for m, _ in seen}) > 1
    env.reset(seed=3)
    again = dict(env.dynamics_scale)
    env.reset(seed=3)
    assert env.dynamics_scale == again
    env.reset(seed=0)
    env.randomize_dynamics = False
    env.reset(seed=0)  # switching off restores the nominal model, nothing accumulates
    np.testing.assert_array_equal(env.model.body_mass, env._nominal['mass'])
    env.close()


def test_delay_applies_the_previous_action():
    action = np.full(12, 2.0, dtype=np.float32)
    moved = []
    for delay in (False, True):
        env = MujocoHumanoidEnv(XML)
        env.reset(seed=0)
        env.delay = delay
        env.step(action)
        moved.append(np.abs(env.data.qpos[env.joint_qpos_adr]).max())
        if delay:
            np.testing.assert_array_equal(env._delayed_action, action.astype(np.float64))
        env.close()
    assert moved[1] < 0.2 * moved[0]  # the first delayed step still holds the zero command
