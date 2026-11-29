import numpy as np
import pytest

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import MujocoHumanoidEnv
from humanoid.walking.stabiliser import ANKLE_PITCH, ANKLE_ROLL, StandingStabiliser

XML_PATH = f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml'


@pytest.fixture(scope='module')
def env():
    e = MujocoHumanoidEnv(XML_PATH, episode_length_s=8.0, cmd_vx=0.0)
    yield e
    e.close()


def test_offsets_respect_the_mirrored_ankle_axes(env):
    st = StandingStabiliser(env.model, gravity_scale=0.0)
    np.testing.assert_allclose(st.offsets(0, 0, 0, 0), 0.0)
    pitch = st.offsets(0.0, 0.1, 0.0, 0.0)
    assert pitch[ANKLE_PITCH[0]] > 0 > pitch[ANKLE_PITCH[1]]
    assert np.count_nonzero(pitch) == 2
    roll = st.offsets(0.1, 0.0, 0.0, 0.0)
    assert np.all(roll[ANKLE_ROLL] > 0) and np.count_nonzero(roll) == 2


def stand(env, controller, seed):
    env.reset(seed=seed)
    terminated = truncated = False
    while not (terminated or truncated):
        _, _, terminated, truncated, _ = env.step(controller())
    return not terminated


@pytest.mark.parametrize('seed', [0, 1])
def test_zero_action_falls_and_the_stabiliser_stands(env, seed):
    st = StandingStabiliser(env.model)
    assert not stand(env, lambda: np.zeros(12, np.float32), seed)
    assert stand(env, lambda: st.add(env, np.zeros(12)), seed)
