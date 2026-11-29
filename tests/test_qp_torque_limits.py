import mujoco
import numpy as np
import pytest

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import JOINT_NAMES, TAU_LIMIT

pytest.importorskip('osqp')
from humanoid.wbc.qp_balance_controller import QPBalanceController  # noqa: E402

XML_PATH = f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml'


def test_qp_limits_match_the_training_env():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    controller = QPBalanceController(model)
    names = [model.joint(model.actuator_trnid[i, 0]).name for i in range(model.nu)]
    expected = np.array([TAU_LIMIT[JOINT_NAMES.index(n)] for n in names])
    np.testing.assert_allclose(controller.ctrl_hi, expected)
    np.testing.assert_allclose(controller.ctrl_lo, -expected)
