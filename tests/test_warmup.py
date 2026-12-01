"""Stand-in environment only, no simulator stepping."""
import sys

sys.modules['tensorflow'] = None  # see train_mujoco.py

import torch

from humanoid.imitation.bc_dagger import make_student
from humanoid.imitation.warmup import FreezeActor, actor_parameters
from tests.test_imitation import SMALL, StubEnv


def snapshot(params):
    return [p.detach().clone() for p in params]


def changed(before, params):
    return any(not torch.equal(a, b) for a, b in zip(before, params))


def critic_parameters(model):
    return [*model.policy.mlp_extractor.value_net.parameters(), *model.policy.value_net.parameters()]


def test_actor_is_fixed_during_warmup_and_released_after():
    model = make_student(StubEnv(), net_arch=SMALL)
    actor, critic = actor_parameters(model.policy), critic_parameters(model)
    a0, c0 = snapshot(actor), snapshot(critic)
    model.learn(total_timesteps=400, callback=FreezeActor(10 ** 9))
    assert not changed(a0, actor)
    assert changed(c0, critic)
    assert all(p.requires_grad for p in actor_parameters(model.policy)) is False

    model.learn(total_timesteps=400, callback=FreezeActor(0))
    assert changed(a0, actor)


def test_actor_is_released_once_the_warmup_steps_are_done():
    model = make_student(StubEnv(), net_arch=SMALL)
    callback = FreezeActor(200)
    model.learn(total_timesteps=600, callback=callback)
    assert not callback.frozen
    assert all(p.requires_grad for p in actor_parameters(model.policy))
