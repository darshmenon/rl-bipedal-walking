"""
Imitate a teacher policy with an SB3 PPO actor, so the result can be resumed by
humanoid/scripts/train_mujoco.py.

Two routes:
  copy_actor  If the teacher is a plain Linear/activation stack with the same
              layer sizes (policy_example.pt is), copy its weights. Exact, needs
              no data.
  dagger      Behaviour cloning on teacher rollouts (round 0), then DAgger
              rounds where the student drives and the teacher labels.
"""
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO

from humanoid.walking.heading import apply_heading_command

NET_ARCH = dict(pi=[512, 256, 128], vf=[768, 256, 128])  # as in train_mujoco.py
LOG_STD_INIT = -2.3  # action std ~0.1, so later PPO exploration does not swamp the cloned gait


def make_student(env, net_arch=None, seed=0):
    """A PPO model with train_mujoco.py's hyperparameters and an ELU network."""
    return PPO(
        'MlpPolicy', env,
        policy_kwargs=dict(net_arch=net_arch or NET_ARCH, activation_fn=nn.ELU, log_std_init=LOG_STD_INIT),
        learning_rate=1e-4, gamma=0.994, gae_lambda=0.9, clip_range=0.2, target_kl=0.02,
        ent_coef=0.001, n_steps=200, batch_size=200, n_epochs=5, seed=seed, device='cpu',
    )


def actor_modules(model):
    return nn.Sequential(*model.policy.mlp_extractor.policy_net, model.policy.action_net)


def copy_actor(model, teacher):
    """
    Copy a TorchScript teacher's weights into the student actor. Raises
    ValueError if the layer types or shapes differ.
    """
    student = list(actor_modules(model))
    source = [m for _, m in teacher.named_children()]
    kinds = [type(m).__name__ for m in student]
    source_kinds = [getattr(m, 'original_name', type(m).__name__) for m in source]
    if kinds != source_kinds:
        raise ValueError(f'layer types differ: student {kinds}, teacher {source_kinds}')
    with torch.no_grad():
        for dst, src in zip(student, source):
            if isinstance(dst, nn.Linear):
                if dst.weight.shape != src.weight.shape:
                    raise ValueError(f'shape differs: {tuple(dst.weight.shape)} vs {tuple(src.weight.shape)}')
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)


def teacher_labels(teacher, obs, clip_actions):
    with torch.no_grad():
        action = teacher(torch.from_numpy(obs[None]))[0].numpy()
    return np.clip(action, -clip_actions, clip_actions).astype(np.float32)


def collect(env, teacher, student, steps, beta, rng, observe=apply_heading_command):
    """
    Roll out for `steps` control steps. Each step the teacher acts with
    probability beta, otherwise the student; the label is always the teacher's.
    student may be None when beta is 1. Returns (obs, labels, falls).
    """
    if student is None and beta < 1.0:
        raise ValueError('a student is needed when beta < 1')
    observations = np.empty((steps,) + env.observation_space.shape, dtype=np.float32)
    labels = np.empty((steps,) + env.action_space.shape, dtype=np.float32)
    falls = 0
    obs, _ = env.reset(seed=int(rng.integers(2 ** 31)))
    for i in range(steps):
        obs = observe(env, obs)
        observations[i] = obs
        labels[i] = teacher_labels(teacher, obs, env.clip_actions)
        if rng.random() < beta:
            action = labels[i]
        else:
            action = student.predict(obs, deterministic=True)[0]
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            falls += int(terminated)
            obs, _ = env.reset(seed=int(rng.integers(2 ** 31)))
    return observations, labels, falls


def fit(model, observations, labels, epochs=20, batch_size=512, lr=1e-3, seed=0):
    """Regress the student actor onto the labels (MSE). Returns the per-epoch loss."""
    actor = actor_modules(model).train()
    optimiser = torch.optim.Adam(actor.parameters(), lr=lr)
    x, y = torch.from_numpy(observations), torch.from_numpy(labels)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(x), generator=generator).split(batch_size):
            loss = nn.functional.mse_loss(actor(x[idx]), y[idx])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(idx)
        history.append(total / len(x))
    return history


def dagger(env, teacher, model, rounds=5, first_steps=200_000, round_steps=50_000,
           epochs=20, seed=0, on_round=None, **collect_kwargs):
    """
    Round 0 is behaviour cloning on pure teacher data; later rounds let the
    student drive and aggregate the new labels. Returns one record per round.
    """
    rng = np.random.default_rng(seed)
    observations, labels, records = None, None, []
    for i in range(rounds):
        new_obs, new_labels, falls = collect(
            env, teacher, model, first_steps if i == 0 else round_steps,
            1.0 if i == 0 else 0.0, rng, **collect_kwargs)
        observations = new_obs if i == 0 else np.concatenate([observations, new_obs])
        labels = new_labels if i == 0 else np.concatenate([labels, new_labels])
        loss = fit(model, observations, labels, epochs=epochs, seed=seed + i)
        records.append(dict(round=i, samples=len(observations), falls=falls, loss=loss[-1]))
        if on_round:
            on_round(model, records[-1])
    return records
