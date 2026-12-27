"""Train CoupledHalfCheetah with a shared actor and a centralized value function."""
import argparse
from io import BytesIO
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rollout import make, predict
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch import nn

SELF = np.array([np.r_[0:8, 16:25, 34:36, 38:40], np.r_[8:16, 25:34, 36:38, 38:40]])
SWAP = np.r_[8:16, 0:8, 25:34, 16:25, 36:38, 34:36, 38:40]

LENGTHS = (753664, 262144, 393216, 327680, 229376)
SEEDS = (329, 330, 331, 332, 3329)
RATES = (3e-4, 2.2e-4, 2.2e-4, 2.5e-4, 1.9e-4)


class _TrainingReward(gym.Wrapper):
    def __init__(self, env, stage):
        super().__init__(env)
        self.stage = stage
        self.margin = 0.05 if stage >= 3 else 0.15

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.n = 0
        self.dv = 0.0
        q = self.unwrapped.data.qpos
        self.prev = max(abs(q[0] - q[9]) - self.margin, 0.0) ** 2
        return obs, info

    def step(self, action):
        obs, r, done, trunc, info = self.env.step(action)
        self.n += 1
        a, b = obs[1], obs[9]
        pitch = max(abs(a), abs(b))
        fall = pitch > 1.25
        r -= 0.15 * (a * a + b * b) + (2.0 if fall else 0.0)
        done = bool(done or fall)
        if self.stage == 0:
            return obs, float(r), done, trunc, info
        gap = abs(info["x_position1"] - info["x_position2"])
        g = max(gap - self.margin, 0.0)
        alpha = 0.22 if self.stage < 3 else 0.28
        self.dv += alpha * (info["x_velocity1"] - info["x_velocity2"] - self.dv)
        if self.stage < 3:
            r -= (
                1.55 * g * g
                + 0.22 * max(abs(self.dv) - 0.30, 0.0) ** 2
                + 1.8 * max(obs[38] - 2.3, 0.0) ** 2
            )
        else:
            pull = 4.0 * max(obs[38] - 2.10, 0.0) ** 2
            if self.stage == 3:
                pos = 2.0 * g + 7.5 * g * g
                speed = 0.58 * max(abs(self.dv) - 0.15, 0.0) ** 2
                start = 1.0 + 0.6 * max(0.0, 1.0 - self.n / 100.0)
            else:
                r -= 9.0 * max(pitch - 0.50, 0.0) ** 2 + (12.0 if done else 0.0)
                pos = 3.5 * g + 12.0 * g * g
                speed = 0.8 * max(abs(self.dv) - 0.12, 0.0) ** 2
                start = 1.0 + 1.2 * max(0.0, 1.0 - self.n / 80.0)
            r -= min(24.0, start * (pos + speed) + pull)
        if self.stage >= 2:
            r += (8.0 if self.stage == 2 else 12.0) * (
                self.prev - (0.0 if done else 0.99 * g * g)
            )
            self.prev = g * g
        return obs, float(r), done, trunc, info


class _PairedNorm(VecNormalize):
    def moments(self):
        m, v = self.obs_rms.mean, self.obs_rms.var
        mean = 0.5 * (m + m[SWAP])
        variance = 0.5 * (v + v[SWAP]) + 0.25 * (m - m[SWAP]) ** 2
        return mean, variance

    def normalize_obs(self, obs):
        mean, var = self.moments()
        return np.clip((obs - mean) / np.sqrt(var + self.epsilon), -10, 10).astype(
            np.float32
        )


class _SharedActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("indices", torch.tensor(SELF, dtype=torch.long))
        self.policy = nn.Sequential(
            nn.Linear(21, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 6)
        )
        for i, gain in ((0, np.sqrt(2)), (2, np.sqrt(2)), (4, 0.01)):
            nn.init.orthogonal_(self.policy[i].weight, gain)
            nn.init.zeros_(self.policy[i].bias)

    def forward(self, x):
        return self.policy(x[:, self.indices]).flatten(1)


class _PairPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.mlp_extractor.policy_net = nn.Identity()
        self.action_net = _SharedActor()
        self.log_std = nn.Parameter(torch.full((6,), self.log_std_init))
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_action_dist_from_latent(self, latent_pi):
        return self.action_dist.proba_distribution(
            self.action_net(latent_pi), self.log_std.repeat(2)
        )


class _RelativeActor(torch.nn.Module):
    """Same actor on both sides, with one extra input, own minus partner speed."""

    def __init__(self, original):
        super().__init__()
        self.policy = original.policy
        pick = np.eye(40, dtype=np.float32)[SELF]
        dv = (pick[:, 8] - pick[::-1, 8]) * 2.0
        self.register_buffer(
            "pick", torch.from_numpy(np.concatenate((pick, dv[:, None]), 1))
        )
        old = self.policy[0]
        extended = torch.nn.Linear(22, 64)
        with torch.no_grad():
            extended.weight[:, :21].copy_(old.weight)
            extended.bias.copy_(old.bias)
            extended.weight[:, 21].zero_()
        self.policy[0] = extended

    def forward(self, x):
        return self.policy((x @ self.pick.flatten(0, 1).T).reshape(-1, 2, 22)).flatten(
            1
        )


class _RelativePolicy(_PairPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = _RelativeActor(self.action_net)
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )


def _export(model, norm):
    net = model.policy.action_net
    layers = net.policy
    pick = (
        net.pick.numpy() if hasattr(net, "pick") else np.eye(40, dtype=np.float32)[SELF]
    )
    mean, var = norm.moments()
    w = dict(mean=mean, var=var, steps=model.num_timesteps, ppo=True)
    for i, layer in enumerate((layers[0], layers[2], layers[4])):
        matrix = layer.weight.detach().numpy()
        if i == 0:
            w["W0"] = np.vstack([matrix @ side for side in pick])
        else:
            w[f"W{i}"] = np.kron(np.eye(2, dtype=np.float32), matrix)
        w[f"b{i}"] = np.tile(layer.bias.detach().numpy(), 2)
    for z in np.random.default_rng(329).normal(size=(32, 40)):
        x = mean + z * np.sqrt(var)
        ref = model.predict(norm.normalize_obs(x), deterministic=True)[0]
        y = predict(w, x)
        np.testing.assert_allclose(y, ref, atol=2e-5)
        np.testing.assert_allclose(predict(w, x[SWAP]), np.roll(y, 6), atol=2e-5)
    return w


def _make_training_env(stage, i):
    env = _TrainingReward(make("cheetahs").single_agent_env, stage)
    if stage >= 3 and i < 3:
        return gym.wrappers.TimeLimit(env, 120 if stage == 3 else 72)
    return env


def _build_model(stage, norm, previous, actor):
    seed, rate = SEEDS[stage], RATES[stage]
    if stage < 3:
        model = PPO(
            _PairPolicy,
            norm,
            n_steps=256,
            n_epochs=8 if stage else 10,
            batch_size=128,
            learning_rate=rate,
            seed=seed,
            device="cpu",
            clip_range=0.18 if stage else 0.2,
            policy_kwargs=dict(
                net_arch=dict(pi=[], vf=[128, 128]),
                log_std_init=-1.05 if stage else -0.45,
            ),
        )
    else:
        buf = BytesIO()
        previous.save(buf)
        buf.seek(0)
        model = PPO.load(buf, env=norm, device="cpu", learning_rate=rate, seed=seed)
        model.set_random_seed(seed)
    if stage == 0:
        return model
    norm.training = False
    norm.obs_rms.mean[:] = actor["mean"]
    norm.obs_rms.var[:] = actor["var"]
    norm.ret_rms.var = np.array(25.0**2)
    p = model.policy
    if stage < 3:
        norm.obs_rms.var[[34, 36]] = 0.22**2
        scale = np.sqrt((norm.obs_rms.var + 1e-8) / (actor["var"] + 1e-8))
        with torch.no_grad():
            for i, layer in enumerate(p.action_net.policy[::2]):
                out, n = layer.weight.shape
                w = actor[f"W{i}"][:out, :n]
                if i == 0:
                    w = (actor["W0"][:out] * scale)[:, SELF[0]]
                layer.weight.copy_(torch.as_tensor(w))
                layer.bias.copy_(torch.as_tensor(actor[f"b{i}"][:out]))
        if stage == 2:
            p.action_net = _RelativeActor(p.action_net)
            model.policy_class = _RelativePolicy
    else:
        # Rescale the gap and relative speed inputs without changing the initial actions.
        with torch.no_grad():
            factors = (2.5, 1.8) if stage == 3 else (1.25, 1.2)
            for index, factor in zip((17, 21), factors):
                p.action_net.pick[:, index, :].mul_(factor)
                p.action_net.policy[0].weight[:, index].div_(factor)
            p.log_std.fill_(-1.45 if stage == 3 else -1.65)
    p.optimizer = p.optimizer_class(p.parameters(), lr=rate, **p.optimizer_kwargs)
    return model


def train(lengths=LENGTHS):
    """Train the shared policy from upright running through coordinated starts."""
    torch.set_num_threads(1)
    model = actor = None
    for stage, steps in enumerate(lengths):
        vec = DummyVecEnv([lambda i=i: _make_training_env(stage, i) for i in range(8)])
        norm = _PairedNorm(vec)
        model = _build_model(stage, norm, model, actor)
        model.learn(total_timesteps=steps, reset_num_timesteps=stage >= 3)
        actor = _export(model, norm)
        norm.close()
        print("Cheetah steps", sum(lengths[: stage + 1]), flush=True)
    actor["base_steps"] = sum(lengths[:-1])
    return actor


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "cheetahs.npz", **train())
