"""Train the reflection-symmetric ManySegmentSwimmer PPO policy."""
import argparse
from copy import deepcopy
from io import BytesIO
from math import cos, radians
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rollout import make, predict
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

REFLECT = -np.ones(16, dtype=np.float32)
REFLECT[7] = 1.0  # Forward velocity is invariant under reflection.


class _Warmup(gym.Wrapper):
    def step(self, action):
        obs, reward, stop, timeout, info = self.env.step(action)
        yaw, angle = self.unwrapped.data.qpos[2:4]
        bend = max(0.0, abs(angle) - radians(50))
        heading = max(0.0, cos(radians(45)) - cos(yaw))
        return (
            obs,
            float(reward - 0.50 * bend**2 - 0.20 * heading**2),
            stop,
            timeout,
            info,
        )


class _MirrorExtractor(MlpExtractor):
    def forward_actor(self, features):
        both = torch.cat([features, features * self.reflect], dim=0)
        right, left = self.policy_net(both).chunk(2, dim=0)
        return (right - left) * 0.5


class _MirrorPolicy(ActorCriticPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = _MirrorExtractor(
            self.features_dim, self.net_arch, self.activation_fn, self.device
        )
        self.mlp_extractor.register_buffer(
            "reflect", torch.from_numpy(REFLECT), persistent=False
        )

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net.bias.requires_grad_(False)
        torch.nn.init.zeros_(self.action_net.bias)


def _export(model, norm):
    mlp = model.policy.mlp_extractor.policy_net
    a, b, c = [
        m.weight.detach().numpy() for m in (mlp[0], mlp[2], model.policy.action_net)
    ]
    zeros = np.zeros_like(b)
    w = dict(
        ppo=True,
        steps=model.num_timesteps,
        mean=norm.obs_rms.mean.copy(),
        var=norm.obs_rms.var.copy(),
        W0=np.vstack((a, a * REFLECT)),
        b0=np.tile(mlp[0].bias.detach().numpy(), 2),
        W1=np.block([[b, zeros], [zeros, b]]),
        b1=np.tile(mlp[2].bias.detach().numpy(), 2),
        W2=np.hstack((0.5 * c, -0.5 * c)),
        b2=np.zeros(c.shape[0], dtype=np.float32),
    )
    for obs in np.random.default_rng(4).normal(size=(32, 16)):
        action = predict(w, obs)
        ref = model.predict(norm.normalize_obs(obs), deterministic=True)[0]
        np.testing.assert_allclose(action, ref, atol=2e-5)
        np.testing.assert_allclose(action, -predict(w, obs * REFLECT), atol=2e-5)
    return w


def train(lengths=(131072, 262144, 131072)):
    """Warm up with a heading cost, then enforce reflection symmetry."""
    torch.set_num_threads(1)
    for phase, steps in enumerate(lengths):

        def build():
            env = make("swimmer").single_agent_env
            return _Warmup(env) if phase < 2 else env

        vec = DummyVecEnv([build] * 8)
        if phase == 0:
            norm = VecNormalize(vec)
            model = PPO(
                "MlpPolicy",
                norm,
                n_steps=256,
                batch_size=128,
                n_epochs=10,
                learning_rate=3e-4,
                policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.35),
                seed=329,
                device="cpu",
            )
        else:
            norm.close()
            norm = deepcopy(norm)
            norm.set_venv(vec)
            checkpoint = BytesIO()
            model.save(checkpoint)
            checkpoint.seek(0)
            options = {"policy_class": _MirrorPolicy} if phase == 2 else {}
            model = PPO.load(checkpoint, env=norm, device="cpu", custom_objects=options)
        if phase == 2:
            norm.training = False
            old = norm.obs_rms.mean.copy()
            norm.obs_rms.mean[REFLECT < 0] = 0.0
            shift = (norm.obs_rms.mean - old) / np.sqrt(norm.obs_rms.var + 1e-8)
            mlp = model.policy.mlp_extractor
            with torch.no_grad():
                for layer in (mlp.policy_net[0], mlp.value_net[0]):
                    layer.bias.add_(
                        layer.weight @ torch.tensor(shift, dtype=torch.float32)
                    )
                model.policy.action_net.bias.zero_()
        model.learn(total_timesteps=steps, reset_num_timesteps=False)
        print("Swimmer steps", model.num_timesteps, flush=True)
    norm.close()
    return _export(model, norm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "swimmer.npz", **train())
