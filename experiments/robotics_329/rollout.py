"""Evaluate the two PPO policies and render the documentation clips."""
import argparse
import csv
import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import pettingzoo
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]

# MuJoCo 3.5 on Windows needs an ASCII path for the XML files.
if os.name == "nt" and not str(REPO).isascii():
    scratch = tempfile.TemporaryDirectory()
    package = Path(scratch.name) / "gymnasium_robotics"
    assets = Path("envs/multiagent_mujoco/assets")
    shutil.copytree(
        REPO / package.name,
        package,
        ignore=shutil.ignore_patterns("assets", "__pycache__"),
    )
    shutil.copytree(REPO / package.name / assets, package / assets)
    sys.path.insert(0, scratch.name)
else:
    sys.path.insert(0, str(REPO))

importlib.import_module("gymnasium_robotics")

TASKS = {
    "swimmer": ("ManySegmentSwimmer", "2x3", "many_segment_swimmer.gif"),
    "cheetahs": ("CoupledHalfCheetah", "1p1", "coupled_half_cheetah.gif"),
}


def make(task):
    """Create the parallel MaMuJoCo environment."""
    scenario, conf, _ = TASKS[task]
    return pettingzoo.make(
        "parallel", "gymnasium_robotics/mamujoco-v1", scenario=scenario, agent_conf=conf
    ).unwrapped


def predict(w, obs):
    """Compute deterministic joint actions from the saved NumPy weights."""
    x = np.clip((obs - w["mean"]) / np.sqrt(w["var"] + 1e-8), -10, 10).astype(
        np.float32
    )
    for i in range(3):
        x = w[f"W{i}"] @ x + w[f"b{i}"]
        if i < 2:
            x = np.tanh(x)
    return np.clip(x, -1, 1)


def episode(env, w, seed, steps=1000, capture=None):
    """Run one rollout and return the seed, team return and mean displacement."""
    env.reset(seed=seed)
    sim = env.single_agent_env.unwrapped
    x = [0, 9] if sim.model.nu == 12 else [0]
    start = sim.data.qpos[x].copy()
    total = 0.0
    for i in range(steps):
        if capture is not None:
            capture(sim)
        actions = env.map_global_action_to_local_actions(predict(w, env.state()))
        _, rewards, done, truncated, _ = env.step(actions)
        total += rewards["agent_0"]
        if i + 1 < steps and (any(done.values()) or any(truncated.values())):
            raise RuntimeError(f"Early termination on seed {seed} at step {i+1}")
    return seed, total, np.mean(sim.data.qpos[x] - start)


def _film(env, task, w, path):
    swim = task == "swimmer"
    width, height, n = (270, 180, 90) if swim else (216, 144, 36)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.azimuth, camera.elevation, camera.distance = (
        (90, -63, 6.95) if swim else (122, -30, 3.8)
    )
    sim = env.single_agent_env.unwrapped
    frames = []
    with mujoco.Renderer(sim.model, height=height, width=width) as renderer:

        def capture(u):
            if swim:
                camera.lookat[:] = u.data.geom_xpos[1:].mean(0)
            else:
                camera.lookat[:] = [u.data.qpos[[0, 9]].mean(), 0, 0.34]
            renderer.update_scene(u.data, camera=camera)
            frames.append(Image.fromarray(renderer.render().copy()).quantize(colors=48))

        episode(env, w, 329, n, capture)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=round(1000 * sim.dt),
        optimize=True,
    )


def replay(task, models, output):
    """Write held-out scores and the seed 329 preview."""
    with np.load(models / f"{task}.npz", allow_pickle=False) as f:
        actor = dict(f)
    env = make(task)
    try:
        rows = [episode(env, actor, s) for s in range(10000, 10020)]
        with (output / f"{task}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seed", "team_return", "mean_dx"])
            writer.writerows(rows)
        print(task, "mean return", np.mean(rows, axis=0)[1], flush=True)
        _film(env, task, actor, output / TASKS[task][2])
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in TASKS:
        replay(name, args.models, args.output)
