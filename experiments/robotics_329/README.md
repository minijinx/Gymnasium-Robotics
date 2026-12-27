# PPO rollouts for MaMuJoCo

| Environment | Policy | Mean team return | Preview |
| --- | --- | ---: | --- |
| ManySegmentSwimmer (2x3) | Reflection-symmetric actor | [517.12](results/swimmer.csv) | ![Swimmer moving forward](clips/many_segment_swimmer.gif) |
| CoupledHalfCheetah (1p1) | Shared actor with relative speed feedback | [5327.30](results/cheetahs.csv) | ![Two cheetahs running side by side](clips/coupled_half_cheetah.gif) |

Both policies use PPO on the joint environment. The swimmer learns a symmetric stroke after a warm-up. The cheetahs learn to run upright, then to keep pace and limit stretching during starts.

Evaluation uses the original rewards for 1,000 steps per seed (10000–10019). The GIFs show deterministic rollouts from seed 329 at simulation speed.

## Replay

Run from the repository root with Python 3.12.

```sh
python -m pip install -e . mujoco==3.5.0 gymnasium==1.4.0 pettingzoo==1.28.0 numpy==2.2.6 pillow==13.0.0
cd experiments/robotics_329
python rollout.py replay
```

## Train

```sh
python -m pip install stable-baselines3==2.9.2 torch==2.14.1
python train_swimmer.py trained
python train_cheetahs.py trained
python rollout.py new-replay --models trained
```

The included NPZ files contain just the final actors and observation statistics. Retraining can vary across platforms.
