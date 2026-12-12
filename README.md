<h1 align="center">ParaMimic: Parameter-Conditioned Human Motion Generation for Humanoid Whole-Body Execution</h1>

<p align="center">
  <img src="assets/teaser.png" alt="ParaMimic overview" width="100%">
</p>

**ParaMimic** conditions a frozen text-to-motion diffusion model ([FrankenMotion](https://huggingface.co/Coral79/frankenmotion)) on a task and its exact numerical physical command through lightweight FiLM residual adapters (`3.29M` trainable parameters), removing the need for test-time gradient guidance. Trained on `1.27` hours of real and synthetic motion across 13 whole-body tasks labeled by task-specific measurement operators, it reduces nMAE by over 50% on shared tasks while generating motions in `88.2 ms` (`12.5×`–`710×` faster than guidance-based baselines).

This repository provides the full pipeline for **data preparation**, **parametric human motion generation**, **parameter-aware Unitree G1 retargeting**, and **whole-body tracking and evaluation**.

## Installation

Python 3.10+ on Linux or macOS is supported (tracker GPU training requires Linux + CUDA). Install the editable package and only the optional stages you need (equivalent `requirements*.txt` files are also provided):

```bash
# Core: data preparation, human motion adapter training & inference
pip install -e .

# Optional: Unitree G1 retargeting (GMR + Ground + PA)
# Default native PA also requires a C++17 compiler and Eigen3 headers (or pass pa=lbfgsb for pure Python)
pip install -e ".[retarget]"

# Optional: G1 tracker reference export & CPU MuJoCo tracking / evaluation
pip install -e ".[tracking]"

# Optional: G1 tracker GPU training & TorchScript actor export (Python 3.11 + CUDA recommended)
pip install -e ".[tracking-training]"
```

## Assets & Data

### Pretrained Weights

Download the weights from [Google Drive](https://drive.google.com/drive/folders/1mWoLPz3LQsR5pctVaZtF8NJhxkPnWz-Y) and save them in `assets/weights/` with the filenames below.

| Model | Download | Used for |
| --- | --- | --- |
| Temporal FiLM adapter | [paramimic_temporal_film_adapter_70k.pt](https://drive.google.com/file/d/1Scrtr4oWoQ1gTV3Ck9HJoGlC4HMQ0o_E/view) | Human motion generation and benchmarking |
| SuperMimic G1 actor (TorchScript) | [paramimic_g1_supermimic_actor_96k.pt](https://drive.google.com/file/d/1kP5WMxEl4yXr0g_9RNN8NaBrJ-A3XGjx/view) | MuJoCo tracking and evaluation |

```bash
export MOTION_CHECKPOINT=assets/weights/paramimic_temporal_film_adapter_70k.pt
export TRACKER_ACTOR=assets/weights/paramimic_g1_supermimic_actor_96k.pt
```

### Backbone, Robot Assets and Skeleton

Download public assets (FrankenMotion backbone and Unitree G1 robot XMLs) and generate `assets/env.sh`:

```bash
python scripts/download_assets.py
```

Obtain the neutral body model from [SMPL-H](https://mano.is.tue.mpg.de/), extract the skeleton and load the asset paths.

```bash
python scripts/download_assets.py --only skeleton --smplh /path/to/SMPLH_NEUTRAL.npz
source assets/env.sh
```

With the pretrained weights, you can go straight to [Inference & Evaluation](#inference--evaluation). Only training data preparation requires [AMASS](https://amass.is.tue.mpg.de/).

### Training Data

Run `python scripts/download_assets.py --list-amass` to see which AMASS subsets to download.

Rehydrate the 1,207 real training clips from [real_cleaned.jsonl](data/annotations/real_cleaned.jsonl). For the paper training recipe, also generate synthetic clips locally to fill underrepresented command bins.

```bash
python scripts/dataset/rehydrate_dataset.py amass=/path/to/AMASS skeleton="$SKELETON_ASSET"
python scripts/dataset/generate_synthetic.py train_dataset=datasets/real_cleaned
```

## Training

### Motion Adapter

The four [adapter experiments](config/experiment/) share the [training settings](config/train.yaml). Choose one of the following commands.

```bash
# Real and locally generated synthetic clips
python scripts/paramimic/train_motion.py experiment=temporal_film
python scripts/paramimic/train_motion.py experiment=adaln
python scripts/paramimic/train_motion.py experiment=cross_attention
python scripts/paramimic/train_motion.py experiment=mlp

# Real clips only
python scripts/paramimic/train_motion.py experiment=temporal_film \
  "data.roots=[datasets/real_cleaned]" run_name=temporal_film_real
```

All four adapters use task-balanced sampling, command loss weight `0.5`, and 70,000 updates with batches of 28. All clips stay in the train split. Command bins guide synthetic data generation only. The default training seed is `20261031`. To repeat the three-seed comparison, also run with `seed=20261029` and `seed=20261030`, giving each run a distinct name such as `run_name=mlp_20261029`.

Every 5,000 updates, training runs the human motion benchmark and saves the adapter with the lowest mean nMAE across 16 parameters to `best.pt`. Numbered checkpoints remain available for resuming training. Set `stage.eval_every=0` to skip evaluation.

### Unitree G1 Tracker

Given a JSONL index of 50 Hz retargeted G1 references (`{"path": "...", "task": "reach", "command": [0.2, -0.22, 0.18]}`), export cached FK trajectories, train the tracker on GPU, and export a standalone TorchScript actor:

```bash
python scripts/tracking/export_reference_data.py index=datasets/tracking/train.jsonl output=datasets/tracking/train
python scripts/tracking/supermimic.py --config-name train references=datasets/tracking/train output=outputs/tracking/train
python scripts/tracking/supermimic.py --config-name export checkpoint=outputs/tracking/train/final.pt output=outputs/tracking/actor
```

## Inference & Evaluation

### Human Motion Benchmark

With the backbone, skeleton and a trained adapter, run the full benchmark or select tasks.

```bash
python scripts/paramimic/benchmark_motion.py checkpoint="$MOTION_CHECKPOINT"
python scripts/paramimic/benchmark_motion.py checkpoint="$MOTION_CHECKPOINT" \
  'tasks=[turn,reach]' output=outputs/benchmark_subset
```

The [frozen grid](data/benchmark.jsonl) pairs each physical command with its duration in 20 Hz frames. It contains 30 commands per scalar task, 300 turn angle–radius pairs and 1,704 reach targets. Three prompts and three seeds per command yield 21,006 samples with 50 DDIM steps each. Within each sweep, every command uses the same initial noise. Reduce `benchmark.batch_size` to save GPU memory.

`outputs/benchmark/metrics.json` and `metrics.csv` report nMAE, R² and success at 5% and 10% of each parameter's preset range. The paper's `task_mean` weights the 13 tasks equally and requires all components to pass for task success. The checkpoint selection score uses `parameter_mean`, weighting all 16 components equally. Each task's NPZ stores commands, frame counts, seeds and measurements indexed by prompt, seed, command and component.

### Generation and Tracking

With the [pretrained weights](#pretrained-weights) configured, run generation, retargeting and MuJoCo tracking end to end. Unset `TRACKER_ACTOR` to skip tracking.

```bash
bash scripts/run_inference.sh reach "[0.2,-0.22,0.18]" 60
```

Or run each stage separately (pass `pa=lbfgsb` to retargeting to use the pure-Python SciPy solver without Eigen):

```bash
# 1. Generate 20 Hz human motion
python scripts/paramimic/infer_motion.py \
  model=temporal_film checkpoint="$MOTION_CHECKPOINT" \
  task=reach "command=[0.2,-0.22,0.18]" frames=60 output=outputs/infer/reach.npz

# 2. Retarget to 50 Hz Unitree G1 reference
python scripts/retarget/retarget.py \
  motion=outputs/infer/reach.npz task=reach "command=[0.2,-0.22,0.18]" output=outputs/retarget/reach.npz

# 3. Track in MuJoCo / batch-evaluate
python scripts/tracking/supermimic.py \
  actor="$TRACKER_ACTOR" reference=outputs/retarget/reach.npz output=outputs/tracking/rollout
python scripts/tracking/supermimic.py --config-name evaluate \
  actor="$TRACKER_ACTOR" index=datasets/tracking/eval.jsonl output=outputs/tracking/evaluation
```

All 13 tasks (`strike`, `wave`, `turn`, `sidestep`, `back_walk`, `kick`, `jump`, `walk`, `squat`, `bow`, `march`, `jog`, `reach`) and their physical parameter ranges are defined in [src/paramimic/tasks/](src/paramimic/tasks/).

## License

ParaMimic's own code is released under the [MIT License](LICENSE). Third-party code, pretrained models, and assets remain under their respective licenses in [licenses/](licenses/) (note that the [FrankenMotion](licenses/FrankenMotion.txt) backbone architecture and pretrained weights are licensed for non-commercial research use only).

## Acknowledgements

ParaMimic builds on several open-source projects and assets:

**Third-party code:**

- [PyTorch3D](https://github.com/facebookresearch/pytorch3d) ([BSD-3-Clause](licenses/PyTorch3D.txt))
- [GMR](https://github.com/YanjieZe/GMR) ([MIT](licenses/GMR.txt), [arXiv:2510.02252](https://arxiv.org/abs/2510.02252))
- [SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) ([MIT](licenses/SuperMimic-Reproduced.txt), [arXiv:2610.28480](https://arxiv.org/abs/2610.28480))
- [FrankenMotion](https://huggingface.co/Coral79/frankenmotion) ([Non-Commercial Research License](licenses/FrankenMotion.txt), [arXiv:2601.10909](https://arxiv.org/abs/2601.10909))

**Pretrained models & assets:**

- [FrankenMotion](https://huggingface.co/Coral79/frankenmotion) ([Non-Commercial Research License](licenses/FrankenMotion.txt))
- [Unitree G1](licenses/Unitree-G1.txt)
- [SMPL-H](https://mano.is.tue.mpg.de/) & [AMASS](https://amass.is.tue.mpg.de/)

## Citation

To be released.
