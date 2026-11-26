# Sequential Partner Choice

Minimal training and rendering subset of Sequential-Partner-Choice, originally
forked from [JaxMARL](https://github.com/FLAIROx/JaxMARL) by the Foerster Lab for AI
Research. The upstream Apache 2.0 license is retained in `LICENSE`.

The three trainers, YAML configurations, and environment implementations
(including their rendering and interactive launchers) are unchanged. Shared
utilities and environment registration have been reduced to their dependencies.
Historical experiments, results, analysis scripts, and unrelated environments
are omitted.

## Install

From this directory, using Python 3.10–3.12:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[render]'
```

Omit `[render]` for training only. This installs CPU JAX; GPU execution requires
a compatible JAX 0.4.38 CUDA installation. No virtual environment or checkpoints
are included.

## Train

Run from the repository root:

```sh
python baselines/IPPO/ippo_ff_coin_game_pc.py WANDB_MODE=disabled
python baselines/IPPO/ippo_ff_harvest_pc.py WANDB_MODE=disabled
python baselines/IPPO/ippo_ff_cleanup_pc.py WANDB_MODE=disabled
```

Settings live in `baselines/IPPO/config/`. Hydra command-line overrides are
supported. Use at least two parallel environments (`NUM_ENVS>=2`); the original
trainers squeeze singleton batch dimensions. The original defaults use online W&B logging; set your entity/project
when enabling it. Checkpoints are saved under `baselines/IPPO/models/`.

## Render

```sh
python -m jaxmarl.environments.coin_game.coin_game
python -m jaxmarl.environments.harvest.harvest
python -m jaxmarl.environments.cleanup.cleanup
```

These retain the original interactive launchers. A graphical desktop is needed;
the optional file picker also uses the system's Tkinter installation.
