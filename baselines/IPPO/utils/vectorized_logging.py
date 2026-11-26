"""Host-side W&B logging for metrics returned by vectorized seed runs."""

from __future__ import annotations

import numpy as np
import wandb


def _normalise_counts(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float32).reshape(-1)
    total = float(counts.sum())
    return np.zeros_like(counts) if total == 0.0 else counts / total


def log_vectorized_seed_metrics(
    metrics,
    *,
    num_seeds: int,
    num_updates: int,
    log_rejections_by_timestep: bool,
    rejection_chart_every: int,
    first_rejections_only: bool = False,
) -> None:
    """Log one W&B payload per PPO update with explicit per-seed metric keys.

    Metric leaves are expected to have leading dimensions
    ``(num_seeds, num_updates)``. Scalar leaves receive per-seed keys plus
    cross-seed mean and standard-deviation keys. The rejection-by-timestep
    vector receives a separate W&B line-series chart for each seed.
    """

    # Hydra accepts scientific notation such as TOTAL_TIMESTEPS=5e6 as a
    # float. Be defensive here even though trainers normally store an integer
    # NUM_UPDATES.
    num_seeds = int(num_seeds)
    num_updates = int(num_updates)
    rejection_chart_every = int(rejection_chart_every)

    host_metrics = {
        key: np.asarray(value)
        for key, value in metrics.items()
    }
    expected_prefix = (num_seeds, num_updates)
    for key, values in host_metrics.items():
        if values.shape[:2] != expected_prefix:
            raise ValueError(
                f"Metric {key!r} has shape {values.shape}; expected leading "
                f"dimensions {expected_prefix}."
            )

    wandb.define_metric("training_update")
    wandb.define_metric("*", step_metric="training_update")

    for update_idx in range(num_updates):
        payload = {"training_update": update_idx}

        for metric_key, values in host_metrics.items():
            if metric_key == "logging/update":
                continue

            update_values = values[:, update_idx]
            if metric_key == "rejections/agent_total_by_timestep":
                if (
                    log_rejections_by_timestep
                    and rejection_chart_every > 0
                    and update_idx % rejection_chart_every == 0
                ):
                    for seed_idx in range(num_seeds):
                        counts = np.asarray(
                            update_values[seed_idx], dtype=np.float32
                        ).reshape(-1)
                        payload[
                            f"seeds/seed_{seed_idx}/rejection_plots/"
                            "agent_total_by_timestep"
                        ] = wandb.plot.line_series(
                            xs=list(range(counts.shape[0])),
                            ys=[_normalise_counts(counts).tolist()],
                            keys=["proportion_of_rejections"],
                            title=(
                                (
                                    "Distribution of first rejection points"
                                    if first_rejections_only
                                    else "Proportion of agent rejections"
                                )
                                + f" by rollout timestep (seed {seed_idx})"
                            ),
                            xname="timestep",
                        )
                continue

            if update_values.ndim != 1:
                # The current trainers expose only scalar metrics plus the
                # explicitly handled rejection-timestep vector. Ignore future
                # non-scalar diagnostics until they receive a deliberate W&B
                # representation rather than silently averaging them.
                continue

            seed_values = update_values.astype(np.float64)
            for seed_idx, value in enumerate(seed_values):
                payload[f"seeds/seed_{seed_idx}/{metric_key}"] = float(value)

            payload[f"seed_summary/mean/{metric_key}"] = float(
                np.mean(seed_values)
            )
            payload[f"seed_summary/std/{metric_key}"] = float(
                np.std(seed_values)
            )

        wandb.log(payload, step=update_idx)
