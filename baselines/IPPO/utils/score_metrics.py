"""W&B summary metrics for directed partner-evaluation scores."""

from __future__ import annotations

import jax.numpy as jnp


STAT_NAMES = ("min", "mean", "median", "max", "std")


def _summary(values, mask=None):
    values = jnp.asarray(values, dtype=jnp.float32).reshape(-1)
    if mask is None:
        return {
            "min": jnp.min(values),
            "mean": jnp.mean(values),
            "median": jnp.median(values),
            "max": jnp.max(values),
            "std": jnp.std(values),
        }

    mask = jnp.asarray(mask, dtype=bool).reshape(-1)
    count = jnp.sum(mask.astype(jnp.int32))
    safe_count = jnp.maximum(count, 1)
    mean = jnp.sum(jnp.where(mask, values, 0.0)) / safe_count
    variance = jnp.sum(jnp.where(mask, jnp.square(values - mean), 0.0)) / safe_count
    ordered = jnp.sort(jnp.where(mask, values, jnp.inf))
    lower = jnp.maximum((count - 1) // 2, 0)
    upper = jnp.maximum(count // 2, 0)
    has_values = count > 0
    return {
        "min": jnp.where(has_values, ordered[0], 0.0),
        "mean": jnp.where(has_values, mean, 0.0),
        "median": jnp.where(has_values, (ordered[lower] + ordered[upper]) / 2, 0.0),
        "max": jnp.where(has_values, ordered[safe_count - 1], 0.0),
        "std": jnp.where(has_values, jnp.sqrt(variance), 0.0),
    }


def directed_score_metrics(
    given,
    received,
    *,
    summary_prefix,
    population_prefix,
    given_masks=None,
    received_masks=None,
    legacy_given_prefix=None,
):
    """Summarise scores by evaluator (given) and evaluated agent (received)."""
    metrics = {}
    population_values = []
    population_masks = []
    for agent in given:
        given_values = jnp.stack(given[agent])
        received_values = jnp.stack(received[agent])
        given_mask = None if given_masks is None else jnp.stack(given_masks[agent])
        received_mask = (
            None if received_masks is None else jnp.stack(received_masks[agent])
        )
        population_values.append(given_values)
        if given_mask is not None:
            population_masks.append(given_mask)

        for name, value in _summary(given_values, given_mask).items():
            metrics[f"{summary_prefix}/given/agent_{agent}/{name}"] = value
            if legacy_given_prefix is not None:
                metrics[f"{legacy_given_prefix}/agent_{agent}/{name}"] = value
        for name, value in _summary(received_values, received_mask).items():
            metrics[f"{summary_prefix}/received/agent_{agent}/{name}"] = value

    population = _summary(
        jnp.stack(population_values),
        None if given_masks is None else jnp.stack(population_masks),
    )
    for name in ("min", "median", "mean", "max"):
        metrics[f"{population_prefix}/population_{name}"] = population[name]
    return metrics
