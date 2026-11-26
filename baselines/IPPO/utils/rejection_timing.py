"""Utilities for rejection-timing ablations."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def randomize_rejection_timing(key, rejection_points, eligible_timesteps=None):
    """Randomly redistribute rejections along time while preserving counts.

    A separate sample without replacement is drawn for every parallel
    environment.  Consequently, the number of rejection points in each
    environment is unchanged; only their rollout timesteps are randomized.

    Args:
        key: JAX PRNG key.
        rejection_points: Rejection mask shaped ``(time, environment)``.
        eligible_timesteps: Optional boolean mask broadcastable to
            ``rejection_points``. Ineligible timesteps can never receive a
            randomized rejection.
    """
    rejection_points = jnp.asarray(rejection_points)
    if rejection_points.ndim != 2:
        raise ValueError("rejection_points must have shape (time, environment)")

    if eligible_timesteps is None:
        eligible = jnp.ones_like(rejection_points, dtype=bool)
    else:
        eligible = jnp.broadcast_to(
            jnp.asarray(eligible_timesteps, dtype=bool), rejection_points.shape
        )

    rejection_counts = jnp.sum(rejection_points.astype(jnp.int32), axis=0)
    eligible_counts = jnp.sum(eligible.astype(jnp.int32), axis=0)
    if not isinstance(rejection_counts, jax.core.Tracer):
        if bool(jnp.any(rejection_counts > eligible_counts)):
            raise ValueError("A rejection count exceeds the eligible timesteps")

    # Independent continuous priorities produce a uniform sample without
    # replacement for each environment. Ineligible positions sort last.
    priorities = jax.random.uniform(key, rejection_points.shape)
    priorities = jnp.where(eligible, priorities, jnp.inf)
    order = jnp.argsort(priorities, axis=0)
    ranks = jnp.argsort(order, axis=0)
    randomized = (ranks < rejection_counts[None, :]) & eligible
    return randomized.astype(rejection_points.dtype)


def randomize_single_rejection_timing(
    key, first_rejection_points, second_rejection_points, eligible_timesteps=None
):
    """Collapse each pair rollout to at most one randomly timed rejection event.

    The direction(s) responsible for the original first pair rejection are
    preserved. Both output masks are marked only when that first event was mutual.
    """
    first = jnp.asarray(first_rejection_points)
    second = jnp.asarray(second_rejection_points)
    if first.ndim != 2 or second.shape != first.shape:
        raise ValueError(
            "rejection point arrays must have matching (time, environment) shapes"
        )

    if eligible_timesteps is None:
        eligible = jnp.ones_like(first, dtype=bool)
    else:
        eligible = jnp.broadcast_to(
            jnp.asarray(eligible_timesteps, dtype=bool), first.shape
        )

    first_bool = first.astype(bool)
    second_bool = second.astype(bool)
    pair_rejections = first_bool | second_bool
    rejection_occurred = jnp.any(pair_rejections, axis=0)
    first_pair_timestep = jnp.argmax(pair_rejections, axis=0)
    env_index = jnp.arange(first.shape[1])
    first_occurred = (
        first_bool[first_pair_timestep, env_index] & rejection_occurred
    )
    second_occurred = (
        second_bool[first_pair_timestep, env_index] & rejection_occurred
    )
    eligible_counts = jnp.sum(eligible.astype(jnp.int32), axis=0)
    if not isinstance(eligible_counts, jax.core.Tracer):
        if bool(jnp.any(rejection_occurred & (eligible_counts == 0))):
            raise ValueError("A rejection occurred with no eligible output timestep")

    priorities = jax.random.uniform(key, first.shape)
    priorities = jnp.where(eligible, priorities, jnp.inf)
    selected_timestep = jnp.argmin(priorities, axis=0)
    selected = (
        (jnp.arange(first.shape[0])[:, None] == selected_timestep[None, :])
        & eligible
        & rejection_occurred[None, :]
    )
    return (
        (selected & first_occurred[None, :]).astype(first.dtype),
        (selected & second_occurred[None, :]).astype(second.dtype),
    )
