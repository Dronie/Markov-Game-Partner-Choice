"""Bounded, streaming diagnostics for partner-choice trainers.

The JAX side emits only first (effective) rejection boundaries and one
relationship-stratified non-rejection control per directed pairing/update.
The Python callback writes them immediately, so a long run does not retain the
event table in accelerator or host memory.
"""

from __future__ import annotations

import csv
import gzip
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import jax.numpy as jnp


EVENT_COLUMNS = (
    "rollout_timestep", "parallel_env", "rejector", "rejectee",
    "rejector_action", "rejectee_action", "rejector_reward", "rejectee_reward",
    "current_value", "one_step_q", "alternative_mean", "alternative_std",
    "z_score", "td_residual", "td_score", "behavior_primary",
    "behavior_secondary", "rejection_proposed",
)

_lock = threading.Lock()
_state = None


def pack_pair_diagnostics(
    rejector_ids, rejectee_ids, rejector_actions, rejectee_actions,
    rejector_rewards, rejectee_rewards, values, one_step_q, alternative_mean,
    alternative_std, z_scores, td_residuals, td_scores, behavior_primary,
    behavior_secondary, proposed, effective, eligible_control, control_indices,
):
    """Pack two directed pair rollouts into fixed-shape callback payloads.

    ``effective`` may contain at most one first boundary per parallel env and
    direction, so NUM_ENVS slots are lossless. A single control is selected for
    each direction; this stratifies controls by relationship and update.
    """
    num_steps, num_envs = z_scores.shape
    timestep = jnp.broadcast_to(jnp.arange(num_steps)[:, None], z_scores.shape)
    env_index = jnp.broadcast_to(jnp.arange(num_envs)[None, :], z_scores.shape)
    rejector = jnp.full(z_scores.shape, rejector_ids, dtype=jnp.float32)
    rejectee = jnp.full(z_scores.shape, rejectee_ids, dtype=jnp.float32)
    rows = jnp.stack(
        [timestep, env_index, rejector, rejectee, rejector_actions,
         rejectee_actions, rejector_rewards, rejectee_rewards, values,
         one_step_q, alternative_mean, alternative_std, z_scores, td_residuals,
         td_scores, behavior_primary, behavior_secondary, proposed], axis=-1
    ).astype(jnp.float32)

    flat_effective = effective.reshape(-1)
    indices = jnp.nonzero(flat_effective, size=num_envs, fill_value=0)[0]
    effective_rows = rows.reshape(-1, rows.shape[-1])[indices]
    effective_valid = jnp.arange(num_envs) < jnp.sum(flat_effective)

    flat_control = eligible_control.reshape(-1)
    # control_indices is a random permutation rank. Masking invalid positions
    # gives one uniform-ish eligible control without transferring the rollout.
    choice = jnp.argmax(jnp.where(flat_control, control_indices, -1.0))
    control_rows = rows.reshape(-1, rows.shape[-1])[choice][None]
    control_valid = jnp.asarray([jnp.any(flat_control)])
    return effective_rows, effective_valid, control_rows, control_valid


def configure_behavior_data(output_dir: str, environment: str) -> str:
    """Start a fresh diagnostic dataset and return its absolute directory."""
    global _state
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_pid{os.getpid()}"
    path = Path(output_dir).expanduser().resolve() / environment / run_id
    path.mkdir(parents=True, exist_ok=True)
    with _lock:
        close_behavior_data()
        _state = {"path": path, "environment": environment, "files": {}}
    return str(path)


def _writer(kind: str, seed: int, fieldnames):
    key = (kind, seed)
    entry = _state["files"].get(key)
    if entry is None:
        path = _state["path"] / f"seed_{seed}_{kind}.csv.gz"
        handle = gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=5)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        entry = (handle, writer)
        _state["files"][key] = entry
    return entry[1]


def write_behavior_update(seed_index, update, aggregates, effective, controls):
    """Host callback used by JAX; arrays are copied and discarded per update."""
    if _state is None:
        return
    seed = int(np.asarray(seed_index))
    update_i = int(np.asarray(update))
    with _lock:
        scalar = {
            key: float(np.asarray(value).reshape(-1)[0])
            for key, value in aggregates.items()
            if np.asarray(value).size == 1
        }
        aggregate_fields = ["environment", "seed_index", "update", *scalar.keys()]
        _writer("update_aggregates", seed, aggregate_fields).writerow(
            {"environment": _state["environment"], "seed_index": seed,
             "update": update_i, **scalar}
        )
        event_fields = ["environment", "seed_index", "update", "row_type", *EVENT_COLUMNS]
        for kind, payload in (("effective_rejections", effective), ("controls", controls)):
            values = np.asarray(payload["values"])
            valid = np.asarray(payload["valid"], dtype=bool).reshape(-1)
            writer = _writer(kind, seed, event_fields)
            for row in values[valid]:
                record = dict(zip(EVENT_COLUMNS, row.tolist()))
                writer.writerow({"environment": _state["environment"],
                                 "seed_index": seed, "update": update_i,
                                 "row_type": kind, **record})


def close_behavior_data():
    global _state
    if _state is None:
        return
    for handle, _ in _state["files"].values():
        handle.close()
    _state = None
