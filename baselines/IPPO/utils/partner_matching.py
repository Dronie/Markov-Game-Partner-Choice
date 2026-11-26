"""Matching utilities for population-based two-player trainers."""

import numpy as np

import jax
import jax.numpy as jnp


MATCHING_MODES = ("z_score", "fixed_one", "shuffle_one", "random_k")


def validate_matching_config(config):
    mode = config["PARTNERSHIP_MODE"]
    pop_size = int(config["POP_SIZE"])
    num_partners = int(config["NUM_PARTNERS"])
    rematch_frequency = int(config["REMATCH_FREQUENCY"])

    if mode not in MATCHING_MODES:
        raise ValueError(
            f"PARTNERSHIP_MODE must be one of {MATCHING_MODES}; got {mode!r}"
        )
    if pop_size < 2:
        raise ValueError("POP_SIZE must be at least 2")
    if mode != "z_score" and pop_size % 2:
        raise ValueError(f"{mode} requires an even POP_SIZE; got {pop_size}")
    if mode == "random_k" and not 1 <= num_partners < pop_size:
        raise ValueError(
            "random_k requires 1 <= NUM_PARTNERS < POP_SIZE; "
            f"got {num_partners}"
        )
    if mode in ("shuffle_one", "random_k") and rematch_frequency < 1:
        raise ValueError("REMATCH_FREQUENCY must be at least 1")


def round_robin_adjacencies(pop_size):
    """Return the POP_SIZE-1 perfect-match rounds for an even population."""
    players = list(range(pop_size))
    rounds = []
    for _ in range(pop_size - 1):
        adjacency = np.zeros((pop_size, pop_size), dtype=np.bool_)
        for first, second in zip(
            players[: pop_size // 2], reversed(players[pop_size // 2 :])
        ):
            adjacency[first, second] = True
            adjacency[second, first] = True
        rounds.append(adjacency)
        players = [players[0], players[-1], *players[1:-1]]
    return jnp.asarray(np.stack(rounds))


def sample_matching(key, mode, pop_size, num_partners, round_adjacencies):
    """Sample a symmetric matching matrix with a permanently false diagonal."""
    if mode == "z_score":
        return jnp.logical_not(jnp.eye(pop_size, dtype=bool))

    degree = num_partners if mode == "random_k" else 1
    _, label_key, round_key = jax.random.split(key, 3)
    labels = jax.random.permutation(label_key, pop_size)
    chosen_rounds = jax.random.permutation(round_key, pop_size - 1)[:degree]
    base_adjacency = jnp.any(round_adjacencies[chosen_rounds], axis=0)
    selected = jnp.zeros((pop_size, pop_size), dtype=bool)
    return selected.at[labels[:, None], labels[None, :]].set(base_adjacency)
