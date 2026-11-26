"""
Pooled-update variant of the punish-z IPPO coin-game trainer.

This keeps the pairwise rollout generation and reward shaping from
`ippo_ff_coin_game_punish_z_fixed.py`, but changes the update pipeline:

1. Each agent pools all valid opponent trajectories into one PPO batch.
2. Opponent trajectories are assembled via a direct pair lookup instead of the
   duplicated `data_keys` logic from the fixed file.
3. Every non-self population pair contributes to each pooled update.
"""

import json
import os

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from flax.training import checkpoints
import hydra
from omegaconf import OmegaConf
import wandb

import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper

import utils.classes as clss
import utils.helpers as helpers
import utils.partner_matching as matching
import utils.training as trn
from utils.vectorized_logging import log_vectorized_seed_metrics
from utils.behavior_data import close_behavior_data, configure_behavior_data, pack_pair_diagnostics, write_behavior_update
from utils.score_metrics import directed_score_metrics
from utils.rejection_timing import (
    randomize_rejection_timing,
    randomize_single_rejection_timing,
)


Z_SCORE_STAT_NAMES = ("min", "mean", "median", "max", "std")


def _build_checkpoint_manifest(config, action_dim: int, obs_dim: int) -> dict:
    return {
        "format_version": 1,
        "env_name": config["ENV_NAME"],
        "checkpoint_family": "coin_game_punish_z",
        "network_type": "modular_actor_critic",
        "activation": config["ACTIVATION"],
        "actor_hidden_layers": 2,
        "critic_hidden_layers": 2,
        "action_dim": int(action_dim),
        "observation_dim": int(obs_dim),
        "policy_input_dim": int(obs_dim + config["POP_SIZE"]),
        "obs_mode": "base_plus_opponent_id",
        "opponent_id_dim": int(config["POP_SIZE"]),
        "history_k": 0,
        "cnn": bool(config["ENV_KWARGS"]["cnn"]),
        "egocentric": bool(config["ENV_KWARGS"]["egocentric"]),
    }


def _augment_obs_with_opponent_id(obs, opponent_id, pop_size):
    # Each agent conditions on who it is facing via a one-hot opponent id.
    opponent_one_hot = jax.nn.one_hot(opponent_id, pop_size, dtype=obs.dtype)
    opponent_one_hot = jnp.broadcast_to(
        opponent_one_hot, obs.shape[:-1] + (pop_size,)
    )
    return jnp.concatenate((obs, opponent_one_hot), axis=-1)

def _one_step_q_estimate(rewards, values, next_value, dones, gamma):
    # TD(0)-style one-step bootstrap target used as a low-variance proxy for Q.
    bootstrap_values = jnp.concatenate((values[1:], next_value[None]), axis=0)
    not_done = 1.0 - dones.astype(rewards.dtype)
    return rewards + gamma * bootstrap_values * not_done


def _masked_mean_std_along_axis(values, mask, axis=0):
    # Compute masked stats along a specific axis while preserving other axes.
    mask = mask.astype(values.dtype)
    expand_shape = [1] * values.ndim
    expand_shape[axis] = mask.shape[0]
    expanded_mask = mask.reshape(expand_shape)
    count = jnp.maximum(jnp.sum(expanded_mask, axis=axis), 1.0)
    mean = jnp.sum(values * expanded_mask, axis=axis) / count
    centered = values - jnp.expand_dims(mean, axis=axis)
    variance = jnp.sum(expanded_mask * jnp.square(centered), axis=axis) / count
    std = jnp.sqrt(jnp.maximum(variance, 1e-8))
    return mean, std


def _counterfactual_value_stats(train_state, obs, agent_id, current_opponent_id, pop_size):
    # Compare the current interaction against this same state paired with every
    # other possible opponent id in the population.
    base_obs = obs[..., :-pop_size]
    opponent_ids = jnp.arange(pop_size, dtype=jnp.int32)
    valid_opponents = (opponent_ids != agent_id) & (opponent_ids != current_opponent_id)

    def _critic_value_for_opponent(opponent_id):
        augmented_obs = _augment_obs_with_opponent_id(base_obs, opponent_id, pop_size)
        return train_state.apply_fn(train_state.params, augmented_obs)[1]

    counterfactual_values = jax.vmap(_critic_value_for_opponent)(opponent_ids)
    return _masked_mean_std_along_axis(counterfactual_values, valid_opponents, axis=0)


def _broadcast_terminal_flags(flags, terminal_states):
    # Once an event is triggered at an episode boundary, repeat that flag over
    # the timesteps from the same episode.
    terminal_states = terminal_states.astype(jnp.int32)
    flags = flags.astype(jnp.int32)
    if flags.ndim == 1:
        episode_ids = jnp.cumsum(terminal_states, axis=0) - terminal_states
        episode_flags = jax.ops.segment_sum(
            flags, episode_ids, num_segments=flags.shape[0]
        )
        return episode_flags[episode_ids]

    def _per_env_broadcast(env_flags, env_terminals):
        episode_ids = jnp.cumsum(env_terminals, axis=0) - env_terminals
        episode_flags = jax.ops.segment_sum(
            env_flags, episode_ids, num_segments=flags.shape[0]
        )
        return episode_flags[episode_ids]

    return jax.vmap(_per_env_broadcast, in_axes=1, out_axes=1)(
        flags, terminal_states
    )


def _weighted_mean(values, weights):
    # Masks allow trajectories to be cut off after their first rejection while
    # retaining fixed batch shapes for JAX.
    weights = weights.astype(values.dtype)
    denom = jnp.maximum(jnp.sum(weights), 1.0)
    return jnp.sum(values * weights) / denom


def _safe_divide(numerator, denominator):
    denominator = jnp.asarray(denominator, dtype=jnp.float32)
    return numerator / jnp.maximum(denominator, 1.0)


def _ratio_or_zero(numerator, denominator):
    """Return a finite ratio, using zero when the denominator is zero."""
    numerator = jnp.asarray(numerator, dtype=jnp.float32)
    denominator = jnp.asarray(denominator, dtype=jnp.float32)
    has_denominator = jnp.abs(denominator) > 1e-8
    safe_denominator = jnp.where(has_denominator, denominator, 1.0)
    return jnp.where(has_denominator, numerator / safe_denominator, 0.0)


def _robust_standardize(values, valid, minimum_scale):
    """Median/MAD standardization over one valid pair rollout."""
    masked_values = jnp.where(valid, values, jnp.nan)
    center = jnp.nanmedian(masked_values)
    mad = jnp.nanmedian(jnp.abs(masked_values - center))
    scale = jnp.maximum(1.4826 * mad, minimum_scale)
    return (values - center) / scale


def _mean_completed_episode_value(values, completed, valid_groups):
    """Average a terminal-only episode metric over completed selected episodes."""
    values = jnp.asarray(values, dtype=jnp.float32)
    completed = jnp.asarray(completed, dtype=jnp.float32)
    valid_groups = jnp.asarray(valid_groups, dtype=jnp.float32)
    valid_shape = (valid_groups.shape[0],) + (1,) * (values.ndim - 1)
    completed = completed * valid_groups.reshape(valid_shape)
    return _safe_divide(
        jnp.sum(values * completed),
        jnp.sum(completed),
    )


def _sum_stats_per_env(stats):
    stats = jnp.asarray(stats)
    if stats.ndim == 1:
        return jnp.sum(stats, keepdims=True)
    return jnp.sum(stats.reshape((stats.shape[0], -1)), axis=-1)


def _scalarize_metric_value(value):
    value = jnp.asarray(value, dtype=jnp.float32)
    if value.ndim == 0:
        return value
    return jnp.mean(value)


def _normalise_rejection_counts(rejection_counts):
    """Convert per-timestep counts into a safe probability distribution."""
    rejection_counts = np.asarray(rejection_counts, dtype=np.float32)
    total_rejections = float(rejection_counts.sum())
    if total_rejections == 0.0:
        return np.zeros_like(rejection_counts)
    return rejection_counts / total_rejections


def _rejection_counts_by_timestep(
    first_agent_rejections,
    second_agent_rejections,
    keep_through_first_rejection,
    pair_valid,
):
    """Return all-event plot counts and through-first-event scalar counts."""
    rejection_points = (
        first_agent_rejections + second_agent_rejections
    ).astype(jnp.float32) * jnp.asarray(pair_valid, dtype=jnp.float32)
    all_counts = jnp.sum(rejection_points, axis=1)
    first_counts = jnp.sum(
        rejection_points * keep_through_first_rejection.astype(jnp.float32),
        axis=1,
    )
    return all_counts, first_counts


def _average_received_rejections_per_pair_rollout(
    incoming_rejection_points, valid_opponents
):
    """Average incoming rejections over selected opponent-environment rollouts."""
    incoming_rejection_points = jnp.asarray(
        incoming_rejection_points, dtype=jnp.float32
    )
    valid_opponents = jnp.asarray(valid_opponents, dtype=jnp.float32)
    num_pair_rollouts = jnp.sum(valid_opponents) * incoming_rejection_points.shape[-1]
    return _safe_divide(
        jnp.sum(incoming_rejection_points * valid_opponents[:, None, None]),
        num_pair_rollouts,
    )


def _masked_summary_stats(values, mask):
    """Summarise valid scalar observations, returning zeros when none exist."""
    values = jnp.asarray(values, dtype=jnp.float32).reshape(-1)
    mask = jnp.asarray(mask, dtype=bool).reshape(-1)
    count = jnp.sum(mask.astype(jnp.int32))
    has_values = count > 0

    masked_sum = jnp.sum(jnp.where(mask, values, 0.0))
    mean = jnp.where(has_values, masked_sum / jnp.maximum(count, 1), 0.0)
    minimum = jnp.where(
        has_values,
        jnp.min(jnp.where(mask, values, jnp.inf)),
        0.0,
    )
    maximum = jnp.where(
        has_values,
        jnp.max(jnp.where(mask, values, -jnp.inf)),
        0.0,
    )

    sorted_values = jnp.sort(jnp.where(mask, values, jnp.inf))
    lower_index = jnp.maximum((count - 1) // 2, 0)
    upper_index = jnp.maximum(count // 2, 0)
    median = jnp.where(
        has_values,
        (sorted_values[lower_index] + sorted_values[upper_index]) / 2.0,
        0.0,
    )
    return {
        "min": minimum,
        "mean": mean,
        "median": median,
        "max": maximum,
    }


def _z_score_summary_stats(z_scores):
    return {
        "mean": jnp.mean(z_scores),
        "std": jnp.std(z_scores),
        "median": jnp.median(z_scores),
        "min": jnp.min(z_scores),
        "max": jnp.max(z_scores),
    }


def pooled_loss_fn(
    params,
    traj_batch,
    gae,
    targets,
    sample_mask,
    network,
    clip_eps,
    vf_coef,
    ent_coef,
):
    # Core change vs the fixed file:
    # PPO now sees one pooled batch per agent. The old file updated an agent
    # sequentially on one opponent-specific trajectory at a time.
    pi, value = network.apply(params, traj_batch.obs)
    log_prob = pi.log_prob(traj_batch.action)

    value_pred_clipped = traj_batch.value + (
        value - traj_batch.value
    ).clip(-clip_eps, clip_eps)
    value_losses = jnp.square(value - targets)
    value_losses_clipped = jnp.square(value_pred_clipped - targets)
    value_loss_per_sample = 0.5 * jnp.maximum(value_losses, value_losses_clipped)

    log_ratio = jnp.clip(log_prob - traj_batch.log_prob, -20.0, 20.0)
    ratio = jnp.exp(log_ratio)
    
    # standard advantage normalisation
    #gae = (gae - gae.mean()) / (gae.std() + 1e-8) 
    
    # advantage normalisation which takes update mask into account
    gae_mean = _weighted_mean(gae, sample_mask)
    gae_var = _weighted_mean(jnp.square(gae - gae_mean), sample_mask)
    gae = (gae - gae_mean) / (jnp.sqrt(gae_var) + 1e-8)


    loss_actor1 = ratio * gae
    loss_actor2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * gae
    loss_actor_per_sample = -jnp.minimum(loss_actor1, loss_actor2)
    entropy_per_sample = pi.entropy()

    value_loss = _weighted_mean(value_loss_per_sample, sample_mask)
    actor_loss = _weighted_mean(loss_actor_per_sample, sample_mask)
    entropy = _weighted_mean(entropy_per_sample, sample_mask)

    total_loss = actor_loss + vf_coef * value_loss - ent_coef * entropy
    total_loss = jnp.nan_to_num(total_loss, nan=0.0, posinf=1e6, neginf=-1e6)

    return total_loss, (value_loss, actor_loss, entropy, ratio)


def make_train(config):
    if config.get("RANDOMIZE_REJECTION_TIMING", False) and config.get(
        "RANDOMIZE_SINGLE_REJECTION_TIMING", False
    ):
        raise ValueError("Only one rejection timing randomisation mode may be enabled")
    matching.validate_matching_config(config)
    if config["USE_ACCESS_ADVANTAGE"] and config["ACCESS_ADVANTAGE_TEMPERATURE"] <= 0:
        raise ValueError("ACCESS_ADVANTAGE_TEMPERATURE must be greater than zero")
    if config.get("USE_TD_REJECTION_GATE", False):
        if not config["USE_PROBABILISTIC_REJECTIONS"]:
            raise ValueError("USE_TD_REJECTION_GATE requires probabilistic rejections")
        if config.get("TD_GATE_MIN_SCALE", 1e-4) <= 0:
            raise ValueError("TD_GATE_MIN_SCALE must be greater than zero")
    if (
        config.get("USE_TEMPORAL_CONFIRMATION", False)
        and not config.get("USE_TD_REJECTION_GATE", False)
        and config.get("REJECTION_CONFIRMATION_STEPS", 3) < 1
    ):
        raise ValueError("REJECTION_CONFIRMATION_STEPS must be at least one")
    use_z_score_matching = config["PARTNERSHIP_MODE"] == "z_score"
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    config["NUM_UPDATES"] = int(
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    # Core change vs the fixed file:
    # batch sizing is now built around "all games for one agent in one PPO
    # update", rather than "one game for one agent in one PPO update".
    config["AGENT_BATCH_SIZE"] = (
        (config["POP_SIZE"] - 1) * config["NUM_STEPS"] * config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["AGENT_BATCH_SIZE"] // config["NUM_MINIBATCHES"]
    )
    env = LogWrapper(env)
    round_adjacencies = (
        matching.round_robin_adjacencies(config["POP_SIZE"])
        if not use_z_score_matching
        else None
    )

    def linear_schedule(count):
        frac = 1.0 - (
            count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])
        ) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def train(rng, seed_index=jnp.asarray(0, dtype=jnp.int32)):
        population = list(range(config["POP_SIZE"]))
        network = clss.ActorCritic(
            env.action_space(env.agents[0]).n,
            activation=config["ACTIVATION"],
        )

        key, subkey, matching_key = jax.random.split(rng, 3)
        network_param_keys = jax.random.split(subkey, num=config["POP_SIZE"])
        init_obs = jnp.zeros(env.observation_space().shape)
        init_x = _augment_obs_with_opponent_id(init_obs, 0, config["POP_SIZE"])

        network_params = {
            agent: network.init(network_param_keys[int(agent)], init_x)
            for agent in population
        }

        if config["ANNEAL_LR"]:
            optimizer = optax.multi_transform(
                {
                    "actor": optax.chain(
                        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                        optax.adam(learning_rate=linear_schedule, eps=1e-5),
                    ),
                    "critic": optax.chain(
                        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                        optax.adam(learning_rate=linear_schedule, eps=1e-5),
                    ),
                },
                param_labels={"params": {"actor": "actor", "critic": "critic"}},
            )
        else:
            optimizer = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )

        initial_train_states = {
            agent: TrainState.create(
                apply_fn=network.apply,
                params=network_params[agent],
                tx=optimizer,
            )
            for agent in population
        }

        time_counter = 0
        selected_games = matching.sample_matching(
            matching_key,
            config["PARTNERSHIP_MODE"],
            config["POP_SIZE"],
            config["NUM_PARTNERS"],
            round_adjacencies,
        )
        log_rejections_by_timestep = bool(
            config.get("LOG_REJECTIONS_BY_TIMESTEP", True)
        )
        def _update_step(runner_state, unused):
            train_states, selected_games, time_counter, key = runner_state

            if config["PARTNERSHIP_MODE"] in ("shuffle_one", "random_k"):
                key, matching_key = jax.random.split(key)
                should_rematch = (time_counter > 0) & (
                    time_counter % config["REMATCH_FREQUENCY"] == 0
                )
                selected_games = jax.lax.cond(
                    should_rematch,
                    lambda _: matching.sample_matching(
                        matching_key,
                        config["PARTNERSHIP_MODE"],
                        config["POP_SIZE"],
                        config["NUM_PARTNERS"],
                        round_adjacencies,
                    ),
                    lambda _: selected_games,
                    operand=None,
                )

            # Same as the fixed file: collect rollouts pairwise.
            # The core difference comes later, when these pair rollouts are
            # pooled per agent instead of consumed one-by-one.
            egos, opponents = np.tril_indices(config["POP_SIZE"], k=-1)
            pairings = list(zip(egos.tolist(), opponents.tolist()))

            key, subkey = jax.random.split(key)
            game_construct_keys = jax.random.split(subkey, num=len(pairings))
            games = [
                helpers.construct_game_from_pair(
                    env,
                    config["NUM_ENVS"],
                    pair,
                    train_states,
                    game_construct_keys[i],
                )
                for i, pair in enumerate(pairings)
            ]

            def _env_step(game, unused):
                # One environment step for one population pair across NUM_ENVS
                # vectorised copies of the game.
                agents = game.pair
                num_players = agents.size
                local_train_states = [
                    game.agent_0_train_state,
                    game.agent_1_train_state,
                ]
                env_state = game.env_state
                raw_last_obs = list(game.obsv.values())
                last_obs = [
                    _augment_obs_with_opponent_id(
                        raw_last_obs[0], agents[1], config["POP_SIZE"]
                    ),
                    _augment_obs_with_opponent_id(
                        raw_last_obs[1], agents[0], config["POP_SIZE"]
                    ),
                ]
                pre_step_state = game.env_state.env_state
                red_distance_to_blue_coin = jnp.sum(
                    jnp.abs(
                        pre_step_state.red_pos.astype(jnp.float32)
                        - pre_step_state.blue_coin_pos.astype(jnp.float32)
                    ),
                    axis=-1,
                )
                blue_distance_to_red_coin = jnp.sum(
                    jnp.abs(
                        pre_step_state.blue_pos.astype(jnp.float32)
                        - pre_step_state.red_coin_pos.astype(jnp.float32)
                    ),
                    axis=-1,
                )

                rng, subrng = jax.random.split(game.key)
                rngs = jax.random.split(subrng, num=num_players)
                pis_vals = {
                    agent: local_train_states[agent].apply_fn(
                        local_train_states[agent].params, last_obs[agent]
                    )
                    for agent in range(num_players)
                }
                actions = {
                    agent: pis_vals[agent][0].sample(seed=rngs[agent])
                    for agent in range(num_players)
                }
                log_probs = {
                    agent: pis_vals[agent][0].log_prob(actions[agent])
                    for agent in range(num_players)
                }

                key, step_key = jax.random.split(rng)
                rng_step = jax.random.split(step_key, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = jax.vmap(env.step)(
                    rng_step, env_state, actions
                )

                prev_blue_coop = _sum_stats_per_env(game.env_state.env_state.blue_coop)
                prev_blue_defect = _sum_stats_per_env(
                    game.env_state.env_state.blue_defect
                )
                prev_red_coop = _sum_stats_per_env(game.env_state.env_state.red_coop)
                prev_red_defect = _sum_stats_per_env(game.env_state.env_state.red_defect)

                next_blue_coop = _sum_stats_per_env(env_state.env_state.blue_coop)
                next_blue_defect = _sum_stats_per_env(env_state.env_state.blue_defect)
                next_red_coop = _sum_stats_per_env(env_state.env_state.red_coop)
                next_red_defect = _sum_stats_per_env(env_state.env_state.red_defect)

                env_state.env_state.red_pos = env_state.env_state.red_pos.squeeze()
                env_state.env_state.blue_pos = env_state.env_state.blue_pos.squeeze()

                infos = {}
                for agent in range(num_players):
                    infos[str(agent)] = {
                        data_key: info[data_key].T[agent] for data_key in info
                    }
                infos["0"]["agent_step_coop"] = next_red_coop - prev_red_coop
                infos["0"]["agent_step_defect"] = next_red_defect - prev_red_defect
                infos["0"]["distance_to_opponent_coin"] = red_distance_to_blue_coin
                infos["1"]["agent_step_coop"] = next_blue_coop - prev_blue_coop
                infos["1"]["agent_step_defect"] = next_blue_defect - prev_blue_defect
                infos["1"]["distance_to_opponent_coin"] = blue_distance_to_red_coin

                transition_0 = clss.Transition(
                    done["0"].squeeze(),
                    actions[0].squeeze(),
                    pis_vals[0][1].squeeze(),
                    reward["0"].squeeze(),
                    log_probs[0].squeeze(),
                    last_obs[0].squeeze(),
                    infos["0"],
                )
                transition_1 = clss.Transition(
                    done["1"].squeeze(),
                    actions[1].squeeze(),
                    pis_vals[1][1].squeeze(),
                    reward["1"].squeeze(),
                    log_probs[1].squeeze(),
                    last_obs[1].squeeze(),
                    infos["1"],
                )

                return (
                    clss.Game(
                        agents,
                        game.agent_0_train_state,
                        game.agent_1_train_state,
                        env_state,
                        obsv,
                        key,
                    ),
                    (
                        [transition_0, transition_1],
                    ),
                )

            trajectories = {}
            advantages = {}
            targets = {}
            trajectory_update_masks = {}
            agent_rejection_points = {}
            coops = {agent: jnp.asarray(0.0) for agent in population}
            defects = {agent: jnp.asarray(0.0) for agent in population}
            completed_episodes = {agent: jnp.asarray(0.0) for agent in population}
            social_welfare_values = []
            social_welfare_masks = []
            agent_z_scores = {agent: [] for agent in population}
            received_z_scores = {agent: [] for agent in population}
            agent_td_scores = {agent: [] for agent in population}
            received_td_scores = {agent: [] for agent in population}
            agent_td_valid = {agent: [] for agent in population}
            received_td_valid = {agent: [] for agent in population}
            all_rejections_by_timestep = jnp.zeros(
                (config["NUM_STEPS"],), dtype=jnp.float32
            )
            first_rejections_by_timestep = jnp.zeros(
                (config["NUM_STEPS"],), dtype=jnp.float32
            )
            rejection_distance_sums = {
                "at_rejection": {
                    agent: jnp.asarray(0.0) for agent in population
                },
                "one_step_before": {
                    agent: jnp.asarray(0.0) for agent in population
                },
            }
            rejection_distance_counts = {
                "at_rejection": {
                    agent: jnp.asarray(0.0) for agent in population
                },
                "one_step_before": {
                    agent: jnp.asarray(0.0) for agent in population
                },
            }
            rejection_sender_reward_sums = {
                "at_rejection": {
                    agent: jnp.asarray(0.0) for agent in population
                },
                "one_step_before": {
                    agent: jnp.asarray(0.0) for agent in population
                },
            }
            rejection_sender_reward_counts = {
                "at_rejection": {
                    agent: jnp.asarray(0.0) for agent in population
                },
                "one_step_before": {
                    agent: jnp.asarray(0.0) for agent in population
                },
            }
            z_score_distance_sums = {
                "gte_0": {agent: jnp.asarray(0.0) for agent in population},
                "gte_1": {agent: jnp.asarray(0.0) for agent in population},
            }
            z_score_distance_counts = {
                "gte_0": {agent: jnp.asarray(0.0) for agent in population},
                "gte_1": {agent: jnp.asarray(0.0) for agent in population},
            }
            z_score_opponent_reward_sums = {
                "gte_0": {agent: jnp.asarray(0.0) for agent in population},
                "gte_1": {agent: jnp.asarray(0.0) for agent in population},
            }
            z_score_opponent_reward_counts = {
                "gte_0": {agent: jnp.asarray(0.0) for agent in population},
                "gte_1": {agent: jnp.asarray(0.0) for agent in population},
            }
            diagnostic_effective_rows, diagnostic_effective_valid = [], []
            diagnostic_control_rows, diagnostic_control_valid = [], []
            for pair_key, game in zip(pairings, games):
                # Collect a full rollout for this pair before moving to the next
                # pair, then compute per-player GAE on the shaped rewards.
                new_game, data = jax.lax.scan(_env_step, game, None, config["NUM_STEPS"])
                (traj_batchs,) = data
                pair_valid = selected_games[pair_key[0], pair_key[1]]
                pair_valid_float = pair_valid.astype(jnp.float32)
                agent_0_completed_steps = pair_valid_float * _broadcast_terminal_flags(
                    traj_batchs[0].info["returned_episode"],
                    traj_batchs[0].info["returned_episode"],
                ).astype(jnp.float32)
                agent_1_completed_steps = pair_valid_float * _broadcast_terminal_flags(
                    traj_batchs[1].info["returned_episode"],
                    traj_batchs[1].info["returned_episode"],
                ).astype(jnp.float32)

                coops[pair_key[0]] += jnp.sum(
                    traj_batchs[0].info["agent_step_coop"] * agent_0_completed_steps
                )
                coops[pair_key[1]] += jnp.sum(
                    traj_batchs[1].info["agent_step_coop"] * agent_1_completed_steps
                )
                defects[pair_key[0]] += jnp.sum(
                    traj_batchs[0].info["agent_step_defect"] * agent_0_completed_steps
                )
                defects[pair_key[1]] += jnp.sum(
                    traj_batchs[1].info["agent_step_defect"] * agent_1_completed_steps
                )
                completed_episodes[pair_key[0]] += jnp.sum(
                    traj_batchs[0].info["returned_episode"] * pair_valid_float
                )
                completed_episodes[pair_key[1]] += jnp.sum(
                    traj_batchs[1].info["returned_episode"] * pair_valid_float
                )
                pair_completed_episodes = jnp.logical_and(
                    traj_batchs[0].info["returned_episode"],
                    traj_batchs[1].info["returned_episode"],
                )
                social_welfare_values.append(
                    traj_batchs[0].info["returned_episode_returns"]
                    + traj_batchs[1].info["returned_episode_returns"]
                )
                social_welfare_masks.append(
                    pair_completed_episodes & pair_valid
                )

                obs_for_agent_0 = _augment_obs_with_opponent_id(
                    new_game.obsv["0"], pair_key[1], config["POP_SIZE"]
                )
                obs_for_agent_1 = _augment_obs_with_opponent_id(
                    new_game.obsv["1"], pair_key[0], config["POP_SIZE"]
                )
                last_val_0 = new_game.agent_0_train_state.apply_fn(
                    new_game.agent_0_train_state.params, obs_for_agent_0
                )[1]
                last_val_1 = new_game.agent_1_train_state.apply_fn(
                    new_game.agent_1_train_state.params, obs_for_agent_1
                )[1]

                # computes the per-timestep one-step bootstrapped return estimates
                i_one_step_q = _one_step_q_estimate(
                    traj_batchs[0].reward,
                    traj_batchs[0].value,
                    last_val_0,
                    traj_batchs[0].done,
                    config["GAMMA"],
                )
                j_one_step_q = _one_step_q_estimate(
                    traj_batchs[1].reward,
                    traj_batchs[1].value,
                    last_val_1,
                    traj_batchs[1].done,
                    config["GAMMA"],
                )

                use_same_next_state = config.get("USE_SAME_NEXT_STATE_SCORE", False)
                i_score_obs = traj_batchs[0].obs
                j_score_obs = traj_batchs[1].obs
                if use_same_next_state:
                    i_next_base = jnp.concatenate(
                        (
                            traj_batchs[0].obs[1:, ..., :-config["POP_SIZE"]],
                            obs_for_agent_0[None, ..., :-config["POP_SIZE"]],
                        ),
                        axis=0,
                    )
                    j_next_base = jnp.concatenate(
                        (
                            traj_batchs[1].obs[1:, ..., :-config["POP_SIZE"]],
                            obs_for_agent_1[None, ..., :-config["POP_SIZE"]],
                        ),
                        axis=0,
                    )
                    i_score_obs = _augment_obs_with_opponent_id(
                        i_next_base, pair_key[1], config["POP_SIZE"]
                    )
                    j_score_obs = _augment_obs_with_opponent_id(
                        j_next_base, pair_key[0], config["POP_SIZE"]
                    )

                i_q_mean, i_q_std = _counterfactual_value_stats(
                    new_game.agent_0_train_state,
                    i_score_obs,
                    pair_key[0],
                    pair_key[1],
                    config["POP_SIZE"],
                )
                j_q_mean, j_q_std = _counterfactual_value_stats(
                    new_game.agent_1_train_state,
                    j_score_obs,
                    pair_key[1],
                    pair_key[0],
                    config["POP_SIZE"],
                )

                if use_same_next_state:
                    i_next_value = new_game.agent_0_train_state.apply_fn(
                        new_game.agent_0_train_state.params, i_score_obs
                    )[1]
                    j_next_value = new_game.agent_1_train_state.apply_fn(
                        new_game.agent_1_train_state.params, j_score_obs
                    )[1]
                    i_not_done = 1.0 - traj_batchs[0].done.astype(jnp.float32)
                    j_not_done = 1.0 - traj_batchs[1].done.astype(jnp.float32)
                    i_current_q = (
                        traj_batchs[0].reward
                        + config["GAMMA"] * i_next_value * i_not_done
                    )
                    j_current_q = (
                        traj_batchs[1].reward
                        + config["GAMMA"] * j_next_value * j_not_done
                    )
                    i_alt_mean = (
                        traj_batchs[0].reward
                        + config["GAMMA"] * i_q_mean * i_not_done
                    )
                    j_alt_mean = (
                        traj_batchs[1].reward
                        + config["GAMMA"] * j_q_mean * j_not_done
                    )
                    i_return_z = (i_current_q - i_alt_mean) / jnp.maximum(
                        config["GAMMA"] * i_q_std * i_not_done, 1e-4
                    )
                    j_return_z = (j_current_q - j_alt_mean) / jnp.maximum(
                        config["GAMMA"] * j_q_std * j_not_done, 1e-4
                    )
                else:
                    i_return_z = (i_one_step_q - i_q_mean) / i_q_std
                    j_return_z = (j_one_step_q - j_q_mean) / j_q_std

                agent_0_distances = traj_batchs[0].info[
                    "distance_to_opponent_coin"
                ].astype(jnp.float32)
                agent_1_distances = traj_batchs[1].info[
                    "distance_to_opponent_coin"
                ].astype(jnp.float32)
                agent_0_original_rewards = traj_batchs[0].reward.astype(jnp.float32)
                agent_1_original_rewards = traj_batchs[1].reward.astype(jnp.float32)
                for threshold_name, threshold in (("gte_0", 0.0), ("gte_1", 1.0)):
                    agent_0_threshold_mask = (
                        (i_return_z >= threshold).astype(jnp.float32)
                        * pair_valid_float
                    )
                    agent_1_threshold_mask = (
                        (j_return_z >= threshold).astype(jnp.float32)
                        * pair_valid_float
                    )
                    z_score_distance_sums[threshold_name][pair_key[0]] += jnp.sum(
                        agent_0_distances * agent_0_threshold_mask
                    )
                    z_score_distance_sums[threshold_name][pair_key[1]] += jnp.sum(
                        agent_1_distances * agent_1_threshold_mask
                    )
                    z_score_distance_counts[threshold_name][pair_key[0]] += jnp.sum(
                        agent_0_threshold_mask
                    )
                    z_score_distance_counts[threshold_name][pair_key[1]] += jnp.sum(
                        agent_1_threshold_mask
                    )
                    z_score_opponent_reward_sums[threshold_name][
                        pair_key[0]
                    ] += jnp.sum(
                        agent_1_original_rewards * agent_0_threshold_mask
                    )
                    z_score_opponent_reward_sums[threshold_name][
                        pair_key[1]
                    ] += jnp.sum(
                        agent_0_original_rewards * agent_1_threshold_mask
                    )
                    z_score_opponent_reward_counts[threshold_name][
                        pair_key[0]
                    ] += jnp.sum(agent_0_threshold_mask)
                    z_score_opponent_reward_counts[threshold_name][
                        pair_key[1]
                    ] += jnp.sum(agent_1_threshold_mask)
                
                agent_z_scores[pair_key[0]].append(i_return_z)
                agent_z_scores[pair_key[1]].append(j_return_z)
                received_z_scores[pair_key[1]].append(i_return_z)
                received_z_scores[pair_key[0]].append(j_return_z)

                i_td = i_one_step_q - traj_batchs[0].value
                j_td = j_one_step_q - traj_batchs[1].value
                i_td_score, j_td_score = jnp.zeros_like(i_td), jnp.zeros_like(j_td)
                if not use_z_score_matching:
                    i_rejection_points = jnp.zeros_like(i_return_z, dtype=jnp.int32)
                    j_rejection_points = jnp.zeros_like(j_return_z, dtype=jnp.int32)
                elif config["USE_PROBABILISTIC_REJECTIONS"]:
                    meaningful_rejection_z = config.get(
                        "MEANINGFUL_REJECTION_Z", -1.0
                    )
                    use_shifted_acceptance = meaningful_rejection_z > 1.0
                    acceptance_cutoff = jnp.where(
                        use_shifted_acceptance, meaningful_rejection_z, 0.0
                    )
                    acceptance_shift = jnp.where(
                        use_shifted_acceptance, meaningful_rejection_z, 0.0
                    )
                    i_accept_probabilities = jnp.where(
                        i_return_z >= acceptance_cutoff,
                        1,
                        jnp.exp(i_return_z - acceptance_shift),
                    )
                    j_accept_probabilities = jnp.where(
                        j_return_z >= acceptance_cutoff,
                        1,
                        jnp.exp(j_return_z - acceptance_shift),
                    )

                    # get matrices of random numbers of equal size to i/j_return_z
                    key, subkey_i, subkey_j = jax.random.split(key, 3)

                    random_matrix_i = jax.random.uniform(
                        subkey_i,
                        shape=i_return_z.shape,
                        minval=0.0,
                        maxval=1.0,
                    )

                    random_matrix_j = jax.random.uniform(
                        subkey_j,
                        shape=j_return_z.shape,
                        minval=0.0,
                        maxval=1.0,
                    )

                    # accept if the i/j_return_z is > the respective random number, reject otherwise

                    i_rejection_points = jnp.where(i_accept_probabilities <= random_matrix_i, 1, 0)
                    j_rejection_points = jnp.where(j_accept_probabilities <= random_matrix_j, 1, 0)
                    i_proposed, j_proposed = i_rejection_points, j_rejection_points

                    if config.get("USE_TD_REJECTION_GATE", False):
                        i_td_valid = jnp.logical_not(traj_batchs[0].done) & pair_valid
                        j_td_valid = jnp.logical_not(traj_batchs[1].done) & pair_valid
                        minimum_scale = config.get("TD_GATE_MIN_SCALE", 1e-4)
                        i_td_score = _robust_standardize(
                            i_td, i_td_valid, minimum_scale
                        )
                        j_td_score = _robust_standardize(
                            j_td, j_td_valid, minimum_scale
                        )
                        damage_threshold = config.get("VALUE_DAMAGE_THRESHOLD", -1.0)
                        meaningful_z = config.get("MEANINGFUL_REJECTION_Z", -1.0)
                        i_rejection_points *= (
                            (i_return_z <= meaningful_z)
                            & (i_td_score <= damage_threshold)
                            & i_td_valid
                        ).astype(jnp.int32)
                        j_rejection_points *= (
                            (j_return_z <= meaningful_z)
                            & (j_td_score <= damage_threshold)
                            & j_td_valid
                        ).astype(jnp.int32)
                    elif config.get("USE_TEMPORAL_CONFIRMATION", False):
                        confirmation_steps = int(
                            config.get("REJECTION_CONFIRMATION_STEPS", 3)
                        )

                        def _confirmed(z):
                            negative = z < 0
                            confirmed = jnp.ones_like(negative)
                            for lag in range(confirmation_steps):
                                shifted = (
                                    negative
                                    if lag == 0
                                    else jnp.concatenate(
                                        (
                                            jnp.zeros_like(negative[:lag]),
                                            negative[:-lag],
                                        ),
                                        axis=0,
                                    )
                                )
                                confirmed &= shifted
                            return confirmed & (
                                z <= config.get("MEANINGFUL_REJECTION_Z", -1.0)
                            )

                        i_rejection_points *= _confirmed(i_return_z).astype(jnp.int32)
                        j_rejection_points *= _confirmed(j_return_z).astype(jnp.int32)
                    if config.get("USE_TD_REJECTION_GATE", False):
                        agent_td_scores[pair_key[0]].append(i_td_score)
                        agent_td_scores[pair_key[1]].append(j_td_score)
                        received_td_scores[pair_key[1]].append(i_td_score)
                        received_td_scores[pair_key[0]].append(j_td_score)
                        agent_td_valid[pair_key[0]].append(i_td_valid)
                        agent_td_valid[pair_key[1]].append(j_td_valid)
                        received_td_valid[pair_key[1]].append(i_td_valid)
                        received_td_valid[pair_key[0]].append(j_td_valid)
                else:
                    # if not using probabilistic rejections, use hardcoded threshold instead
                    i_rejection_points = jnp.where(i_return_z <= config["PUNISH_Z"], 1, 0)
                    j_rejection_points = jnp.where(j_return_z <= config["PUNISH_Z"], 1, 0)
                if not (use_z_score_matching and config["USE_PROBABILISTIC_REJECTIONS"]):
                    i_proposed, j_proposed = i_rejection_points, j_rejection_points

                if config.get("IGNORE_EDGE_REJECTIONS", False):
                    rollout_t = jnp.arange(config["NUM_STEPS"])[:, None]
                    rejection_window = (
                        (rollout_t >= 10)
                        & (rollout_t < config["NUM_STEPS"] - 10)
                    ).astype(jnp.int32)
                    i_rejection_points *= rejection_window
                    j_rejection_points *= rejection_window

                if config.get("RANDOMIZE_SINGLE_REJECTION_TIMING", False):
                    key, randomize_key = jax.random.split(key)
                    eligible_timesteps = (
                        rejection_window
                        if config.get("IGNORE_EDGE_REJECTIONS", False)
                        else None
                    )
                    i_rejection_points, j_rejection_points = (
                        randomize_single_rejection_timing(
                            randomize_key,
                            i_rejection_points,
                            j_rejection_points,
                            eligible_timesteps,
                        )
                    )
                elif config.get("RANDOMIZE_REJECTION_TIMING", False):
                    eligible_timesteps = (
                        rejection_window
                        if config.get("IGNORE_EDGE_REJECTIONS", False)
                        else None
                    )
                    if config["CUT_OUT_AFTER_FIRST_REJECT"]:
                        key, randomize_key = jax.random.split(key)
                        i_rejection_points, j_rejection_points = (
                            randomize_single_rejection_timing(
                                randomize_key,
                                i_rejection_points,
                                j_rejection_points,
                                eligible_timesteps,
                            )
                        )
                    else:
                        key, randomize_key_i, randomize_key_j = jax.random.split(key, 3)
                        i_rejection_points = randomize_rejection_timing(
                            randomize_key_i, i_rejection_points, eligible_timesteps
                        )
                        j_rejection_points = randomize_rejection_timing(
                            randomize_key_j, j_rejection_points, eligible_timesteps
                        )

                agent_0_incoming_rejections = (
                    j_rejection_points.astype(jnp.float32) * pair_valid_float
                )
                agent_1_incoming_rejections = (
                    i_rejection_points.astype(jnp.float32) * pair_valid_float
                )
                rejection_distance_sums["at_rejection"][pair_key[0]] += jnp.sum(
                    agent_0_distances * agent_0_incoming_rejections
                )
                rejection_distance_sums["at_rejection"][pair_key[1]] += jnp.sum(
                    agent_1_distances * agent_1_incoming_rejections
                )
                rejection_distance_counts["at_rejection"][pair_key[0]] += jnp.sum(
                    agent_0_incoming_rejections
                )
                rejection_distance_counts["at_rejection"][pair_key[1]] += jnp.sum(
                    agent_1_incoming_rejections
                )

                no_previous_state = jnp.zeros_like(
                    traj_batchs[0].done[:1], dtype=bool
                )
                previous_state_is_same_episode = jnp.concatenate(
                    (
                        no_previous_state,
                        jnp.logical_not(traj_batchs[0].done[:-1]),
                    ),
                    axis=0,
                )
                previous_agent_0_distances = jnp.concatenate(
                    (jnp.zeros_like(agent_0_distances[:1]), agent_0_distances[:-1]),
                    axis=0,
                )
                previous_agent_1_distances = jnp.concatenate(
                    (jnp.zeros_like(agent_1_distances[:1]), agent_1_distances[:-1]),
                    axis=0,
                )
                agent_0_previous_rejections = (
                    agent_0_incoming_rejections
                    * previous_state_is_same_episode.astype(jnp.float32)
                )
                agent_1_previous_rejections = (
                    agent_1_incoming_rejections
                    * previous_state_is_same_episode.astype(jnp.float32)
                )
                rejection_distance_sums["one_step_before"][pair_key[0]] += jnp.sum(
                    previous_agent_0_distances * agent_0_previous_rejections
                )
                rejection_distance_sums["one_step_before"][pair_key[1]] += jnp.sum(
                    previous_agent_1_distances * agent_1_previous_rejections
                )
                rejection_distance_counts["one_step_before"][
                    pair_key[0]
                ] += jnp.sum(agent_0_previous_rejections)
                rejection_distance_counts["one_step_before"][
                    pair_key[1]
                ] += jnp.sum(agent_1_previous_rejections)

                agent_0_sent_rejections = (
                    i_rejection_points.astype(jnp.float32) * pair_valid_float
                )
                agent_1_sent_rejections = (
                    j_rejection_points.astype(jnp.float32) * pair_valid_float
                )
                rejection_sender_reward_sums["at_rejection"][
                    pair_key[0]
                ] += jnp.sum(agent_0_original_rewards * agent_0_sent_rejections)
                rejection_sender_reward_sums["at_rejection"][
                    pair_key[1]
                ] += jnp.sum(agent_1_original_rewards * agent_1_sent_rejections)
                rejection_sender_reward_counts["at_rejection"][
                    pair_key[0]
                ] += jnp.sum(agent_0_sent_rejections)
                rejection_sender_reward_counts["at_rejection"][
                    pair_key[1]
                ] += jnp.sum(agent_1_sent_rejections)

                previous_agent_0_rewards = jnp.concatenate(
                    (
                        jnp.zeros_like(agent_0_original_rewards[:1]),
                        agent_0_original_rewards[:-1],
                    ),
                    axis=0,
                )
                previous_agent_1_rewards = jnp.concatenate(
                    (
                        jnp.zeros_like(agent_1_original_rewards[:1]),
                        agent_1_original_rewards[:-1],
                    ),
                    axis=0,
                )
                agent_0_previous_sent_rejections = (
                    agent_0_sent_rejections
                    * previous_state_is_same_episode.astype(jnp.float32)
                )
                agent_1_previous_sent_rejections = (
                    agent_1_sent_rejections
                    * previous_state_is_same_episode.astype(jnp.float32)
                )
                rejection_sender_reward_sums["one_step_before"][
                    pair_key[0]
                ] += jnp.sum(
                    previous_agent_0_rewards * agent_0_previous_sent_rejections
                )
                rejection_sender_reward_sums["one_step_before"][
                    pair_key[1]
                ] += jnp.sum(
                    previous_agent_1_rewards * agent_1_previous_sent_rejections
                )
                rejection_sender_reward_counts["one_step_before"][
                    pair_key[0]
                ] += jnp.sum(agent_0_previous_sent_rejections)
                rejection_sender_reward_counts["one_step_before"][
                    pair_key[1]
                ] += jnp.sum(agent_1_previous_sent_rejections)

                rejection_points = jnp.logical_or(i_rejection_points, j_rejection_points)

                # mask out all trajectory data after first rejection point

                rejection_points_int = rejection_points.astype(jnp.int32)
                keep_through_first_rejection = (
                    jnp.cumsum(rejection_points_int, axis=0) - rejection_points_int
                ) == 0
                pair_all_rejections, pair_first_rejections = (
                    _rejection_counts_by_timestep(
                        i_rejection_points,
                        j_rejection_points,
                        keep_through_first_rejection,
                        pair_valid_float,
                    )
                )
                all_rejections_by_timestep = (
                    all_rejections_by_timestep + pair_all_rejections
                )
                first_rejections_by_timestep = (
                    first_rejections_by_timestep + pair_first_rejections
                )
                if config.get("SAVE_BEHAVIOR_DATA", False):
                    pair_seed = pair_key[0] * config["POP_SIZE"] + pair_key[1]
                    control_key_i = jax.random.fold_in(key, pair_seed * 2)
                    control_key_j = jax.random.fold_in(key, pair_seed * 2 + 1)
                    directed = (
                        (pair_key[0], pair_key[1], traj_batchs[0], traj_batchs[1], i_return_z, i_one_step_q, i_q_mean, i_q_std, i_td, i_td_score, i_proposed, i_rejection_points),
                        (pair_key[1], pair_key[0], traj_batchs[1], traj_batchs[0], j_return_z, j_one_step_q, j_q_mean, j_q_std, j_td, j_td_score, j_proposed, j_rejection_points),
                    )
                    for direction, control_key in zip(directed, (control_key_i, control_key_j)):
                        (rejector, rejectee, own, opponent, z, q, alt_mean, alt_std,
                         td, td_score, proposed, rejected) = direction
                        effective = rejected.astype(bool) & keep_through_first_rejection & pair_valid
                        eligible = (~rejection_points) & keep_through_first_rejection & pair_valid
                        er, ev, cr, cv = pack_pair_diagnostics(
                            rejector, rejectee, own.action, opponent.action, own.reward,
                            opponent.reward, own.value, q, alt_mean, alt_std, z, td,
                            td_score, opponent.info["agent_step_coop"],
                            opponent.info["agent_step_defect"], proposed,
                            effective, eligible,
                            jax.random.uniform(control_key, (config["NUM_STEPS"] * config["NUM_ENVS"],)),
                        )
                        diagnostic_effective_rows.append(er); diagnostic_effective_valid.append(ev)
                        diagnostic_control_rows.append(cr); diagnostic_control_valid.append(cv)

                # Penalise an agent at timesteps where the opponent's one-step
                # bootstrapped action-value estimate falls below the z-threshold.
                shaped_i_rewards = traj_batchs[0].reward - (
                    j_rejection_points * i_one_step_q
                )
                shaped_j_rewards = traj_batchs[1].reward - (
                    i_rejection_points * j_one_step_q
                )

                # simulate an end of episode when an agent is rejected
                if config.get("USE_ASYMMETRIC_HARD_BOUNDARY", False):
                    new_dones_i = jnp.logical_or(
                        traj_batchs[0].done, j_rejection_points
                    )
                    new_dones_j = jnp.logical_or(
                        traj_batchs[1].done, i_rejection_points
                    )
                else:
                    new_dones_i = jnp.logical_or(
                        traj_batchs[0].done, rejection_points
                    )
                    new_dones_j = jnp.logical_or(
                        traj_batchs[1].done, rejection_points
                    )

                if config["USE_SHAPED_REWARDS"]:
                    rewards_i = shaped_i_rewards
                    rewards_j = shaped_j_rewards
                else:
                    rewards_i = traj_batchs[0].reward
                    rewards_j = traj_batchs[1].reward

                traj_batchs = [
                    clss.Transition(
                        new_dones_i,
                        #traj_batchs[0].done,
                        traj_batchs[0].action,
                        traj_batchs[0].value,
                        rewards_i,
                        traj_batchs[0].log_prob,
                        traj_batchs[0].obs,
                        traj_batchs[0].info,
                    ),
                    clss.Transition(
                        new_dones_j,
                        #traj_batchs[1].done,
                        traj_batchs[1].action,
                        traj_batchs[1].value,
                        rewards_j,
                        traj_batchs[1].log_prob,
                        traj_batchs[1].obs,
                        traj_batchs[1].info,
                    ),
                ]

                advantage_agent_0, target_agent_0 = trn.calculate_gae(
                    traj_batchs[0], last_val_0, config["GAMMA"], config["GAE_LAMBDA"]
                )
                advantage_agent_1, target_agent_1 = trn.calculate_gae(
                    traj_batchs[1], last_val_1, config["GAMMA"], config["GAE_LAMBDA"]
                )

                trajectories[pair_key] = traj_batchs
                advantages[pair_key] = jnp.asarray([advantage_agent_0, advantage_agent_1])
                targets[pair_key] = jnp.asarray([target_agent_0, target_agent_1])
                trajectory_update_masks[pair_key] = keep_through_first_rejection.astype(jnp.float32)
                agent_rejection_points[pair_key] = jnp.asarray(
                    [i_rejection_points, j_rejection_points]
                )

            agent_z_score_metrics = {}
            population_z_score_metrics = {}
            social_welfare_stats = _masked_summary_stats(
                jnp.stack(social_welfare_values),
                jnp.stack(social_welfare_masks),
            )
            social_welfare_metrics = {
                f"social_welfare/{stat_name}": stat_value
                for stat_name, stat_value in social_welfare_stats.items()
            }
            rejection_distance_metrics = {}
            for timing in ("at_rejection", "one_step_before"):
                for agent in population:
                    rejection_distance_metrics[
                        f"rejection_distance/{timing}/agent_{agent}"
                    ] = _ratio_or_zero(
                        rejection_distance_sums[timing][agent],
                        rejection_distance_counts[timing][agent],
                    )
                rejection_distance_metrics[
                    f"rejection_distance/{timing}/population"
                ] = _ratio_or_zero(
                    jnp.sum(
                        jnp.asarray(
                            [
                                rejection_distance_sums[timing][agent]
                                for agent in population
                            ]
                        )
                    ),
                    jnp.sum(
                        jnp.asarray(
                            [
                                rejection_distance_counts[timing][agent]
                                for agent in population
                            ]
                        )
                    ),
                )
            rejection_sender_reward_metrics = {}
            for timing in ("at_rejection", "one_step_before"):
                for agent in population:
                    rejection_sender_reward_metrics[
                        f"rejection_sender_reward/{timing}/agent_{agent}"
                    ] = _ratio_or_zero(
                        rejection_sender_reward_sums[timing][agent],
                        rejection_sender_reward_counts[timing][agent],
                    )
                rejection_sender_reward_metrics[
                    f"rejection_sender_reward/{timing}/population"
                ] = _ratio_or_zero(
                    jnp.sum(
                        jnp.asarray(
                            [
                                rejection_sender_reward_sums[timing][agent]
                                for agent in population
                            ]
                        )
                    ),
                    jnp.sum(
                        jnp.asarray(
                            [
                                rejection_sender_reward_counts[timing][agent]
                                for agent in population
                            ]
                        )
                    ),
                )
            z_score_distance_metrics = {}
            for threshold_name in ("gte_0", "gte_1"):
                for agent in population:
                    z_score_distance_metrics[
                        f"z_score_distance/{threshold_name}/agent_{agent}"
                    ] = _ratio_or_zero(
                        z_score_distance_sums[threshold_name][agent],
                        z_score_distance_counts[threshold_name][agent],
                    )
                z_score_distance_metrics[
                    f"z_score_distance/{threshold_name}/population"
                ] = _ratio_or_zero(
                    jnp.sum(
                        jnp.asarray(
                            [
                                z_score_distance_sums[threshold_name][agent]
                                for agent in population
                            ]
                        )
                    ),
                    jnp.sum(
                        jnp.asarray(
                            [
                                z_score_distance_counts[threshold_name][agent]
                                for agent in population
                            ]
                        )
                    ),
                )
            z_score_opponent_reward_metrics = {}
            for threshold_name in ("gte_0", "gte_1"):
                for agent in population:
                    z_score_opponent_reward_metrics[
                        f"z_score_opponent_reward/{threshold_name}/agent_{agent}"
                    ] = _ratio_or_zero(
                        z_score_opponent_reward_sums[threshold_name][agent],
                        z_score_opponent_reward_counts[threshold_name][agent],
                    )
                z_score_opponent_reward_metrics[
                    f"z_score_opponent_reward/{threshold_name}/population"
                ] = _ratio_or_zero(
                    jnp.sum(
                        jnp.asarray(
                            [
                                z_score_opponent_reward_sums[threshold_name][agent]
                                for agent in population
                            ]
                        )
                    ),
                    jnp.sum(
                        jnp.asarray(
                            [
                                z_score_opponent_reward_counts[threshold_name][agent]
                                for agent in population
                            ]
                        )
                    ),
                )
            agent_z_score_metrics = directed_score_metrics(
                agent_z_scores, received_z_scores,
                summary_prefix="z_score_summaries",
                population_prefix="z_scores",
                legacy_given_prefix="z_score_summaries",
            )
            td_score_metrics = {}
            if use_z_score_matching and config.get("USE_TD_REJECTION_GATE", False):
                td_score_metrics = directed_score_metrics(
                    agent_td_scores, received_td_scores,
                    summary_prefix="td_score_summaries",
                    population_prefix="td_scores",
                    given_masks=agent_td_valid,
                    received_masks=received_td_valid,
                )

            key, subkey = jax.random.split(key)
            keys_for_updates = jax.random.split(subkey, config["POP_SIZE"])

            def _empty_loss():
                return {
                    "total_loss": jnp.asarray(0.0),
                    "actor_loss": jnp.asarray(0.0),
                    "critic_loss": jnp.asarray(0.0),
                    "entropy": jnp.asarray(0.0),
                    "ratio": jnp.asarray(0.0),
                }

            agent_avg_losses = {}
            infos = {}
            opponent_rewards_yielded = {}
            avg_received_rejections = {}

            # perform updates
            for agent in population:
                opponents = [opp for opp in population if opp != agent]
                agent_update_conditions = selected_games[agent, jnp.asarray(opponents)]
                # Core change vs the fixed file:
                # there is no `data_keys` reconstruction and no duplicated
                # opponent slots. Each opponent appears exactly once here.
                pooled_dones = []
                pooled_actions = []
                pooled_values = []
                pooled_rewards = []
                pooled_log_probs = []
                pooled_obs = []
                pooled_info_re = []
                pooled_info_rel = []
                pooled_info_rer = []
                pooled_opponent_re = []
                pooled_opponent_rer = []
                pooled_advantages = []
                pooled_targets = []
                pooled_update_masks = []
                pooled_incoming_rejection_points = []
                pooled_pair_rejection_points = []

                for opp in opponents:
                    # Pull this agent's side of the stored pair trajectory via a
                    # direct pair lookup. This avoids the duplicated-opponent
                    # indexing logic from the fixed implementation's
                    # `data_keys` / `indices` assembly.
                    pair_key = (max(agent, opp), min(agent, opp))
                    agent_index = 0 if agent == pair_key[0] else 1
                    opp_index = 1 - agent_index
                    pooled_dones.append(trajectories[pair_key][agent_index].done)
                    pooled_actions.append(trajectories[pair_key][agent_index].action)
                    pooled_values.append(trajectories[pair_key][agent_index].value)
                    pooled_rewards.append(trajectories[pair_key][agent_index].reward)
                    pooled_log_probs.append(trajectories[pair_key][agent_index].log_prob)
                    pooled_obs.append(trajectories[pair_key][agent_index].obs)
                    pooled_info_re.append(
                        trajectories[pair_key][agent_index].info["returned_episode"]
                    )
                    pooled_info_rel.append(
                        trajectories[pair_key][agent_index].info["returned_episode_lengths"]
                    )
                    pooled_info_rer.append(
                        trajectories[pair_key][agent_index].info["returned_episode_returns"]
                    )
                    pooled_opponent_re.append(
                        trajectories[pair_key][opp_index].info["returned_episode"]
                    )
                    pooled_opponent_rer.append(
                        trajectories[pair_key][opp_index].info["returned_episode_returns"]
                    )
                    pooled_advantages.append(advantages[pair_key][agent_index])
                    pooled_targets.append(targets[pair_key][agent_index])
                    pooled_update_masks.append(trajectory_update_masks[pair_key])
                    pooled_incoming_rejection_points.append(
                        agent_rejection_points[pair_key][opp_index]
                    )
                    pooled_pair_rejection_points.append(
                        jnp.logical_or(
                            agent_rejection_points[pair_key][0],
                            agent_rejection_points[pair_key][1],
                        )
                    )

                agent_dones = jnp.stack(pooled_dones)
                agent_actions = jnp.stack(pooled_actions)
                agent_values = jnp.stack(pooled_values)
                agent_rewards = jnp.stack(pooled_rewards)
                agent_log_probs = jnp.stack(pooled_log_probs)
                agent_obs = jnp.stack(pooled_obs)
                agent_info_re = jnp.stack(pooled_info_re)
                agent_info_rel = jnp.stack(pooled_info_rel)
                agent_info_rer = jnp.stack(pooled_info_rer)
                opponent_info_re = jnp.stack(pooled_opponent_re)
                opponent_info_rer = jnp.stack(pooled_opponent_rer)
                agent_advantages = jnp.stack(pooled_advantages)
                agent_targets = jnp.stack(pooled_targets)
                agent_update_masks = jnp.stack(pooled_update_masks)
                agent_incoming_rejection_points = jnp.stack(
                    pooled_incoming_rejection_points
                )
                agent_pair_rejection_points = jnp.stack(
                    pooled_pair_rejection_points
                )
                
                if config["CUT_OUT_AFTER_FIRST_REJECT"]:
                    sample_mask = (
                        agent_update_conditions[:, None, None].astype(jnp.float32)
                        * agent_update_masks.astype(jnp.float32)
                    )
                else:
                    sample_mask = (
                        agent_update_conditions[:, None, None].astype(jnp.float32)
                        * jnp.ones_like(agent_rewards, dtype=jnp.float32)
                    )

                def _reshape_batch(x):
                    # Core change vs the fixed file:
                    # collapse (opponent, step, env) into one pooled sample axis
                    # before PPO, instead of scanning PPO updates over opponent.
                    return x.reshape((config["AGENT_BATCH_SIZE"],) + x.shape[3:])

                batch_transition = clss.Transition(
                    agent_dones,
                    agent_actions,
                    agent_values,
                    agent_rewards,
                    agent_log_probs,
                    agent_obs,
                    {
                        "returned_episode": agent_info_re,
                        "returned_episode_lengths": agent_info_rel,
                        "returned_episode_returns": agent_info_rer,
                    },
                )

                if config["USE_ACCESS_ADVANTAGE"]:
                    active_opponent_samples = (
                        agent_update_conditions[:, None, None].astype(bool)
                        & agent_update_masks.astype(bool)
                    )
                    first_pair_rejections = (
                        agent_pair_rejection_points.astype(bool)
                        & agent_update_masks.astype(bool)
                        & agent_update_conditions[:, None, None].astype(bool)
                    )
                    access_advantages = trn.calculate_pair_local_access_advantages(
                        train_states[agent].params,
                        train_states[agent].apply_fn,
                        agent_obs,
                        jnp.asarray(opponents, dtype=jnp.int32),
                        agent,
                        active_opponent_samples,
                        first_pair_rejections,
                        agent_dones,
                        config["POP_SIZE"],
                        config["GAMMA"],
                        config["GAE_LAMBDA"],
                        config["ACCESS_ADVANTAGE_TEMPERATURE"],
                    )
                else:
                    access_advantages = jnp.zeros_like(agent_advantages)

                if config["USE_META_ADVANTAGE"]:
                    meta_mask = sample_mask.astype(agent_advantages.dtype)

                    env_counts = jnp.sum(meta_mask, axis=2)
                    # average advantages over vectorised envs
                    mean_advantages = (
                        jnp.sum(agent_advantages * meta_mask, axis=2)
                        / jnp.maximum(env_counts, 1.0)
                    )
                    
                    opponent_mask = env_counts > 0
                    # then average mean_advantages over opponents
                    
                    if config["USE_POP_SIZE_AS_DENOM"]:
                        visible_incoming_rejections = (
                            agent_incoming_rejection_points.astype(meta_mask.dtype)
                            * meta_mask
                        )
                        has_been_rejected_by_timestep = (
                            jnp.cumsum(visible_incoming_rejections, axis=1) > 0
                        )
                        if config.get("REDUCE_DENOM_ON_FIRST_REJECT", True):
                            opponent_has_rejected_me = jnp.any(
                                has_been_rejected_by_timestep, axis=2
                            ).astype(meta_mask.dtype)
                        else:
                            opponent_has_rejected_me = jnp.mean(
                                has_been_rejected_by_timestep.astype(meta_mask.dtype),
                                axis=2,
                            )
                        rejected_by_count = jnp.sum(
                            opponent_has_rejected_me, axis=0
                        )
                        denom = jnp.maximum(
                            config["POP_SIZE"] - rejected_by_count, 1.0
                        )
                    else:
                        denom = jnp.maximum(jnp.sum(opponent_mask, axis=0), 1.0)
                    
                    mean_op_advantages = (
                        jnp.sum(mean_advantages * opponent_mask, axis=0)
                        / denom
                    )

                    # then subtract that mean from the original advantages
                    meta_advantages = agent_advantages - mean_op_advantages[None, :, None]
                    meta_advantages = meta_advantages + access_advantages

                    flat_advantages = _reshape_batch(meta_advantages)
                else:
                    flat_advantages = _reshape_batch(
                        agent_advantages + access_advantages
                    )


                flat_transition = jax.tree.map(_reshape_batch, batch_transition)
                
                flat_targets = _reshape_batch(agent_targets)
                flat_mask = _reshape_batch(sample_mask).astype(jnp.float32)

                def _update_minbatch(train_state, batch_info):
                    traj_batch, mb_advantages, mb_targets, mb_mask = batch_info
                    has_valid_samples = jnp.any(mb_mask > 0)

                    def _apply_update(train_state):
                        grad_fn = jax.value_and_grad(pooled_loss_fn, has_aux=True)
                        total_loss, grads = grad_fn(
                            train_state.params,
                            traj_batch,
                            mb_advantages,
                            mb_targets,
                            mb_mask,
                            network,
                            config["CLIP_EPS"],
                            config["VF_COEF"],
                            config["ENT_COEF"],
                        )
                        train_state = train_state.apply_gradients(grads=grads)
                        loss_info = {
                            "total_loss": total_loss[0],
                            "actor_loss": total_loss[1][1],
                            "critic_loss": total_loss[1][0],
                            "entropy": total_loss[1][2],
                            "ratio": _weighted_mean(total_loss[1][3], mb_mask),
                        }
                        return train_state, loss_info
                    
                    def _skip_update(train_state):
                        return train_state, _empty_loss()

                    return jax.lax.cond(
                        has_valid_samples,
                        _apply_update,
                        _skip_update,
                        train_state,
                    )

                def _run_update(train_state_rng):
                    train_state, update_rng = train_state_rng

                    def _ppo_epoch(carry, unused):
                        train_state, epoch_rng = carry
                        epoch_rng, perm_rng = jax.random.split(epoch_rng)
                        # Core change vs the fixed file:
                        # shuffle all of this agent's experience together in one
                        # PPO epoch, which removes the opponent-order dependence
                        # introduced by sequential per-opponent updates.
                        permutation = jax.random.permutation(
                            perm_rng, config["AGENT_BATCH_SIZE"]
                        )
                        shuffled_batch = jax.tree.map(
                            lambda x: jnp.take(x, permutation, axis=0),
                            (flat_transition, flat_advantages, flat_targets, flat_mask),
                        )
                        minibatches = jax.tree.map(
                            lambda x: x.reshape(
                                (config["NUM_MINIBATCHES"], config["MINIBATCH_SIZE"])
                                + x.shape[1:]
                            ),
                            shuffled_batch,
                        )
                        train_state, loss_info = jax.lax.scan(
                            _update_minbatch, train_state, minibatches
                        )
                        return (train_state, epoch_rng), loss_info

                    (train_state, _), loss_info = jax.lax.scan(
                        _ppo_epoch,
                        (train_state, update_rng),
                        None,
                        config["UPDATE_EPOCHS"],
                    )
                    loss_info = jax.tree.map(jnp.mean, loss_info)
                    return train_state, loss_info

                train_state, loss = _run_update(
                    (train_states[agent], keys_for_updates[agent])
                )

                train_states[agent] = train_state
                agent_avg_losses[str(agent)] = loss
                avg_received_rejections[agent] = (
                    _average_received_rejections_per_pair_rollout(
                        agent_incoming_rejection_points,
                        agent_update_conditions,
                    )
                )

                infos[str(agent)] = {
                    # Keep the historical W&B key, but make it the requested
                    # count of rejection decisions received during this rollout.
                    "returned_episode": jnp.sum(
                        agent_incoming_rejection_points.astype(jnp.float32)
                        * agent_update_conditions[:, None, None].astype(jnp.float32)
                    ),
                    "returned_episode_lengths": _weighted_mean(
                        jnp.mean(agent_info_rel, axis=(1, 2)),
                        agent_update_conditions,
                    ),
                    "returned_episode_returns": _mean_completed_episode_value(
                        agent_info_rer,
                        agent_info_re,
                        agent_update_conditions,
                    ),
                }
                opponent_rewards_yielded[str(agent)] = _mean_completed_episode_value(
                    opponent_info_rer,
                    opponent_info_re,
                    agent_update_conditions,
                )

            def callback(metric):
                log_payload = {}
                update_idx = int(_scalarize_metric_value(metric["logging/update"]))

                for key, value in metric.items():
                    if key == "logging/update":
                        continue

                    if key == "rejections/agent_total_by_timestep":
                        chart_every = int(
                            config.get("LOG_REJECTIONS_BY_TIMESTEP_EVERY", 10)
                        )
                        if (
                            log_rejections_by_timestep
                            and chart_every > 0
                            and update_idx % chart_every == 0
                        ):
                            rejection_counts = np.asarray(value, dtype=np.float32)
                            if rejection_counts.ndim > 1:
                                rejection_counts = rejection_counts.reshape(
                                    (-1, rejection_counts.shape[-1])
                                ).mean(axis=0)
                            else:
                                rejection_counts = rejection_counts.reshape(-1)
                            rejection_proportions = _normalise_rejection_counts(
                                rejection_counts
                            )

                            log_payload["rejection_plots/agent_total_by_timestep"] = (
                                wandb.plot.line_series(
                                    xs=list(range(rejection_counts.shape[0])),
                                    ys=[rejection_proportions.tolist()],
                                    keys=["proportion_of_rejections"],
                                    title=(
                                        "Distribution of first rejection points by rollout timestep"
                                        if config["CUT_OUT_AFTER_FIRST_REJECT"]
                                        else "Proportion of agent rejections by rollout timestep"
                                    ),
                                    xname="timestep",
                                )
                            )
                        continue

                    log_payload[key] = float(_scalarize_metric_value(value))

                wandb.log(log_payload)

            metric = {}
            for agent in population:
                for info_key in infos[str(agent)]:
                    metric[f"avg_{info_key}_agent_{agent}"] = infos[str(agent)][info_key]
                for loss_key in agent_avg_losses[str(agent)]:
                    metric[f"avg_{loss_key}_agent_{agent}"] = agent_avg_losses[str(agent)][
                        loss_key
                    ]

            aggregates = {}
            for dict_key in metric:
                metric_key, _ = dict_key.split("_agent_")
                aggregates["aggregates/" + metric_key] = 0

            for dict_key in aggregates:
                aggregates[dict_key] = jnp.array(
                    [
                        metric[
                            f"{dict_key.removeprefix('aggregates/')}_agent_{agent}"
                        ]
                        for agent in population
                    ]
                ).mean()

            agent_coop_episode_metrics = {
                f"agent_avg_coops_per_episode/agent_{agent}": _safe_divide(
                    coops[agent], completed_episodes[agent]
                )
                for agent in population
            }
            agent_defect_episode_metrics = {
                f"agent_avg_defects_per_episode/agent_{agent}": _safe_divide(
                    defects[agent], completed_episodes[agent]
                )
                for agent in population
            }
            total_population_coops = jnp.sum(
                jnp.asarray([coops[agent] for agent in population], dtype=jnp.float32)
            )
            total_population_defects = jnp.sum(
                jnp.asarray([defects[agent] for agent in population], dtype=jnp.float32)
            )
            total_population_episodes = jnp.sum(
                jnp.asarray(
                    [completed_episodes[agent] for agent in population],
                    dtype=jnp.float32,
                )
            )
            population_episode_metrics = {
                "population_avg_coops_per_episode": _safe_divide(
                    total_population_coops, total_population_episodes
                ),
                "population_avg_defects_per_episode": _safe_divide(
                    total_population_defects, total_population_episodes
                ),
            }
            final_metric = metric | aggregates
            final_metric = final_metric | {
                f"yielded_opponent_reward/agent_{agent}": opponent_rewards_yielded[
                    str(agent)
                ]
                for agent in population
            }
            final_metric = final_metric | {
                "aggregates/avg_yielded_opponent_reward": jnp.mean(
                    jnp.asarray(
                        [opponent_rewards_yielded[str(agent)] for agent in population]
                    )
                )
            }
            final_metric = final_metric | {
                # Preserve the existing scalar's through-first-rejection semantics.
                "rejections/agent_total": jnp.sum(first_rejections_by_timestep)
            }
            final_metric = final_metric | {
                f"rejections/avg_received_per_episode/agent_{agent}":
                    avg_received_rejections[agent]
                for agent in population
            }
            final_metric = final_metric | {
                "rejections/population_avg_received_per_episode": jnp.mean(
                    jnp.asarray(
                        [avg_received_rejections[agent] for agent in population]
                    )
                )
            }
            received_rejections_per_yielded_reward = {
                agent: _ratio_or_zero(
                    avg_received_rejections[agent],
                    opponent_rewards_yielded[str(agent)],
                )
                for agent in population
            }
            final_metric = final_metric | {
                f"ratios/received_rejections_per_yielded_reward/agent_{agent}":
                    received_rejections_per_yielded_reward[agent]
                for agent in population
            }
            final_metric = final_metric | {
                "ratios/population_received_rejections_per_yielded_reward":
                    _ratio_or_zero(
                        jnp.mean(
                            jnp.asarray(
                                [
                                    avg_received_rejections[agent]
                                    for agent in population
                                ]
                            )
                        ),
                        jnp.mean(
                            jnp.asarray(
                                [
                                    opponent_rewards_yielded[str(agent)]
                                    for agent in population
                                ]
                            )
                        ),
                    )
            }
            if log_rejections_by_timestep:
                final_metric = final_metric | {
                    "rejections/agent_total_by_timestep": (
                        first_rejections_by_timestep
                        if config["CUT_OUT_AFTER_FIRST_REJECT"]
                        else all_rejections_by_timestep
                    )
                }
            # This is used internally as the custom-chart x coordinate and is
            # explicitly filtered out by the callback rather than logged to W&B.
            final_metric = final_metric | {"logging/update": time_counter}
            final_metric = final_metric | agent_coop_episode_metrics
            final_metric = final_metric | agent_defect_episode_metrics
            final_metric = final_metric | population_episode_metrics
            final_metric = final_metric | social_welfare_metrics
            final_metric = final_metric | rejection_distance_metrics
            final_metric = final_metric | rejection_sender_reward_metrics
            final_metric = final_metric | z_score_distance_metrics
            final_metric = final_metric | z_score_opponent_reward_metrics
            if config.get("SAVE_BEHAVIOR_DATA", False):
                final_metric |= {
                    "behavior_counts/cooperations": total_population_coops,
                    "behavior_counts/defections": total_population_defects,
                    "behavior_counts/completed_agent_episodes": total_population_episodes,
                }
            if config.get("SAVE_BEHAVIOR_DATA", False):
                jax.experimental.io_callback(
                    write_behavior_update, None, seed_index, time_counter, final_metric,
                    {"values": jnp.concatenate(diagnostic_effective_rows), "valid": jnp.concatenate(diagnostic_effective_valid)},
                    {"values": jnp.concatenate(diagnostic_control_rows), "valid": jnp.concatenate(diagnostic_control_valid)},
                )
            final_metric = final_metric | agent_z_score_metrics | td_score_metrics

            key, rng = jax.random.split(key)
            if not config.get("LOG_VECTORIZED_SEEDS_POST_TRAINING", False):
                jax.experimental.io_callback(callback, None, final_metric)

            time_counter += 1
            runner_state = (
                train_states,
                selected_games,
                time_counter,
                rng,
            )
            scan_metric = (
                final_metric
                if config.get("LOG_VECTORIZED_SEEDS_POST_TRAINING", False)
                else metric
            )
            return runner_state, scan_metric

        _, subkey = jax.random.split(key)
        runner_state = (
            initial_train_states,
            selected_games,
            time_counter,
            subkey,
        )
        runner_state, metric = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metric}

    return train


@hydra.main(version_base=None, config_path="config", config_name="ippo_ff_coin_game_pc")
def main(config):
    config = OmegaConf.to_container(config)
    print(f"Running experiment with:\n \
    USE_PROBABILISTIC_REJECTIONS: {config['USE_PROBABILISTIC_REJECTIONS']}\n \
    PUNISH_Z: {config['PUNISH_Z']}\n \
    USE_SHAPED_REWARDS: {config['USE_SHAPED_REWARDS']}\n \
    CUT_OUT_AFTER_FIRST_REJECT: {config['CUT_OUT_AFTER_FIRST_REJECT']}\n \
    USE_SAME_NEXT_STATE_SCORE: {config['USE_SAME_NEXT_STATE_SCORE']}\n \
    USE_TEMPORAL_CONFIRMATION: {config['USE_TEMPORAL_CONFIRMATION']}\n \
    REJECTION_CONFIRMATION_STEPS: {config['REJECTION_CONFIRMATION_STEPS']}\n \
    USE_TD_REJECTION_GATE: {config['USE_TD_REJECTION_GATE']}\n \
    MEANINGFUL_REJECTION_Z: {config['MEANINGFUL_REJECTION_Z']}\n \
    VALUE_DAMAGE_THRESHOLD: {config['VALUE_DAMAGE_THRESHOLD']}\n \
    TD_GATE_MIN_SCALE: {config['TD_GATE_MIN_SCALE']}\n \
    USE_ASYMMETRIC_HARD_BOUNDARY: {config['USE_ASYMMETRIC_HARD_BOUNDARY']}\n \
    IGNORE_EDGE_REJECTIONS: {config['IGNORE_EDGE_REJECTIONS']}\n \
    RANDOMIZE_REJECTION_TIMING: {config['RANDOMIZE_REJECTION_TIMING']}\n \
    RANDOMIZE_SINGLE_REJECTION_TIMING: {config['RANDOMIZE_SINGLE_REJECTION_TIMING']}\n \
    USE_META_ADVANTAGE: {config['USE_META_ADVANTAGE']}\n \
    USE_POP_SIZE_AS_DENOM: {config['USE_POP_SIZE_AS_DENOM']}\n \
    REDUCE_DENOM_ON_FIRST_REJECT: {config['REDUCE_DENOM_ON_FIRST_REJECT']}\n \
    USE_ACCESS_ADVANTAGE: {config['USE_ACCESS_ADVANTAGE']}\n \
    LOG_VECTORIZED_SEEDS_POST_TRAINING: {config['LOG_VECTORIZED_SEEDS_POST_TRAINING']}\n \
    SAVE_BEHAVIOR_DATA: {config['SAVE_BEHAVIOR_DATA']}\n \
    POP_SIZE: {config['POP_SIZE']}\n \
    PARTNERSHIP_MODE: {config['PARTNERSHIP_MODE']}\n \
    NUM_PARTNERS: {config['NUM_PARTNERS']}\n \
    REMATCH_FREQUENCY: {config['REMATCH_FREQUENCY']}\n \
    ")
    
    name_token = f"{config['PARTNERSHIP_MODE']}"
    if config['PARTNERSHIP_MODE'] != "z_score":
        if config['PARTNERSHIP_MODE'] == "random_k":
            name_token += f"_k={config['NUM_PARTNERS']}"
    
        config["USE_SHAPED_REWARDS"] = False
        config["CUT_OUT_AFTER_FIRST_REJECT"] = False
        config["USE_META_ADVANTAGE"] = False
        config["USE_POP_SIZE_AS_DENOM"] = False
        config["USE_ACCESS_ADVANTAGE"] = False
        if config['PARTNERSHIP_MODE'] != "fixed_one":
            name_token += f"rematch_freq_{config['REMATCH_FREQUENCY']}"
    else:
        if config['USE_PROBABILISTIC_REJECTIONS']:
            name_token += "_prob_rej"
        if config['USE_SHAPED_REWARDS']:
            name_token += "_shaped"
        if config['CUT_OUT_AFTER_FIRST_REJECT']:
            name_token += "_cut_after_first_rej"
        if config['USE_SAME_NEXT_STATE_SCORE']:
            name_token += "_same_next_score"
        if config['USE_TEMPORAL_CONFIRMATION'] and not config['USE_TD_REJECTION_GATE']:
            name_token += f"_confirm_{config['REJECTION_CONFIRMATION_STEPS']}"
        if config['USE_TD_REJECTION_GATE']:
            name_token += "_td_gate"
        if config['USE_ASYMMETRIC_HARD_BOUNDARY']:
            name_token += "_asym_hard"
        if config['IGNORE_EDGE_REJECTIONS']:
            name_token += "_ignore_edge_rej"
        if config['RANDOMIZE_REJECTION_TIMING']:
            name_token += "_random_rej_timing"
        if config['RANDOMIZE_SINGLE_REJECTION_TIMING']:
            name_token += "_single_random_rej_timing"
        if config['USE_META_ADVANTAGE']:
            name_token += "_meta_adv"
        if config['USE_ACCESS_ADVANTAGE']:
            name_token += "_access_adv"


    generated_run_name = f"SEED_{config['SEED']}_{name_token}"
    wandb.init(
        name=config.get("WANDB_RUN_NAME") or generated_run_name,
        group="final_experiments",
        entity=config["ENTITY"],
        project=config["PROJECT"],
        tags=["IPPO", "FF", "COIN_GAME", "POOLED_UPDATE"],
        config=config,
        mode=config["WANDB_MODE"],
    )

    if config.get("SAVE_BEHAVIOR_DATA", False):
        path = configure_behavior_data(config["BEHAVIOR_DATA_DIR"], "coin_game")
        print(f"Saving behavior diagnostics to {path}")
    rng = jax.random.PRNGKey(config["SEED"])
    rngs = jax.random.split(rng, config["NUM_SEEDS"])
    train_jit = jax.jit(make_train(config))
    out = jax.vmap(train_jit)(rngs, jnp.arange(config["NUM_SEEDS"], dtype=jnp.int32))

    if config.get("LOG_VECTORIZED_SEEDS_POST_TRAINING", False):
        log_vectorized_seed_metrics(
            out["metrics"],
            num_seeds=config["NUM_SEEDS"],
            num_updates=config["NUM_UPDATES"],
            log_rejections_by_timestep=config["LOG_REJECTIONS_BY_TIMESTEP"],
            rejection_chart_every=config["LOG_REJECTIONS_BY_TIMESTEP_EVERY"],
            first_rejections_only=config["CUT_OUT_AFTER_FIRST_REJECT"],
        )

    train_states, _, _, _ = out["runner_state"]
    dir_path = os.path.dirname(os.path.realpath(__file__))
    seed_idx = 0
    save_env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    manifest = _build_checkpoint_manifest(
        config,
        action_dim=save_env.action_space("0").n,
        obs_dim=save_env.observation_space().shape[-1],
    )

    def take_seed(ts, i):
        return jax.tree_util.tree_map(lambda x: x[i], ts)

    for agent, train_state in train_states.items():
        ts_single = take_seed(train_state, seed_idx)
        ckpt_dir = (
            f"{dir_path}/models/punish_z/z={config['PUNISH_Z']}_agent_{agent}_model_seed_{config['SEED']}"
        )
        checkpoints.save_checkpoint(
            ckpt_dir=ckpt_dir,
            target=ts_single,
            step=0,
            overwrite=True,
            keep=2,
        )
        with open(
            os.path.join(ckpt_dir, "renderer_policy_config.json"),
            "w",
            encoding="ascii",
        ) as manifest_file:
            json.dump(manifest, manifest_file, indent=2, sort_keys=True)

    if config.get("SAVE_BEHAVIOR_DATA", False):
        jax.effects_barrier()
        close_behavior_data()
    print("Done.")
    wandb.finish()


if __name__ == "__main__":
    main()
