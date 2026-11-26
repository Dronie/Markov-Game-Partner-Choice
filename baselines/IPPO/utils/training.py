import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


def calculate_pair_local_access_advantages(
    params,
    apply_fn,
    observations,
    opponent_ids,
    agent_id,
    active_opponent_samples,
    first_pair_rejections,
    partnership_boundaries,
    pop_size,
    gamma,
    gae_lambda,
    temperature=1.0,
):
    """Calculate pair-local traces of changes in accessible-partner value.

    The value of the accessible set is a soft maximum (log-sum-exp) over the
    critic's values for every currently accessible opponent, plus a zero-valued
    waiting option.  Removing an opponent therefore never increases access
    value, while removing a low-valued option among better alternatives has
    little effect.

    Although each marginal access change is priced using the full accessible
    set, it is placed only in the trajectory of the pair whose first rejection
    caused that change.  The change is then propagated backwards within that
    pair/environment trajectory, without crossing a partnership boundary.

    Args:
        observations: ``(opponent, step, env, obs_dim)`` observations whose
            final ``pop_size`` entries contain the current opponent one-hot.
        opponent_ids: Population id for each row of ``observations``.
        active_opponent_samples: ``(opponent, step, env)`` mask that is true
            through the first rejection for selected opponents.
        first_pair_rejections: Pair-local first-rejection event mask with the
            same leading shape.
        partnership_boundaries: Done/boundary mask used to prevent traces from
            crossing rejection or environment episode boundaries.
    """
    observations = jnp.asarray(observations)
    opponent_ids = jnp.asarray(opponent_ids, dtype=jnp.int32)
    active_opponent_samples = jnp.asarray(active_opponent_samples, dtype=bool)
    first_pair_rejections = jnp.asarray(first_pair_rejections, dtype=bool)
    partnership_boundaries = jnp.asarray(partnership_boundaries, dtype=bool)
    temperature = jnp.asarray(temperature, dtype=jnp.float32)

    base_observations = observations[..., :-pop_size]
    candidate_ids = jnp.arange(pop_size, dtype=jnp.int32)

    def _values_with_candidate(candidate_id):
        candidate_one_hot = jax.nn.one_hot(
            candidate_id, pop_size, dtype=observations.dtype
        )
        candidate_one_hot = jnp.broadcast_to(
            candidate_one_hot,
            base_observations.shape[:-1] + (pop_size,),
        )
        candidate_observations = jnp.concatenate(
            (base_observations, candidate_one_hot), axis=-1
        )
        return apply_fn(params, candidate_observations)[1]

    # (candidate, current-opponent trajectory, step, env)
    candidate_values = jax.vmap(_values_with_candidate)(candidate_ids)

    # Translate rows in the pooled opponent batch back into population ids.
    # This gives the accessible candidate set at every timestep/environment.
    active_by_candidate = jnp.zeros(
        (pop_size,) + active_opponent_samples.shape[1:], dtype=bool
    ).at[opponent_ids].set(active_opponent_samples)
    active_by_candidate = active_by_candidate.at[agent_id].set(False)
    access_before_mask = active_by_candidate[:, None, :, :]

    # For each current-opponent trajectory, price removal of only that
    # trajectory's opponent from the otherwise identical accessible set.
    removed_candidate = jax.nn.one_hot(
        opponent_ids, pop_size, dtype=bool
    ).T[:, :, None, None]
    access_after_mask = access_before_mask & ~removed_candidate

    def _access_value(access_mask):
        scaled_values = candidate_values / temperature
        masked_values = jnp.where(access_mask, scaled_values, -jnp.inf)
        # A zero-valued waiting option keeps the value finite if no partner is
        # accessible. Shape: (1, current-opponent, step, env).
        wait_option = jnp.zeros(
            (1,) + candidate_values.shape[1:], dtype=scaled_values.dtype
        )
        return temperature * logsumexp(
            jnp.concatenate((wait_option, masked_values), axis=0), axis=0
        )

    marginal_access_delta = (
        _access_value(access_after_mask) - _access_value(access_before_mask)
    )
    access_event_deltas = jnp.where(
        first_pair_rejections,
        marginal_access_delta,
        0.0,
    )

    # Scan backwards over time. An event delta at a rejection is retained, but
    # the boundary prevents post-rejection experience from flowing through it;
    # earlier steps in this same pair can still inherit the delta.
    event_deltas_by_time = jnp.swapaxes(access_event_deltas, 0, 1)
    boundaries_by_time = jnp.swapaxes(partnership_boundaries, 0, 1)

    def _trace_step(next_access_advantage, inputs):
        event_delta, boundary = inputs
        access_advantage = event_delta + (
            gamma
            * gae_lambda
            * (1.0 - boundary.astype(event_delta.dtype))
            * next_access_advantage
        )
        return access_advantage, access_advantage

    _, access_advantages_by_time = jax.lax.scan(
        _trace_step,
        jnp.zeros_like(event_deltas_by_time[-1]),
        (event_deltas_by_time, boundaries_by_time),
        reverse=True,
    )
    return jnp.swapaxes(access_advantages_by_time, 0, 1)

def calculate_gae(traj_batch, last_val, gamma, gae_lambda):
    '''
    ### Summary
    Calculates advantages and targets based on Generalised Advantage Estimation (GAE).

    ### Description
    Uses `jax.lax.scan` to scan over a trajectory batch, calculating the advantage of each transition.
    The value of the each transision is then added to each advantage to generate the targets.
    
    ### Args:
     - **traj_batch** (*Transision*): A Transision object containing a single agents' trajectory,
     - **last_val** (*jnp.ndarray*): An array of floats with the value of the last transition for each parallel environment,
     - **gamma** (*float*): Gamma parameter,
     - **gae_lambda** (*float*): Lambda parameter.

    ### Returns:
     - **tuple**: (*jnp.ndarray*, *jnp.ndarray*)
        - **advantages**: Array of advantages for each transisiton in the given trajectory,
        - **targets**: Array of update targets for each transition.
    '''
    def _get_advantages(gae_and_next_value, transition):
        '''
        Calculates advantages for a given transition
        '''
        gae, next_value = gae_and_next_value
        done, value, reward = (
            transition.done,
            transition.value,
            transition.reward,
        )
        
        delta = reward + gamma * next_value * (1 - done) - value
        gae = (
            delta
            + gamma * gae_lambda * (1 - done) * gae
        )
        return (gae, value), gae

    _, advantages = jax.lax.scan(
        _get_advantages,
        (jnp.zeros_like(last_val), last_val),
        traj_batch,
        reverse=True, # If true, scans from the end of xs to the beginning
        unroll=8, # Higer = less computation more compilation time
    )
    # if terminal state,
    #   gae estimation = r - V(s_t)
    #   target = r
    # So this will only have a punishing impact if the value of the state is 
    # indeed positive.
    return advantages, advantages + traj_batch.value
