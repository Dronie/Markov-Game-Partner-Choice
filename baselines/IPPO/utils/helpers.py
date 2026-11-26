import jax
import jax.numpy as jnp
import utils.classes as clss


def construct_game_from_pair(env, num_envs, pair, current_train_states, key):
    '''
    ### Summary
    Function that constructs a `Game` object for a, given, pair of agents
    
    ### Description
    Given a pair of agents, a new environment state is initialised and packaged,
    alongside the train states of those agents, into a Game object.

    ### Args:
     - **env** (*compatible environment class*): An initialised environment object,
     - **num_envs** (*int*): Number of environments to initialise in parallel,
     - **pair** (*jnp.ndarray*): Array of two integers indicating the agents' indicies,
     - **current_train_states** (*dict `{int: flax.training.TrainState}`*): Dictionary containing the population's train states,
     - **key** (*jax.random.PRNGKey*): A PRNG key.
    
    ### Returns:
     - *Game*: Game object containing all data relevant to the game between two agents.
    '''
    pair_i, pair_j = pair
    agent_0_ts = current_train_states[pair_i]
    agent_1_ts = current_train_states[pair_j]

    key, reset_key = jax.random.split(key)
    reset_rng = jax.random.split(reset_key, num_envs)
    obsv, env_state = jax.vmap(env.reset)(reset_rng)

    return clss.Game(
        jnp.asarray([pair_i, pair_j], dtype=jnp.int32),
        agent_0_ts,
        agent_1_ts,
        env_state,
        obsv,
        key
    )
