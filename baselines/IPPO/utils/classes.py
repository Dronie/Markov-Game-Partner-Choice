from typing import NamedTuple

import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import distrax

from jaxmarl.wrappers.baselines import LogEnvState

class Actor(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        activation = nn.relu if self.activation == "relu" else nn.tanh
        x = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = activation(x)
        x = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = activation(x)
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)
        return distrax.Categorical(logits=logits)


class Critic(nn.Module):
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        activation = nn.relu if self.activation == "relu" else nn.tanh
        x = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = activation(x)
        x = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = activation(x)
        v = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)
        return jnp.squeeze(v, axis=-1)


class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    def setup(self):
        self.actor = Actor(self.action_dim, self.activation)
        self.critic = Critic(self.activation)

    def __call__(self, x):
        pi = self.actor(x)
        v = self.critic(x)
        return pi, v

class Transition(NamedTuple):
    '''
    Used to store transition data
    '''
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray

class Game(NamedTuple):
    '''
    Used to store game-relevant data
    '''
    pair: jax.Array
    agent_0_train_state: TrainState
    agent_1_train_state: TrainState
    env_state: LogEnvState
    obsv: dict
    key: jax.Array
