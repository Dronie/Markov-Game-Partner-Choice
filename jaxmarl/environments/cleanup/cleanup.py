import os
import shutil
import subprocess
import sys

import jax
import jax.numpy as jnp
from typing import Dict, Optional, Tuple

import chex

from jaxmarl.environments import spaces
from jaxmarl.environments.multi_agent_env import MultiAgentEnv


@chex.dataclass
class EnvState:
    red_pos: jnp.ndarray
    blue_pos: jnp.ndarray
    apples: jnp.ndarray  # (5,) mask over APPLE_SPAWN_POINTS
    river_clean: jnp.ndarray  # (10,) mask over RIVER_POINTS
    inner_t: int
    outer_t: int
    red_collected: jnp.ndarray
    blue_collected: jnp.ndarray


MOVES = jnp.array(
    [
        [0, 1],   # right
        [0, -1],  # left
        [1, 0],   # up
        [-1, 0],  # down
        [0, 0],   # stay
    ],
    dtype=jnp.int8,
)

RIVER_POINTS = jnp.array(
    [
        [0, 0],
        [0, 1],
        [0, 2],
        [0, 3],
        [0, 4],
        [1, 0],
        [1, 1],
        [1, 2],
        [1, 3],
        [1, 4],
    ],
    dtype=jnp.int8,
)

APPLE_SPAWN_POINTS = jnp.array(
    [
        [4, 0],
        [4, 1],
        [4, 2],
        [4, 3],
        [4, 4],
    ],
    dtype=jnp.int8,
)


class Cleanup(MultiAgentEnv):
    """Two-agent Cleanup environment on a 5x5 grid."""

    def __init__(
        self,
        num_inner_steps: int = 100,
        num_outer_steps: int = 10,
        cnn: bool = False,
        egocentric: bool = False,
        shared_rewards: bool = False,
        river_dirty_prob: float = 0.7,
        apple_respawn_denominator: float = 25.0,
    ):
        super().__init__(num_agents=2)
        self.agents = [str(i) for i in range(2)]
        self.grid_size = 5
        self.num_apples = APPLE_SPAWN_POINTS.shape[0]
        self.num_river_cells = RIVER_POINTS.shape[0]
        self.river_dirty_prob = river_dirty_prob
        self.apple_respawn_denominator = apple_respawn_denominator

        def _clip_position(pos: jnp.ndarray) -> jnp.ndarray:
            return jnp.clip(pos, 0, self.grid_size - 1)

        def _abs_position(state: EnvState) -> Dict[str, jnp.ndarray]:
            # Channels: self, other, apples, dirty-river
            obs_red = jnp.zeros((self.grid_size, self.grid_size, 4), dtype=jnp.int8)
            obs_red = obs_red.at[state.red_pos[0], state.red_pos[1], 0].set(1)
            obs_red = obs_red.at[state.blue_pos[0], state.blue_pos[1], 1].set(1)

            def place_apple(i, acc):
                pos = APPLE_SPAWN_POINTS[i]
                return jnp.where(state.apples[i], acc.at[pos[0], pos[1], 2].set(1), acc)

            obs_red = jax.lax.fori_loop(0, self.num_apples, place_apple, obs_red)

            river_dirty = ~state.river_clean.astype(jnp.bool_)

            def place_dirty(i, acc):
                pos = RIVER_POINTS[i]
                return jnp.where(river_dirty[i], acc.at[pos[0], pos[1], 3].set(1), acc)

            obs_red = jax.lax.fori_loop(0, self.num_river_cells, place_dirty, obs_red)

            obs_blue = jnp.stack(
                [obs_red[:, :, 1], obs_red[:, :, 0], obs_red[:, :, 2], obs_red[:, :, 3]],
                axis=-1,
            )
            return {self.agents[0]: obs_red, self.agents[1]: obs_blue}

        def _relative_obs(
            ego_pos: jnp.ndarray,
            other_pos: jnp.ndarray,
            apples_mask: jnp.ndarray,
            river_clean_mask: jnp.ndarray,
        ) -> jnp.ndarray:
            obs = jnp.zeros((self.grid_size, self.grid_size, 4), dtype=jnp.int8)
            center = jnp.array([2, 2], dtype=jnp.int8)
            obs = obs.at[center[0], center[1], 0].set(1)

            rel_other = other_pos - ego_pos + center
            other_valid = jnp.all((rel_other >= 0) & (rel_other < self.grid_size))
            obs = jnp.where(
                other_valid,
                obs.at[rel_other[0], rel_other[1], 1].set(1),
                obs,
            )

            def place_rel_apple(i, acc):
                rel = APPLE_SPAWN_POINTS[i] - ego_pos + center
                valid = jnp.all((rel >= 0) & (rel < self.grid_size))
                return jnp.where(
                    apples_mask[i] & valid,
                    acc.at[rel[0], rel[1], 2].set(1),
                    acc,
                )

            obs = jax.lax.fori_loop(0, self.num_apples, place_rel_apple, obs)

            river_dirty = ~river_clean_mask.astype(jnp.bool_)

            def place_rel_dirty(i, acc):
                rel = RIVER_POINTS[i] - ego_pos + center
                valid = jnp.all((rel >= 0) & (rel < self.grid_size))
                return jnp.where(
                    river_dirty[i] & valid,
                    acc.at[rel[0], rel[1], 3].set(1),
                    acc,
                )

            obs = jax.lax.fori_loop(0, self.num_river_cells, place_rel_dirty, obs)
            return obs

        def _state_to_obs(state: EnvState) -> Dict[str, jnp.ndarray]:
            if egocentric:
                obs0 = _relative_obs(
                    state.red_pos,
                    state.blue_pos,
                    state.apples,
                    state.river_clean,
                )
                obs1 = _relative_obs(
                    state.blue_pos,
                    state.red_pos,
                    state.apples,
                    state.river_clean,
                )
                obs = {self.agents[0]: obs0, self.agents[1]: obs1}
            else:
                obs = _abs_position(state)

            if not cnn:
                return {agent: obs[agent].reshape(-1) for agent in self.agents}
            return obs

        def _extract_actions(actions: Dict[str, int]) -> Tuple[int, int]:
            if self.agents[0] in actions and self.agents[1] in actions:
                return actions[self.agents[0]], actions[self.agents[1]]
            vals = list(actions.values())
            return vals[0], vals[1]

        def _step(key: chex.PRNGKey, state: EnvState, actions: Dict[str, int]):
            action_0, action_1 = _extract_actions(actions)

            # Start-of-timestep river degradation.
            key, river_key, respawn_key, choice_key, reset_key = jax.random.split(key, 5)
            river_event_key, river_choice_key = jax.random.split(river_key)
            river_clean_now = state.river_clean.astype(jnp.bool_)
            clean_count_now = river_clean_now.astype(jnp.int32).sum()
            # The river dirtying event is a single Bernoulli trial per timestep.
            # If it fires, exactly one uniformly random clean river tile turns dirty.
            should_dirty_one = (
                jax.random.uniform(river_event_key, ()) < self.river_dirty_prob
            ) & (clean_count_now > 0)
            clean_logits = jnp.where(
                river_clean_now,
                jnp.zeros((self.num_river_cells,), dtype=jnp.float32),
                jnp.full((self.num_river_cells,), -jnp.inf, dtype=jnp.float32),
            )
            dirty_idx = jax.random.categorical(river_choice_key, clean_logits)
            dirty_one_hot = jax.nn.one_hot(
                dirty_idx, self.num_river_cells, dtype=jnp.bool_
            )
            turns_dirty = should_dirty_one & dirty_one_hot
            river_after_decay = river_clean_now & (~turns_dirty)

            # Start-of-timestep respawn driven by number of clean river cells.
            clean_count = river_after_decay.astype(jnp.float32).sum()
            respawn_prob = clean_count / self.apple_respawn_denominator
            empty_mask = ~state.apples.astype(jnp.bool_)

            # Keep harvest constraint: no respawn where a player is standing.
            red_occupied_spawn = jnp.all(APPLE_SPAWN_POINTS == state.red_pos, axis=1)
            blue_occupied_spawn = jnp.all(APPLE_SPAWN_POINTS == state.blue_pos, axis=1)
            empty_mask = empty_mask & (~(red_occupied_spawn | blue_occupied_spawn))

            empty_count = empty_mask.astype(jnp.int32).sum()
            should_respawn = (jax.random.uniform(respawn_key, ()) < respawn_prob) & (empty_count > 0)

            empty_logits = jnp.where(
                empty_mask,
                jnp.zeros((self.num_apples,), dtype=jnp.float32),
                jnp.full((self.num_apples,), -jnp.inf, dtype=jnp.float32),
            )
            chosen_idx = jax.random.categorical(choice_key, empty_logits)
            respawn_one_hot = jax.nn.one_hot(chosen_idx, self.num_apples, dtype=jnp.bool_)
            apples_before_move = state.apples.astype(jnp.bool_) | (should_respawn & respawn_one_hot)

            # Agent movement with no shared occupancy. Entering the other agent's
            # current cell is blocked; simultaneous moves into the same cell use a
            # random tie-break so only one agent enters.
            proposed_red_pos = _clip_position(state.red_pos + MOVES[action_0])
            proposed_blue_pos = _clip_position(state.blue_pos + MOVES[action_1])
            red_hits_blue = jnp.all(proposed_red_pos == state.blue_pos)
            blue_hits_red = jnp.all(proposed_blue_pos == state.red_pos)
            blocked_red_pos = jnp.where(red_hits_blue, state.red_pos, proposed_red_pos)
            blocked_blue_pos = jnp.where(blue_hits_red, state.blue_pos, proposed_blue_pos)
            same_target = jnp.all(proposed_red_pos == proposed_blue_pos)
            key, tie_key = jax.random.split(key)
            red_wins_tie = jax.random.bernoulli(tie_key)
            new_red_pos = jnp.where(
                same_target & (~red_wins_tie), state.red_pos, blocked_red_pos
            )
            new_blue_pos = jnp.where(
                same_target & red_wins_tie, state.blue_pos, blocked_blue_pos
            )

            # River cleaning by walking over river cells (no reward).
            red_on_river = jnp.all(new_red_pos == RIVER_POINTS, axis=1)
            blue_on_river = jnp.all(new_blue_pos == RIVER_POINTS, axis=1)
            river_dirty_after_decay = ~river_after_decay
            red_cleans_this_step = (red_on_river & river_dirty_after_decay).astype(
                jnp.float32
            ).sum()
            blue_cleans_this_step = (blue_on_river & river_dirty_after_decay).astype(
                jnp.float32
            ).sum()
            river_next = river_after_decay | red_on_river | blue_on_river

            # Apple collection rewards.
            red_on_apple = jnp.all(new_red_pos == APPLE_SPAWN_POINTS, axis=1)
            blue_on_apple = jnp.all(new_blue_pos == APPLE_SPAWN_POINTS, axis=1)
            red_collected_mask = red_on_apple & apples_before_move
            blue_collected_mask = blue_on_apple & apples_before_move
            collected_mask = red_collected_mask | blue_collected_mask

            red_reward = red_collected_mask.astype(jnp.float32).sum()
            blue_reward = blue_collected_mask.astype(jnp.float32).sum()
            next_apples = apples_before_move & (~collected_mask)

            next_red_collected = state.red_collected + jnp.zeros(
                num_outer_steps, dtype=jnp.int16
            ).at[state.outer_t].set(red_reward.astype(jnp.int16))
            next_blue_collected = state.blue_collected + jnp.zeros(
                num_outer_steps, dtype=jnp.int16
            ).at[state.outer_t].set(blue_reward.astype(jnp.int16))

            next_state = EnvState(
                red_pos=new_red_pos,
                blue_pos=new_blue_pos,
                apples=next_apples.astype(jnp.int8),
                river_clean=river_next.astype(jnp.int8),
                inner_t=state.inner_t + 1,
                outer_t=state.outer_t,
                red_collected=next_red_collected,
                blue_collected=next_blue_collected,
            )

            obs = _state_to_obs(next_state)
            reset_inner = next_state.inner_t == num_inner_steps
            reset_obs, reset_state = _reset(reset_key)

            next_state = EnvState(
                red_pos=jnp.where(reset_inner, reset_state.red_pos, next_state.red_pos),
                blue_pos=jnp.where(reset_inner, reset_state.blue_pos, next_state.blue_pos),
                apples=jnp.where(reset_inner, reset_state.apples, next_state.apples),
                river_clean=jnp.where(reset_inner, reset_state.river_clean, next_state.river_clean),
                inner_t=jnp.where(reset_inner, jnp.zeros_like(next_state.inner_t), next_state.inner_t),
                outer_t=jnp.where(reset_inner, next_state.outer_t + 1, next_state.outer_t),
                red_collected=next_state.red_collected,
                blue_collected=next_state.blue_collected,
            )

            obs = {
                agent: jnp.where(reset_inner, reset_obs[agent], obs[agent])
                for agent in self.agents
            }

            red_reward = jnp.where(reset_inner, 0.0, red_reward)
            blue_reward = jnp.where(reset_inner, 0.0, blue_reward)

            if shared_rewards:
                shared = red_reward + blue_reward
                rewards = {self.agents[0]: shared, self.agents[1]: shared}
            else:
                rewards = {self.agents[0]: red_reward, self.agents[1]: blue_reward}

            dones = {agent: reset_inner for agent in self.agents}
            dones["__all__"] = reset_inner
            infos = {
                "step_agent_apple_collects": jnp.array(
                    [red_reward, blue_reward], dtype=jnp.float32
                ),
                "step_agent_river_cleans": jnp.array(
                    [red_cleans_this_step, blue_cleans_this_step], dtype=jnp.float32
                ),
            }
            return obs, next_state, rewards, dones, infos

        def _reset(key: jnp.ndarray) -> Tuple[Dict[str, jnp.ndarray], EnvState]:
            del key
            empty_stats = jnp.zeros((num_outer_steps,), dtype=jnp.int16)
            state = EnvState(
                red_pos=jnp.array([2, 1], dtype=jnp.int8),
                blue_pos=jnp.array([2, 3], dtype=jnp.int8),
                apples=jnp.ones((self.num_apples,), dtype=jnp.int8),
                river_clean=jnp.ones((self.num_river_cells,), dtype=jnp.int8),
                inner_t=0,
                outer_t=0,
                red_collected=empty_stats,
                blue_collected=empty_stats,
            )
            return _state_to_obs(state), state

        self.step = _step
        self.reset = _reset
        self.cnn = cnn

    @property
    def name(self) -> str:
        return "Cleanup-v1"

    @property
    def num_actions(self) -> int:
        return 5

    def action_space(self, agent_id=None) -> spaces.Discrete:
        return spaces.Discrete(5)

    def get_legal_moves(self) -> jnp.ndarray:
        return jnp.ones(5)

    def observation_space(self) -> spaces.Box:
        shape = (5, 5, 4) if self.cnn else (100,)
        return spaces.Box(low=0, high=1, shape=shape, dtype=jnp.uint8)

    def state_space(self) -> spaces.Box:
        shape = (5, 5, 4) if self.cnn else (100,)
        return spaces.Box(low=0, high=1, shape=shape, dtype=jnp.uint8)

    def render(self, state: EnvState):
        import numpy as np
        from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
        from matplotlib.figure import Figure
        from PIL import Image

        fig = Figure((6, 3))
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(121)
        ax.imshow(
            np.zeros((self.grid_size, self.grid_size)),
            cmap="Greys",
            vmin=0,
            vmax=1,
            aspect="equal",
            interpolation="none",
            origin="lower",
            extent=[0, self.grid_size, 0, self.grid_size],
        )
        ax.set_aspect("equal")
        ax.set_xticks(jnp.arange(1, self.grid_size + 1))
        ax.set_yticks(jnp.arange(1, self.grid_size + 1))
        ax.grid()

        # River markers.
        for i, pos in enumerate(RIVER_POINTS):
            color = "cyan" if state.river_clean[i] else "black"
            ax.annotate(
                "~",
                fontsize=20,
                color=color,
                xy=(pos[0], pos[1]),
                xycoords="data",
                xytext=(pos[0] + 0.35, pos[1] + 0.35),
            )

        for i, pos in enumerate(APPLE_SPAWN_POINTS):
            if state.apples[i]:
                ax.annotate(
                    "A",
                    fontsize=14,
                    color="green",
                    xy=(pos[0], pos[1]),
                    xycoords="data",
                    xytext=(pos[0] + 0.35, pos[1] + 0.35),
                )

        red_pos = jnp.squeeze(state.red_pos)
        blue_pos = jnp.squeeze(state.blue_pos)
        ax.annotate(
            "R",
            fontsize=16,
            color="red",
            xy=(red_pos[0], red_pos[1]),
            xycoords="data",
            xytext=(red_pos[0] + 0.35, red_pos[1] + 0.35),
        )
        ax.annotate(
            "B",
            fontsize=16,
            color="blue",
            xy=(blue_pos[0], blue_pos[1]),
            xycoords="data",
            xytext=(blue_pos[0] + 0.35, blue_pos[1] + 0.35),
        )

        ax2 = fig.add_subplot(122)
        clean_count = int(state.river_clean.sum())
        ax2.text(0.0, 0.9, f"Timestep: {state.inner_t}")
        ax2.text(0.0, 0.75, f"Episode: {state.outer_t}")
        ax2.text(0.0, 0.6, f"River clean cells: {clean_count}/5")
        ax2.text(0.0, 0.45, f"Respawn p: {clean_count / 10.0:.2f}")
        ax2.text(0.0, 0.3, f"Red collected: {state.red_collected[state.outer_t].sum()}")
        ax2.text(0.0, 0.15, f"Blue collected: {state.blue_collected[state.outer_t].sum()}")
        ax2.axis("off")

        canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        return Image.fromarray(buf[..., :3])


if __name__ == "__main__":
    import distrax
    import flax.linen as nn
    import numpy as np
    import optax
    import pygame
    from flax.linen.initializers import constant, orthogonal
    from flax.training import checkpoints
    from flax.training.train_state import TrainState

    class ActorCritic(nn.Module):
        action_dim: int
        activation: str = "relu"

        @nn.compact
        def __call__(self, x):
            activation = nn.relu if self.activation == "relu" else nn.tanh

            actor_mean = nn.Dense(
                64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
            )(x)
            actor_mean = activation(actor_mean)
            actor_mean = nn.Dense(
                64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
            )(actor_mean)
            actor_mean = activation(actor_mean)
            actor_mean = nn.Dense(
                64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
            )(actor_mean)
            actor_mean = activation(actor_mean)
            actor_mean = nn.Dense(
                64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
            )(actor_mean)
            actor_mean = activation(actor_mean)
            actor_mean = nn.Dense(
                self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
            )(actor_mean)
            pi = distrax.Categorical(logits=actor_mean)

            critic = nn.Dense(
                64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
            )(x)
            critic = activation(critic)
            critic = nn.Dense(
                64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
            )(critic)
            critic = activation(critic)
            critic = nn.Dense(
                64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
            )(critic)
            critic = activation(critic)
            critic = nn.Dense(
                64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
            )(critic)
            critic = activation(critic)
            critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
                critic
            )
            return pi, jnp.squeeze(critic, axis=-1)

    def infer_policy_input_format(expected_input_dim: int, obs_dim: int):
        if expected_input_dim == obs_dim:
            return "base", 0, 0
        extra_dim = expected_input_dim - obs_dim
        history_stride = obs_dim + 1
        if extra_dim > 0 and extra_dim % history_stride == 0:
            return "history", extra_dim // history_stride, 0
        if extra_dim > 0:
            return "opponent_id", 0, extra_dim
        raise ValueError(
            f"Checkpoint input dim={expected_input_dim} is incompatible with obs dim={obs_dim}."
        )

    def normalize_checkpoint_dir(path: str) -> str:
        expanded = os.path.expanduser(path.strip())
        if os.path.isfile(expanded):
            return os.path.dirname(expanded)
        return expanded

    def load_policy_for_cleanup(env: Cleanup, ckpt_path: str):
        network = ActorCritic(env.action_space(env.agents[0]).n, activation="relu")
        obs_dim = env.observation_space().shape[-1]
        init_x = jnp.zeros((obs_dim,), dtype=jnp.float32)
        init_params = network.init(jax.random.PRNGKey(0), init_x)
        tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(2.5e-4, eps=1e-5))
        empty_state = TrainState.create(
            apply_fn=network.apply,
            params=jax.tree_util.tree_map(jnp.zeros_like, init_params),
            tx=tx,
        )
        ckpt_dir = normalize_checkpoint_dir(ckpt_path)
        state = checkpoints.restore_checkpoint(ckpt_dir=ckpt_dir, target=empty_state)
        expected_input_dim = int(
            state.params["params"]["Dense_0"]["kernel"].shape[0]
        )
        policy_format, history_k, opponent_id_dim = infer_policy_input_format(
            expected_input_dim, obs_dim
        )

        def batchify(obs_dict):
            return jnp.stack([obs_dict[a] for a in env.agents], axis=0).reshape(
                (env.num_agents, -1)
            )

        def augment_obs(obs_batch, obs_hist, opp_act_hist):
            if policy_format == "base":
                return obs_batch
            if policy_format == "history":
                hist_obs = jnp.transpose(obs_hist, (1, 0, 2)).reshape(
                    (env.num_agents, history_k * obs_dim)
                )
                hist_acts = jnp.transpose(opp_act_hist, (1, 0))
                return jnp.concatenate([obs_batch, hist_obs, hist_acts], axis=-1)
            opponent_ids = jnp.array(
                [1, 0] if opponent_id_dim >= 2 else [0, 0], dtype=jnp.int32
            )
            opponent_one_hot = jax.nn.one_hot(
                opponent_ids, opponent_id_dim, dtype=obs_batch.dtype
            )
            return jnp.concatenate([obs_batch, opponent_one_hot], axis=-1)

        return (
            network,
            state,
            policy_format,
            history_k,
            opponent_id_dim,
            batchify,
            augment_obs,
        )

    def startup_menu(surface, font, small_font):
        tiny_font = pygame.font.SysFont("monospace", 16)

        def draw_button(rect, label, color):
            pygame.draw.rect(surface, color, rect, border_radius=6)
            txt = None
            for f in (font, small_font, tiny_font):
                candidate = f.render(label, True, (20, 20, 20))
                if candidate.get_width() <= rect.width - 12:
                    txt = candidate
                    break
            if txt is None:
                txt = tiny_font.render(label, True, (20, 20, 20))
            text_x = rect.x + (rect.width - txt.get_width()) // 2
            text_y = rect.y + (rect.height - txt.get_height()) // 2
            surface.blit(txt, (text_x, text_y))

        def pick_model_path_via_os() -> str:
            prev_grab = pygame.event.get_grab()
            pygame.event.set_grab(False)
            try:
                if sys.platform.startswith("linux"):
                    if shutil.which("zenity"):
                        proc = subprocess.run(
                            ["zenity", "--file-selection", "--directory", "--title=Select model checkpoint folder"],
                            capture_output=True,
                            text=True,
                        )
                        if proc.returncode == 0:
                            return proc.stdout.strip()
                    if shutil.which("kdialog"):
                        proc = subprocess.run(
                            ["kdialog", "--getexistingdirectory", "."],
                            capture_output=True,
                            text=True,
                        )
                        if proc.returncode == 0:
                            return proc.stdout.strip()

                import tkinter as tk
                from tkinter import filedialog

                root = tk.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                root.lift()
                root.update()
                selected = filedialog.askdirectory(
                    title="Select model checkpoint folder",
                    parent=root,
                )
                root.destroy()
                return selected or ""
            except Exception:
                return ""
            finally:
                pygame.event.set_grab(prev_grab)

        mode = "play"
        model_path = ""
        active = False
        input_error = ""
        win_w = surface.get_width()
        pad_x = 40
        content_w = max(220, win_w - 2 * pad_x)
        play_rect = pygame.Rect(pad_x, 100, min(360, content_w), 60)
        model_rect = pygame.Rect(pad_x, 180, min(360, content_w), 60)
        path_rect = pygame.Rect(pad_x, 270, content_w, 54)
        browse_rect = pygame.Rect(pad_x, 334, min(180, content_w), 46)
        start_rect = pygame.Rect(pad_x, 392, min(200, content_w), 56)

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None, ""
                if event.type == pygame.KEYDOWN and active and mode == "model":
                    # While typing path, suppress global keybinds like quit keys.
                    if event.key == pygame.K_BACKSPACE:
                        model_path = model_path[:-1]
                    elif event.key == pygame.K_RETURN:
                        if model_path.strip():
                            return "model", model_path.strip()
                        input_error = "Enter or choose a checkpoint folder path."
                    elif event.key in (pygame.K_ESCAPE,):
                        pass
                    elif event.unicode and event.unicode.isprintable():
                        model_path += event.unicode
                    continue
                if event.type == pygame.KEYDOWN and event.key in (
                    pygame.K_ESCAPE,
                    pygame.K_q,
                ):
                    return None, ""
                if event.type == pygame.MOUSEBUTTONDOWN:
                    if play_rect.collidepoint(event.pos):
                        mode = "play"
                        input_error = ""
                    elif model_rect.collidepoint(event.pos):
                        mode = "model"
                    elif path_rect.collidepoint(event.pos):
                        active = True
                    elif browse_rect.collidepoint(event.pos) and mode == "model":
                        selected = pick_model_path_via_os()
                        if selected:
                            model_path = selected
                            input_error = ""
                        active = False
                    else:
                        active = False
                    if start_rect.collidepoint(event.pos):
                        if mode == "play":
                            return "play", ""
                        if model_path.strip():
                            return "model", model_path.strip()
                        input_error = "Enter or choose a checkpoint folder path."

            surface.fill((245, 242, 230))
            title = font.render("Cleanup Launcher", True, (35, 35, 35))
            surface.blit(title, (40, 28))

            for rect, label, selected in (
                (play_rect, "Play manually", mode == "play"),
                (model_rect, "Load pre-trained model", mode == "model"),
            ):
                color = (100, 170, 110) if selected else (190, 190, 190)
                draw_button(rect, label, color)

            if mode == "model":
                pygame.draw.rect(surface, (255, 255, 255), path_rect, border_radius=4)
                pygame.draw.rect(surface, (70, 70, 70), path_rect, 2, border_radius=4)
                path_text = model_path if model_path else "Type checkpoint folder path here..."
                path_color = (20, 20, 20) if model_path else (120, 120, 120)
                # Keep shown path clipped to the input box width.
                display_path = path_text
                while small_font.size(display_path)[0] > path_rect.width - 16 and len(display_path) > 4:
                    display_path = "..." + display_path[4:]
                surface.blit(
                    small_font.render(display_path, True, path_color),
                    (path_rect.x + 8, path_rect.y + 16),
                )
                draw_button(browse_rect, "Pick Folder", (205, 205, 205))
                hint = "Compatible with cleanup hist_in_state and cleanup altered_state_punish_z checkpoints."
                surface.blit(
                    small_font.render(hint, True, (70, 70, 70)),
                    (pad_x, browse_rect.bottom + 8),
                )
                if input_error:
                    surface.blit(
                        small_font.render(input_error, True, (180, 30, 30)),
                        (pad_x, start_rect.bottom + 10),
                    )

            draw_button(start_rect, "Start", (130, 150, 220))

            pygame.display.flip()
            pygame.time.Clock().tick(60)

    rng = jax.random.PRNGKey(0)
    env = Cleanup(num_inner_steps=100, num_outer_steps=9999, cnn=False, egocentric=False)
    obs, state = env.reset(rng)

    pygame.init()
    cell = 96
    margin = 24
    hud_h = 96
    width = env.grid_size * cell + 2 * margin
    height = env.grid_size * cell + 2 * margin + hud_h
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Cleanup")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 24)
    small_font = pygame.font.SysFont("monospace", 18)

    mode, model_path = startup_menu(screen, font, small_font)
    if mode is None:
        pygame.quit()
        raise SystemExit(0)

    bg = (245, 242, 230)
    grid = (170, 170, 170)
    red = (220, 40, 40)
    blue = (50, 90, 220)
    apple = (70, 170, 70)
    river_clean_color = (90, 170, 255)
    river_dirty_color = (40, 40, 40)
    text = (40, 40, 40)

    def action_from_key(key, keymap):
        if key == keymap["up"]:
            return 3
        if key == keymap["down"]:
            return 2
        if key == keymap["left"]:
            return 0
        if key == keymap["right"]:
            return 1
        return 4

    def rotate_cw_cell(pos):
        # 90-degree clockwise rotation in cell coordinates.
        return int(env.grid_size - 1 - pos[1]), int(pos[0])

    p1_map = {
        "up": pygame.K_w,
        "down": pygame.K_s,
        "left": pygame.K_a,
        "right": pygame.K_d,
    }
    p2_map = {
        "up": pygame.K_i,
        "down": pygame.K_k,
        "left": pygame.K_j,
        "right": pygame.K_l,
    }

    model_loaded = mode == "model"
    paused = False
    step_once = False
    model_error: Optional[str] = None
    total_rewards = {"0": 0.0, "1": 0.0}
    last_step_rewards = {"0": 0.0, "1": 0.0}

    if model_loaded:
        try:
            (
                network,
                policy_state,
                policy_format,
                history_k,
                opponent_id_dim,
                batchify_obs,
                augment_obs,
            ) = load_policy_for_cleanup(
                env, model_path
            )
            obs_dim = env.observation_space().shape[-1]
            obs_hist = jnp.zeros((history_k, env.num_agents, obs_dim), dtype=jnp.float32)
            opp_act_hist = jnp.zeros((history_k, env.num_agents), dtype=jnp.float32)
            # Start paused so the user can inspect before stepping.
            paused = True
            pygame.display.set_caption("Cleanup - Model playback (Space pause/resume, N step)")
        except Exception as exc:
            model_loaded = False
            model_error = f"Model load failed: {exc}"
            pygame.display.set_caption("Cleanup - P1: WASD | P2: IJKL | Esc/Q: Quit")
    else:
        pygame.display.set_caption("Cleanup - P1: WASD | P2: IJKL | Esc/Q: Quit")

    hud_title_font = pygame.font.SysFont("monospace", 20)
    hud_body_font = pygame.font.SysFont("monospace", 16)
    pause_rect = pygame.Rect(margin, 8, 120, 34)
    step_rect = pygame.Rect(margin, 48, 120, 34)
    hud_height_total = margin + hud_h
    control_block_w = 130 if model_loaded else 0
    text_rect = pygame.Rect(
        margin + control_block_w,
        8,
        width - (2 * margin) - control_block_w,
        hud_height_total - 16,
    )

    def draw_centered_text_button(rect, label, color):
        pygame.draw.rect(screen, color, rect, border_radius=5)
        txt = small_font.render(label, True, (20, 20, 20))
        x = rect.x + (rect.width - txt.get_width()) // 2
        y = rect.y + (rect.height - txt.get_height()) // 2
        screen.blit(txt, (x, y))

    def wrap_text(msg: str, draw_font, max_width: int):
        words = msg.split()
        if not words:
            return [""]
        lines = []
        cur = words[0]
        for w in words[1:]:
            candidate = f"{cur} {w}"
            if draw_font.size(candidate)[0] <= max_width:
                cur = candidate
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        return lines

    running = True
    while running:
        a1 = 4
        a2 = 4
        should_step = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False
            if model_loaded and event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                if event.key == pygame.K_n:
                    step_once = True
            if model_loaded and event.type == pygame.MOUSEBUTTONDOWN:
                if pause_rect.collidepoint(event.pos):
                    paused = not paused
                elif step_rect.collidepoint(event.pos):
                    step_once = True
            if event.type == pygame.KEYDOWN:
                p1_action = action_from_key(event.key, p1_map)
                p2_action = action_from_key(event.key, p2_map)
                if (not model_loaded) and p1_action != 4:
                    a1 = p1_action
                    should_step = True
                if (not model_loaded) and p2_action != 4:
                    a2 = p2_action
                    should_step = True

        rewards = last_step_rewards
        dones = {"__all__": False}
        if model_loaded:
            if (not paused) or step_once:
                obs_dict = {
                    env.agents[0]: jnp.asarray(obs[env.agents[0]], dtype=jnp.float32),
                    env.agents[1]: jnp.asarray(obs[env.agents[1]], dtype=jnp.float32),
                }
                obs_batch = batchify_obs(obs_dict)
                obs_aug = augment_obs(obs_batch, obs_hist, opp_act_hist)
                pi, _ = network.apply(policy_state.params, obs_aug)
                actions = jnp.argmax(pi.logits, axis=-1)
                env_actions = {
                    env.agents[0]: int(actions[0]),
                    env.agents[1]: int(actions[1]),
                }
                rng, step_key = jax.random.split(rng)
                obs, state, rewards, dones, _ = env.step(step_key, state, env_actions)
                last_step_rewards = {
                    "0": float(rewards["0"]),
                    "1": float(rewards["1"]),
                }
                total_rewards["0"] += float(rewards["0"])
                total_rewards["1"] += float(rewards["1"])
                if history_k > 0:
                    next_obs_batch = batchify_obs(
                        {
                            env.agents[0]: jnp.asarray(obs[env.agents[0]], dtype=jnp.float32),
                            env.agents[1]: jnp.asarray(obs[env.agents[1]], dtype=jnp.float32),
                        }
                    )
                    opp_actions = jnp.roll(actions.astype(jnp.float32), shift=-1, axis=0)
                    obs_hist = jnp.concatenate([obs_hist[1:], next_obs_batch[None, ...]], axis=0)
                    opp_act_hist = jnp.concatenate(
                        [opp_act_hist[1:], opp_actions[None, ...]], axis=0
                    )
                step_once = False
        elif should_step:
            rng, step_key = jax.random.split(rng)
            obs, state, rewards, dones, _ = env.step(step_key, state, {"0": a1, "1": a2})
            last_step_rewards = {
                "0": float(rewards["0"]),
                "1": float(rewards["1"]),
            }
            total_rewards["0"] += float(rewards["0"])
            total_rewards["1"] += float(rewards["1"])

        screen.fill(bg)
        grid_origin_y = margin + hud_h
        pygame.draw.rect(screen, (236, 233, 223), (0, 0, width, hud_height_total))

        for gx in range(env.grid_size + 1):
            x = margin + gx * cell
            pygame.draw.line(
                screen,
                grid,
                (x, grid_origin_y),
                (x, grid_origin_y + env.grid_size * cell),
                2,
            )
        for gy in range(env.grid_size + 1):
            y = grid_origin_y + gy * cell
            pygame.draw.line(
                screen,
                grid,
                (margin, y),
                (margin + env.grid_size * cell, y),
                2,
            )

        # River row coloring.
        for i, pos in enumerate(RIVER_POINTS):
            cx, cy = rotate_cw_cell(pos)
            x0 = cx * cell + margin
            y0 = cy * cell + grid_origin_y
            color = river_clean_color if state.river_clean[i] else river_dirty_color
            pygame.draw.rect(screen, color, (x0 + 6, y0 + 6, cell - 12, cell - 12))

        # Apples.
        for i, pos in enumerate(APPLE_SPAWN_POINTS):
            if state.apples[i]:
                cx, cy = rotate_cw_cell(pos)
                x = cx * cell + margin + cell // 2
                y = cy * cell + grid_origin_y + cell // 2
                pygame.draw.circle(screen, apple, (x, y), cell // 6)

        r = state.red_pos
        b = state.blue_pos
        rcx, rcy = rotate_cw_cell(r)
        bcx, bcy = rotate_cw_cell(b)
        rx = rcx * cell + margin + cell // 2
        ry = rcy * cell + grid_origin_y + cell // 2
        bx = bcx * cell + margin + cell // 2
        by = bcy * cell + grid_origin_y + cell // 2
        pygame.draw.circle(screen, red, (rx, ry), cell // 4)
        pygame.draw.circle(screen, blue, (bx, by), cell // 4)

        clean_count = int(state.river_clean.sum())
        line1 = (
            f"Step {int(state.inner_t)}  Episode {int(state.outer_t)}  "
            f"Total rewards: {total_rewards['0']:.0f}, {total_rewards['1']:.0f}"
        )
        line2 = (
            f"Last rewards: {float(rewards['0']):.0f}, {float(rewards['1']):.0f}   "
            f"Respawn p={clean_count/10.0:.2f}"
        )
        if bool(dones["__all__"]):
            line2 += "   [Episode reset]"

        if model_loaded:
            pause_label = "Resume" if paused else "Pause"
            draw_centered_text_button(pause_rect, pause_label, (230, 210, 120))
            draw_centered_text_button(step_rect, "Step", (170, 200, 220))
            status = "paused" if paused else "running"
            line2 += f"  Model: {status} (Space, N)"
        if model_error:
            line2 += f"  {model_error}"

        title_lines = wrap_text(line1, hud_title_font, text_rect.width)
        body_lines = wrap_text(line2, hud_body_font, text_rect.width)
        y_cursor = text_rect.y + 4

        for ln in title_lines:
            rendered = hud_title_font.render(ln, True, text)
            if y_cursor + rendered.get_height() > text_rect.bottom:
                break
            screen.blit(rendered, (text_rect.x, y_cursor))
            y_cursor += rendered.get_height() + 2

        y_cursor += 2
        for ln in body_lines:
            rendered = hud_body_font.render(ln, True, text)
            if y_cursor + rendered.get_height() > text_rect.bottom:
                break
            screen.blit(rendered, (text_rect.x, y_cursor))
            y_cursor += rendered.get_height() + 2

        pygame.display.flip()
        clock.tick(8 if model_loaded else 60)

    pygame.quit()
