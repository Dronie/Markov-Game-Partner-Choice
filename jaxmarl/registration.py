from .environments import CoinGame, Harvest, Cleanup


def make(env_id: str, **env_kwargs):
    if env_id not in registered_envs:
        raise ValueError(f"{env_id} is not in registered jaxmarl environments.")

    if env_id == "coin_game":
        env = CoinGame(**env_kwargs)
    elif env_id == "harvest":
        env = Harvest(**env_kwargs)
    elif env_id == "cleanup":
        env = Cleanup(**env_kwargs)
    return env


registered_envs = ["coin_game", "harvest", "cleanup"]
