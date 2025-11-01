# rl_agents/discrete_action_wrapper.py
import gymnasium as gym
import numpy as np

class DiscreteToContinuousWrapper(gym.Env):
    """
    Wraps a continuous (Box) action env and exposes a Discrete(n) action_space.
    The discrete action i maps to continuous value = i/(n-1).
    """
    def __init__(self, env, n_bins=11):
        super().__init__()
        self.env = env
        self.n_bins = int(n_bins)
        assert isinstance(self.env.action_space, gym.spaces.Box)
        self.action_space = gym.spaces.Discrete(self.n_bins)
        self.observation_space = self.env.observation_space

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        # convert discrete to continuous scalar
        frac = float(action) / float(max(1, self.n_bins - 1))
        cont = np.array([frac], dtype=np.float32)
        return self.env.step(cont)

    def render(self, mode="human"):
        return self.env.render(mode=mode)

    def close(self):
        return self.env.close()
