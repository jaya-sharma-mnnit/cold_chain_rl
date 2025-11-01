# import numpy as np

# class RuleBasedController:
#     def __init__(self, t_low=4.5, t_high=7.5):
#         self.t_low = t_low
#         self.t_high = t_high
#         self.state = 0  # 0 = off, 1 = on

#     def act(self, obs):
#         T_fridge = obs[0]
#         if T_fridge > self.t_high:
#             self.state = 1.0
#         elif T_fridge < self.t_low:
#             self.state = 0.0
#         return np.array([self.state])

# baselines/rule_based.py
import numpy as np
from env.fridge_env import FridgeEnv

class RuleBasedController:
    """
    Simple rule:
    - target = 4.5°C
    - if ambient forecast > 27 or door_open_prob > 0.2 -> pre-cool (power=1.0)
    - otherwise use proportional power to close gap
    """
    def __init__(self, env: FridgeEnv):
        self.env = env
        self.target = 4.5

    def action(self, obs):
        T_fridge = float(obs[0])
        T_amb_forecast = float(obs[2])
        door_prob = float(obs[3])

        # pre-cool heuristics
        if T_fridge > 7.0 or T_amb_forecast > 27.0 or door_prob > 0.2:
            return np.array([1.0], dtype=np.float32)

        # proportional: the farther above target, the stronger
        error = max(0.0, T_fridge - self.target)
        # scale to [0,1]
        act = min(1.0, 0.2 + 0.2 * (error / 3.0))
        return np.array([act], dtype=np.float32)

def run_episode(env, controller, render=False):
    obs, _ = env.reset()
    done = False
    total_reward = 0.0
    steps = 0
    while True:
        a = controller.action(obs)
        obs, r, terminated, truncated, info = env.step(a)
        total_reward += r
        steps += 1
        if render:
            env.render()
        if terminated or truncated:
            break
    return env.get_metrics()

if __name__ == "__main__":
    env = FridgeEnv(max_minutes=240)  # 4-hour episode
    ctrl = RuleBasedController(env)
    metrics = run_episode(env, ctrl, render=True)
    print("Rule-based metrics:", metrics)
