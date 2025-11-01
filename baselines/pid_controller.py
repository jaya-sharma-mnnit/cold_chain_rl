# import numpy as np

# class PIDController:
#     def __init__(self, setpoint=5.0, kp=0.3, ki=0.05, kd=0.1):
#         self.setpoint = setpoint
#         self.kp = kp
#         self.ki = ki
#         self.kd = kd
#         self.prev_error = 0.0
#         self.integral = 0.0

#     def act(self, obs):
#         T_fridge = obs[0]
#         error = T_fridge - self.setpoint

#         self.integral += error
#         derivative = error - self.prev_error
#         self.prev_error = error

#         u = self.kp * error + self.ki * self.integral + self.kd * derivative
#         u = np.clip(u, 0.0, 1.0)  # compressor power
#         return np.array([u])

# baselines/pid_controller.py
import numpy as np
from env.fridge_env import FridgeEnv

class PIDController:
    def __init__(self, env: FridgeEnv, kp=0.6, ki=0.01, kd=0.05, target=5.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.target = target
        self.env = env
        self.integral = 0.0
        self.prev_err = None

    def reset(self):
        self.integral = 0.0
        self.prev_err = None

    def action(self, obs):
        T = float(obs[0])
        err = T - self.target
        self.integral += err * (self.env.dt)
        deriv = 0.0 if self.prev_err is None else (err - self.prev_err) / (self.env.dt)
        self.prev_err = err

        u = self.kp * err + self.ki * self.integral + self.kd * deriv
        # We want cooling when T > target, so map positive u -> action in (0,1)
        # u may be positive for warmer T; we clip and scale
        act = np.clip(u / 10.0, 0.0, 1.0)
        return np.array([act], dtype=np.float32)

def run_episode(env, controller, render=False):
    controller.reset()
    obs, _ = env.reset()
    total_reward = 0.0
    while True:
        a = controller.action(obs)
        obs, r, terminated, truncated, info = env.step(a)
        total_reward += r
        if render:
            env.render()
        if terminated or truncated:
            break
    return env.get_metrics()

if __name__ == "__main__":
    env = FridgeEnv(max_minutes=360)
    pid = PIDController(env)
    metrics = run_episode(env, pid, render=True)
    print("PID metrics:", metrics)
