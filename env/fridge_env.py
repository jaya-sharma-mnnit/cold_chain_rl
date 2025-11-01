# import gymnasium as gym
# from gymnasium import spaces
# import numpy as np

# class FridgeEnv(gym.Env):
#     """
#     Plausible physics-inspired cold-chain fridge environment.
#     State: [T_fridge, T_ambient, door_open_prob, compressor_state]
#     Action: compressor power (0-1)
#     Reward: penalize temperature violations, energy use, compressor toggling
#     """

#     def __init__(self, dt=1.0):
#         super(FridgeEnv, self).__init__()

#         # --- Simulation parameters ---
#         self.dt = dt                    # time step (minutes)
#         self.C = 4000                   # thermal capacity (J/°C)
#         self.R = 0.5                    # thermal resistance (°C/W)
#         self.eta = 150.0                # cooling power (W) per unit power
#         self.T_safe_min = 2.0
#         self.T_safe_max = 8.0

#         # --- Initial conditions ---
#         self.T_ambient = 25.0
#         self.T_fridge = 5.0
#         self.compressor_state = 0.0
#         self.door_open_prob = 0.05

#         # --- Gym spaces ---
#         self.observation_space = spaces.Box(
#             low=np.array([0.0, 0.0, 0.0, 0.0]),
#             high=np.array([50.0, 50.0, 1.0, 1.0]),
#             dtype=np.float32
#         )
#         self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)

#         # --- Internal ---
#         self.time = 0
#         self.prev_action = 0.0

#     def step(self, action):
#         action = np.clip(action[0], 0.0, 1.0)
#         self.time += self.dt

#         # Simulate random door opening
#         door_open = np.random.rand() < self.door_open_prob
#         door_heat = 3.0 if door_open else 0.0  # °C disturbance

#         # Random ambient variation
#         self.T_ambient = 25 + 2 * np.sin(2 * np.pi * self.time / (24 * 60))

#         # Thermal model
#         dT = (
#             (self.T_ambient - self.T_fridge) / (self.R * self.C)
#             - (self.eta * action) / self.C
#         ) * (self.dt * 60)  # convert min→sec
#         dT += door_heat * 0.1  # dampened effect
#         dT += np.random.normal(0, 0.05)  # noise

#         self.T_fridge += dT
#         self.compressor_state = action

#         # --- Compute reward ---
#         temp_violation = 0
#         if self.T_fridge < self.T_safe_min:
#             temp_violation = self.T_safe_min - self.T_fridge
#         elif self.T_fridge > self.T_safe_max:
#             temp_violation = self.T_fridge - self.T_safe_max

#         energy_penalty = 0.1 * action
#         switch_penalty = 0.5 * abs(action - self.prev_action)

#         reward = - (5 * temp_violation + energy_penalty + switch_penalty)
#         self.prev_action = action

#         # --- Prepare observation ---
#         obs = np.array([
#             self.T_fridge,
#             self.T_ambient,
#             self.door_open_prob,
#             self.compressor_state
#         ], dtype=np.float32)

#         done = False
#         truncated = False

#         info = {
#             "temp_violation": temp_violation,
#             "door_open": door_open,
#             "energy": energy_penalty
#         }

#         return obs, reward, done, truncated, info

#     def reset(self, *, seed=None, options=None):
#         super().reset(seed=seed)
#         self.time = 0
#         self.T_fridge = np.random.uniform(4.0, 6.0)
#         self.T_ambient = 25.0
#         self.door_open_prob = 0.05
#         self.compressor_state = 0.0
#         self.prev_action = 0.0

#         obs = np.array([
#             self.T_fridge,
#             self.T_ambient,
#             self.door_open_prob,
#             self.compressor_state
#         ], dtype=np.float32)
#         return obs, {}

#     def render(self):
#         print(f"t={self.time:.1f} min | T_fridge={self.T_fridge:.2f}°C | Compressor={self.compressor_state:.2f}")

# env/fridge_env.py
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class FridgeEnv(gym.Env):
    """
    Improved FridgeEnv for Cold-Chain RL.

    State: [T_fridge, T_ambient, ambient_forecast_mean, door_open_prob, compressor_state]
    Action: scalar compressor power in [0,1]
    Metrics tracked: violation_minutes, energy_kwh, compressor_cycles
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, dt=1.0, max_minutes=24*60, ambient_forecast_horizon=60):
        super().__init__()
        self.dt = float(dt)                 # minutes per step
        self.max_minutes = int(max_minutes) # episode length in minutes
        self.ambient_horizon = int(ambient_forecast_horizon)  # minutes predicted ahead (for observation)

        # Physical params (tuneable)
        self.C = 4e3          # J/°C (thermal capacitance)
        self.R = 0.5          # °C/W (thermal resistance)
        self.eta = 150.0      # W cooling per unit action (action in [0,1])

        self.T_safe_min = 2.0
        self.T_safe_max = 8.0

        # Spaces: obs includes a simple ambient forecast summary (mean over horizon)
        obs_low = np.array([-10.0, -30.0, -30.0, 0.0, 0.0], dtype=np.float32)
        obs_high = np.array([50.0, 80.0, 80.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)

        # internal state
        self.time = 0.0              # minutes since start
        self.step_count = 0
        self.T_fridge = 5.0
        self.T_ambient = 25.0
        self.door_open_prob = 0.05
        self.compressor_state = 0.0
        self.prev_action = 0.0

        # metrics
        self.violation_minutes = 0.0
        self.energy_kwh = 0.0
        self.compressor_cycles = 0
        self._was_on = False

        # RNG
        self._rng = np.random.default_rng()

    # ----- Helper: ambient model + simple forecast -----
    def _ambient_at(self, minute):
        # daily sinusoid with amplitude 2°C around 25°C
        return 25.0 + 2.0 * math.sin(2 * math.pi * minute / (24 * 60))

    def _ambient_forecast_mean(self):
        # mean ambient over next horizon
        future = [self._ambient_at(self.time + i) for i in range(1, self.ambient_horizon + 1)]
        return float(np.mean(future))

    # ----- Gym API -----
    def step(self, action):
        # Accept scalar or array-like
        if isinstance(action, (np.ndarray, list, tuple)):
            a = float(np.clip(action[0], 0.0, 1.0))
        else:
            a = float(np.clip(action, 0.0, 1.0))

        self.step_count += 1
        self.time += self.dt

        # stochastic door event
        door_open = self._rng.random() < self.door_open_prob
        door_temp_delta = 3.0 if door_open else 0.0

        # update ambient (current)
        self.T_ambient = float(self._ambient_at(self.time))

        # thermal dynamics: dT/dt in °C/sec
        # dT/dt = (T_amb - T_fridge)/(R*C) - (eta * a)/C
        # convert dt (min) -> seconds
        dt_sec = self.dt * 60.0
        dT_dt = (self.T_ambient - self.T_fridge) / (self.R * self.C) - (self.eta * a) / self.C
        dT = dT_dt * dt_sec
        # door effect and small noise
        dT += 0.1 * door_temp_delta
        dT += self._rng.normal(0.0, 0.02)

        self.T_fridge = float(self.T_fridge + dT)
        self.compressor_state = a

        # --- energy for this step (kWh) ---
        # power used = eta * a (W). Energy in kWh over dt = power * dt_sec / 3600 / 1000
        power_w = self.eta * a
        energy_kwh_step = (power_w * dt_sec) / 3600.0 / 1000.0  # W*s -> kWh
        self.energy_kwh += energy_kwh_step

        # --- cycles counting: count ON transitions (from <=eps to >eps)
        eps = 1e-3
        is_on = a > eps
        if is_on and not self._was_on:
            self.compressor_cycles += 1
        self._was_on = is_on

        # --- temp violation and accumulate violation minutes ---
        temp_violation = 0.0
        if self.T_fridge < self.T_safe_min:
            temp_violation = self.T_safe_min - self.T_fridge
        elif self.T_fridge > self.T_safe_max:
            temp_violation = self.T_fridge - self.T_safe_max

        # if violated for this step, add dt minutes (partial minute allowed)
        if temp_violation > 1e-6:
            self.violation_minutes += float(self.dt)

        # --- reward (tunable weights) ---
        # larger penalty for violation, moderate energy penalty, small switching penalty
        energy_penalty = 0.2 * energy_kwh_step  # scale energy penalty in proportion to kWh used
        switch_penalty = 0.5 * abs(a - self.prev_action)
        reward = - (10.0 * temp_violation + energy_penalty + switch_penalty)

        self.prev_action = a

        # observation includes ambient forecast mean
        obs = np.array([
            self.T_fridge,
            self.T_ambient,
            self._ambient_forecast_mean(),
            self.door_open_prob,
            self.compressor_state
        ], dtype=np.float32)

        # termination if time exceeds max_minutes
        terminated = False
        truncated = False
        if self.time >= self.max_minutes:
            truncated = True

        info = {
            "temp_violation": float(temp_violation),
            "door_open": bool(door_open),
            "energy_step_kwh": float(energy_kwh_step),
            "cumulative_energy_kwh": float(self.energy_kwh),
            "violation_minutes": float(self.violation_minutes),
            "compressor_cycles": int(self.compressor_cycles)
        }

        return obs, float(reward), terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        # adopt Gymnasium seeding pattern
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        else:
            self._rng = np.random.default_rng()

        self.time = 0.0
        self.step_count = 0
        self.T_fridge = float(self._rng.uniform(4.0, 6.0))
        self.T_ambient = float(self._ambient_at(self.time))
        self.door_open_prob = 0.05
        self.compressor_state = 0.0
        self.prev_action = 0.0

        # reset metrics
        self.violation_minutes = 0.0
        self.energy_kwh = 0.0
        self.compressor_cycles = 0
        self._was_on = False

        obs = np.array([
            self.T_fridge,
            self.T_ambient,
            self._ambient_forecast_mean(),
            self.door_open_prob,
            self.compressor_state
        ], dtype=np.float32)
        return obs, {}

    def render(self, mode="human"):
        print(
            f"t={self.time:.1f} min | T_fridge={self.T_fridge:.2f}°C | "
            f"Amb={self.T_ambient:.2f}°C | Compressor={self.compressor_state:.2f} | "
            f"energy_kwh={self.energy_kwh:.6f} | violation_min={self.violation_minutes:.1f}"
        )

    def get_metrics(self):
        """Return final metrics useful for evaluation / Pareto plots."""
        return {
            "violation_minutes": float(self.violation_minutes),
            "energy_kwh": float(self.energy_kwh),
            "compressor_cycles": int(self.compressor_cycles),
            "final_temp": float(self.T_fridge)
        }
