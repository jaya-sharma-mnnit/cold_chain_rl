import numpy as np

class PIDController:
    def __init__(self, setpoint=5.0, kp=0.3, ki=0.05, kd=0.1):
        self.setpoint = setpoint
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0.0
        self.integral = 0.0

    def act(self, obs):
        T_fridge = obs[0]
        error = T_fridge - self.setpoint

        self.integral += error
        derivative = error - self.prev_error
        self.prev_error = error

        u = self.kp * error + self.ki * self.integral + self.kd * derivative
        u = np.clip(u, 0.0, 1.0)  # compressor power
        return np.array([u])
