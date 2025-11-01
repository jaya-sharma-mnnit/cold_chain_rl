import argparse
import numpy as np
import matplotlib.pyplot as plt

from env.fridge_env import FridgeEnv

# === Baseline controllers ===
from baselines.rule_based import RuleBasedController
from baselines.pid_controller import PIDController
from baselines.mpc_controller import MPCController

# === RL agent imports (for evaluation) ===
from stable_baselines3 import SAC, PPO, DQN


def run_controller(env, controller, steps=200):
    """Run a baseline controller and record environment states."""
    obs, _ = env.reset()
    temps, actions, powers = [], [], []

    for _ in range(steps):
        action = controller.get_action(obs)
        obs, reward, done, truncated, info = env.step(action)
        temps.append(obs[0])  # assuming temperature is first obs
        actions.append(action)
        powers.append(info.get("power_usage", 0))
        if done or truncated:
            break

    return np.array(temps), np.array(actions), np.array(powers)


def run_rl_agent(env, model_path, agent_type="sac", steps=200):
    """Run a trained RL agent."""
    if agent_type == "sac":
        model = SAC.load(model_path)
    elif agent_type == "ppo":
        model = PPO.load(model_path)
    elif agent_type == "dqn":
        model = DQN.load(model_path)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

    obs, _ = env.reset()
    temps, actions, powers = [], [], []

    for _ in range(steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        temps.append(obs[0])
        actions.append(action)
        powers.append(info.get("power_usage", 0))
        if done or truncated:
            break

    return np.array(temps), np.array(actions), np.array(powers)


def plot_results(results):
    """Plot temperature and compressor power curves."""
    plt.figure(figsize=(12, 6))

    # Temperature
    plt.subplot(2, 1, 1)
    for label, data in results.items():
        plt.plot(data["temps"], label=label)
    plt.axhline(4, color="gray", linestyle="--", label="Setpoint (4°C)")
    plt.xlabel("Time step")
    plt.ylabel("Temperature (°C)")
    plt.title("Fridge Temperature Control")
    plt.legend()

    # Compressor Power
    plt.subplot(2, 1, 2)
    for label, data in results.items():
        plt.plot(data["powers"], label=f"{label} power")
    plt.xlabel("Time step")
    plt.ylabel("Compressor Power (W)")
    plt.title("Compressor Power Usage")
    plt.legend()

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Cold Chain RL Controller Runner")
    parser.add_argument("--mode", type=str, default="baseline",
                        choices=["baseline", "sac", "ppo", "dqn"],
                        help="Choose controller or RL agent to run")
    parser.add_argument("--steps", type=int, default=200, help="Simulation steps")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to trained RL model")
    args = parser.parse_args()

    env = FridgeEnv()
    results = {}

    if args.mode == "baseline":
        controllers = {
            "Rule-Based": RuleBasedController(),
            "PID": PIDController(kp=1.0, ki=0.1, kd=0.05),
            "MPC": MPCController()
        }
        for name, ctrl in controllers.items():
            print(f"Running {name} controller...")
            temps, actions, powers = run_controller(env, ctrl, steps=args.steps)
            results[name] = {"temps": temps, "powers": powers}

    else:
        if not args.model_path:
            raise ValueError("Please provide --model-path for RL mode.")
        print(f"Running {args.mode.upper()} agent from {args.model_path}...")
        temps, actions, powers = run_rl_agent(
            env, args.model_path, agent_type=args.mode, steps=args.steps)
        results[args.mode.upper()] = {"temps": temps, "powers": powers}

    plot_results(results)


if __name__ == "__main__":
    main()
