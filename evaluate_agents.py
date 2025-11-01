# import numpy as np
# import matplotlib.pyplot as plt
# from env.fridge_env import FridgeEnv
# from baselines.rule_based import RuleBasedController
# from baselines.pid_controller import PIDController
# from baselines.mpc_controller import MPCController

# from stable_baselines3 import SAC, PPO, DQN

# # -------------------
# # Utility Functions
# # -------------------

# def compute_metrics(temps, actions, rewards, lower=2.0, upper=8.0):
#     violations = np.sum((temps < lower) | (temps > upper))
#     energy = np.sum(actions)
#     cycles = np.sum(np.abs(np.diff(actions)) > 0.5)  # count on/off transitions
#     avg_reward = np.mean(rewards)
#     return {
#         "Violations": int(violations),
#         "Energy": round(float(energy), 2),
#         "Cycles": int(cycles),
#         "AvgReward": round(float(avg_reward), 3)
#     }

# def run_controller(env, controller, steps=2000):
#     obs, _ = env.reset()
#     temps, rewards, actions = [], [], []
#     for _ in range(steps):
#         action = controller.act(obs)
#         obs, reward, done, trunc, info = env.step(action)
#         temps.append(obs[0])
#         rewards.append(reward)
#         actions.append(action[0])
#     return np.array(temps), np.array(actions), np.array(rewards)

# def run_rl_agent(env, model, steps=2000):
#     obs, _ = env.reset()
#     temps, rewards, actions = [], [], []
#     for _ in range(steps):
#         action, _ = model.predict(obs, deterministic=True)
#         obs, reward, done, trunc, info = env.step(action)
#         temps.append(obs[0])
#         actions.append(action[0] if isinstance(action, np.ndarray) else action)
#         rewards.append(reward)
#     return np.array(temps), np.array(actions), np.array(rewards)

# # -------------------
# # Main Evaluation
# # -------------------

# def evaluate_all(steps=2000, plot=True):
#     env = FridgeEnv()
#     results = {}

#     # === Baseline controllers ===
#     controllers = {
#         "Rule": RuleBasedController(),
#         "PID": PIDController(),
#         "MPC": MPCController(env)
#     }

#     for name, ctrl in controllers.items():
#         print(f"Evaluating {name} controller...")
#         temps, actions, rewards = run_controller(env, ctrl, steps)
#         results[name] = compute_metrics(temps, actions, rewards)

#     # === RL Agents ===
#     try:
#         models = {
#             "SAC": SAC.load("models/sac_fridge.zip"),
#             "PPO": PPO.load("models/ppo_fridge.zip"),
#             "DQN": DQN.load("models/dqn_fridge.zip")
#         }
#         for name, model in models.items():
#             print(f"Evaluating {name} agent...")
#             temps, actions, rewards = run_rl_agent(env, model, steps)
#             results[name] = compute_metrics(temps, actions, rewards)
#     except Exception as e:
#         print(f"⚠️ Could not load all RL agents: {e}")

#     # === Display Results ===
#     print("\n=== Evaluation Summary ===")
#     print(f"{'Agent':<10} {'Violations':<12} {'Energy':<10} {'Cycles':<10} {'AvgReward':<10}")
#     for name, metrics in results.items():
#         print(f"{name:<10} {metrics['Violations']:<12} {metrics['Energy']:<10} {metrics['Cycles']:<10} {metrics['AvgReward']:<10}")

#     # === Pareto Plot: Safety vs Energy ===
#     if plot:
#         plt.figure(figsize=(6,5))
#         for name, m in results.items():
#             plt.scatter(m["Violations"], m["Energy"], label=name, s=80)
#             plt.text(m["Violations"] + 1, m["Energy"], name)
#         plt.xlabel("Temperature Violations (count)")
#         plt.ylabel("Energy Used (sum of actions)")
#         plt.title("Pareto Front: Safety vs Energy Efficiency")
#         plt.legend()
#         plt.grid(True)
#         plt.show()

#     return results


# if __name__ == "__main__":
#     evaluate_all()

# evaluate_agents.py
import argparse
import csv
import importlib
import os
import numpy as np
from gymnasium.wrappers import GymCompatibilityV0
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import VecMonitor
from env.fridge_env import FridgeEnv

def evaluate_sb3_model(model_path, algo="sac", episodes=10, max_minutes=60):
    # load model by algo
    if algo.lower() == "sac":
        from stable_baselines3 import SAC as ModelClass
    elif algo.lower() == "ppo":
        from stable_baselines3 import PPO as ModelClass
    elif algo.lower() == "dqn":
        from stable_baselines3 import DQN as ModelClass
    else:
        raise ValueError("Unknown algo")

    model = ModelClass.load(model_path)
    results = []
    for ep in range(episodes):
        env = FridgeEnv(max_minutes=max_minutes)
        env = GymCompatibilityV0(env)
        obs, _ = env.reset()
        done = False
        while True:
            action, _states = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                results.append(env.get_metrics())
                break
    return results

def evaluate_baseline(module_path, class_name, episodes=10, max_minutes=60):
    # import baseline class dynamically from baselines module_path (e.g. baselines.rule_based:RuleBasedController)
    module_name, cls_name = module_path.split(":")
    mod = importlib.import_module(module_name)
    cls = getattr(mod, cls_name)
    results = []
    for ep in range(episodes):
        env = FridgeEnv(max_minutes=max_minutes)
        ctrl = cls(env)
        obs, _ = env.reset()
        while True:
            a = ctrl.action(obs)
            obs, r, terminated, truncated, info = env.step(a)
            if terminated or truncated:
                results.append(env.get_metrics())
                break
    return results

def save_results_csv(rows, filename="results.csv"):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    keys = sorted(rows[0].keys())
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print("Saved results to", filename)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "sb3"], required=True)
    parser.add_argument("--baseline", help="baseline module:path e.g. baselines.rule_based:RuleBasedController")
    parser.add_argument("--model", help="path to saved SB3 model")
    parser.add_argument("--algo", help="sac|ppo|dqn", default="sac")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--out", default="results.csv")
    args = parser.parse_args()

    if args.mode == "baseline":
        assert args.baseline, "provide --baseline modulename:ClassName"
        rows = evaluate_baseline(args.baseline, None, episodes=args.episodes)
    else:
        assert args.model, "provide --model path"
        rows = evaluate_sb3_model(args.model, algo=args.algo, episodes=args.episodes)

    save_results_csv(rows, args.out)
