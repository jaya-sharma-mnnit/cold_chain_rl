# # train_dqn.py
# import os
# from stable_baselines3 import DQN
# from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
# from stable_baselines3.common.callbacks import CheckpointCallback
# from fridge_env import FridgeEnv

# LOG_DIR = "logs/dqn"
# os.makedirs(LOG_DIR, exist_ok=True)

# def make_env(seed=0):
#     def _init():
#         return FridgeEnv(continuous=False, dt=30.0, episode_hours=24.0, seed=seed)
#     return _init

# if __name__ == "__main__":
#     env = DummyVecEnv([make_env(0)])
#     env = VecMonitor(env, LOG_DIR)

#     model = DQN(
#         "MlpPolicy",
#         env,
#         verbose=1,
#         learning_rate=1e-4,
#         buffer_size=500_000,
#         learning_starts=10_000,
#         batch_size=64,
#         tau=1.0,
#         gamma=0.99,
#         train_freq=(4, "step"),
#         target_update_interval=10_000,
#     )

#     ckpt = CheckpointCallback(save_freq=50_000, save_path=LOG_DIR, name_prefix="dqn_fridge")
#     model.learn(total_timesteps=500_000, callback=ckpt)
#     model.save(os.path.join(LOG_DIR, "dqn_fridge_final"))
#     print("Saved DQN model to", LOG_DIR)


# rl_agents/train_dqn.py
import os
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from gymnasium.wrappers import GymCompatibilityV0
from env.fridge_env import FridgeEnv
from rl_agents.discrete_action_wrapper import DiscreteToContinuousWrapper

def make_env(n_bins=11):
    env = FridgeEnv(max_minutes=6*60)
    disc = DiscreteToContinuousWrapper(env, n_bins=n_bins)
    env = GymCompatibilityV0(disc)
    return env

def train(total_timesteps=50_000, model_path="models/dqn_fridge", n_bins=11):
    os.makedirs("models", exist_ok=True)
    vec_env = DummyVecEnv([lambda: make_env(n_bins)])
    model = DQN("MlpPolicy", vec_env, verbose=1)
    model.learn(total_timesteps=total_timesteps)
    model.save(model_path)
    print("Saved model to", model_path)

if __name__ == "__main__":
    train()
