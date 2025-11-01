# # train_ppo.py
# import os
# from stable_baselines3 import PPO
# from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
# from stable_baselines3.common.callbacks import CheckpointCallback
# from fridge_env import FridgeEnv

# LOG_DIR = "logs/ppo"
# os.makedirs(LOG_DIR, exist_ok=True)

# def make_env(seed=0):
#     def _init():
#         return FridgeEnv(continuous=True, dt=30.0, episode_hours=24.0, forecast_horizon=6, seed=seed)
#     return _init

# if __name__ == "__main__":
#     env = DummyVecEnv([make_env(0)])
#     env = VecMonitor(env, LOG_DIR)

#     model = PPO(
#         "MlpPolicy",
#         env,
#         verbose=1,
#         learning_rate=3e-4,
#         n_steps=2048,
#         batch_size=64,
#         n_epochs=10,
#         gamma=0.99,
#         clip_range=0.2,
#     )

#     checkpoint_cb = CheckpointCallback(save_freq=50_000, save_path=LOG_DIR, name_prefix="ppo_fridge")
#     model.learn(total_timesteps=500_000, callback=checkpoint_cb)
#     model.save(os.path.join(LOG_DIR, "ppo_fridge_final"))
#     print("Saved PPO model to", LOG_DIR)


# rl_agents/train_ppo.py
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
# from gymnasium.wrappers import GymCompatibilityV0
from env.fridge_env import FridgeEnv

def make_env():
    env = FridgeEnv(max_minutes=6*60)
    # env = GymCompatibilityV0(env)
    return env

def train(total_timesteps=50_000, model_path="models/ppo_fridge"):
    os.makedirs("models", exist_ok=True)
    vec_env = DummyVecEnv([make_env])
    model = PPO("MlpPolicy", vec_env, verbose=1)
    model.learn(total_timesteps=total_timesteps)
    model.save(model_path)
    print("Saved model to", model_path)

if __name__ == "__main__":
    train()
