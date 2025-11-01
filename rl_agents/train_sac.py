# # train_sac.py
# import os
# from stable_baselines3 import SAC
# from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
# from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
# from fridge_env import FridgeEnv

# LOG_DIR = "logs/sac"
# os.makedirs(LOG_DIR, exist_ok=True)

# def make_env(seed=0):
#     def _init():
#         env = FridgeEnv(continuous=True, dt=30.0, episode_hours=24.0, forecast_horizon=6, seed=seed)
#         return env
#     return _init

# if __name__ == "__main__":
#     env = DummyVecEnv([make_env(0)])
#     env = VecMonitor(env, LOG_DIR)

#     # model
#     model = SAC(
#         "MlpPolicy",
#         env,
#         verbose=1,
#         learning_rate=3e-4,
#         buffer_size=1_000_000,
#         learning_starts=10_000,
#         batch_size=256,
#         tau=0.005,
#         gamma=0.99,
#         ent_coef="auto",
#     )

#     # callbacks: save checkpoints and evaluation (optional)
#     checkpoint_cb = CheckpointCallback(save_freq=50_000, save_path=LOG_DIR, name_prefix="sac_fridge")
#     eval_env = DummyVecEnv([make_env(42)])
#     eval_cb = EvalCallback(eval_env, best_model_save_path=LOG_DIR, log_path=LOG_DIR, eval_freq=25_000, deterministic=True, render=False)

#     model.learn(total_timesteps=500_000, callback=[checkpoint_cb, eval_cb])
#     model.save(os.path.join(LOG_DIR, "sac_fridge_final"))
#     print("Saved SAC model to", LOG_DIR)


# rl_agents/train_sac.py
import os
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
#from gymnasium.wrappers import GymCompatibilityV0
from env.fridge_env import FridgeEnv

def make_env():
    env = FridgeEnv(max_minutes=12*60)  # 12 hour episodes for training (tunable)
    # env = GymCompatibilityV0(env)        # make compatible with SB3 gym API
    return env

def train(total_timesteps=50_000, model_path="models/sac_fridge"):
    os.makedirs("models", exist_ok=True)
    vec_env = DummyVecEnv([make_env])
    model = SAC("MlpPolicy", vec_env, verbose=1)
    model.learn(total_timesteps=total_timesteps)
    model.save(model_path)
    print("Saved model to", model_path)

if __name__ == "__main__":
    train()
