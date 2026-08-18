import os
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

from racing_env import RacingEnv


def make_env():
    env = RacingEnv(num_rays=12, render_mode=None)
    env = Monitor(env)
    return env


if __name__ == "__main__":

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models/best", exist_ok=True)

    env = make_env()
    eval_env = make_env()  # separate env instance for clean evaluation

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=5e-5,
        buffer_size=100_000,
        learning_starts=5_000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=1000,
        exploration_fraction=0.2,
        exploration_final_eps=0.05,
        verbose=1,
        tensorboard_log="logs/"
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path="models/",
        name_prefix="dqn_racing_v2"
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="models/best/",
        log_path="logs/eval/",
        eval_freq=10_000,          # evaluate every 10k steps
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )

    model.learn(
        total_timesteps=500_000,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True
    )

    model.save("models/dqn_racing_v2_final")

    env.close()
    eval_env.close()

    print("Training complete.")
    print("Best model (by eval performance) saved to models/best/best_model.zip")