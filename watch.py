from stable_baselines3 import DQN
from racing_env import RacingEnv

model = DQN.load("models/best/best_model")
env = RacingEnv(num_rays=12, render_mode="human")

obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    action, _ = model.predict(obs, deterministic=True)
    action = int(action)  # avoid the numpy/dict key issue from before
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()

print(f"Episode ended. Final checkpoint reached: {info['checkpoint_index']}")
print(f"Terminated (crashed/stalled): {terminated}, Truncated (timeout): {truncated}")