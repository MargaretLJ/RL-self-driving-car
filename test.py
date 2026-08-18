from stable_baselines3 import DQN
from racing_env import RacingEnv

model = DQN.load("models/best/best_model")
env = RacingEnv(num_rays=12, render_mode=None)

n_episodes = 20
rewards, lengths, checkpoints_reached = [], [], []

for ep in range(n_episodes):
    obs, info = env.reset()
    total_reward = 0
    steps = 0
    terminated = truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        action=int(action)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1

    rewards.append(total_reward)
    lengths.append(steps)
    checkpoints_reached.append(info['checkpoint_index'])
    print(f"Episode {ep+1}: reward={total_reward:.2f}, length={steps}, checkpoints={info['checkpoint_index']}")

print(f"\nMean reward: {sum(rewards)/len(rewards):.2f}")
print(f"Mean length: {sum(lengths)/len(lengths):.2f}")
print(f"Mean checkpoints: {sum(checkpoints_reached)/len(checkpoints_reached):.2f}")
print(f"Max checkpoints (out of 113): {max(checkpoints_reached)}")