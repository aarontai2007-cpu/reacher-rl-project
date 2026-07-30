import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class FixedNoiseWrapper(gym.ActionWrapper):
    def __init__(self, env, noise_std):
        super().__init__(env)
        self.noise_std = noise_std

    def action(self, action):
        noise = np.random.normal(0, self.noise_std, size=action.shape)
        noisy_action = action + noise
        return np.clip(noisy_action, self.action_space.low, self.action_space.high)

def evaluate(model, noise_std, n_episodes=30):
    env = gym.make("Reacher-v5")
    env = FixedNoiseWrapper(env, noise_std)
    rewards = []
    for _ in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        rewards.append(total_reward)
    env.close()
    return np.mean(rewards)

# Load all three trained agents
baseline = PPO.load("reacher_agent")
fixed_noise = PPO.load("reacher_action_noise_agent")
domain_rand = PPO.load("reacher_domain_randomization_agent")

test_noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

results = {"noise_level": [], "baseline": [], "fixed_noise_0.2": [], "domain_randomized": []}

for noise in test_noise_levels:
    print(f"Testing at noise level {noise}...")
    results["noise_level"].append(noise)
    results["baseline"].append(evaluate(baseline, noise))
    results["fixed_noise_0.2"].append(evaluate(fixed_noise, noise))
    results["domain_randomized"].append(evaluate(domain_rand, noise))

df = pd.DataFrame(results)
df.to_csv("generalization_results.csv", index=False)
print(df)

plt.figure(figsize=(10, 6))
plt.plot(df["noise_level"], df["baseline"], marker="o", linewidth=2, label="Trained on no noise")
plt.plot(df["noise_level"], df["fixed_noise_0.2"], marker="o", linewidth=2, label="Trained on fixed noise (std=0.2)")
plt.plot(df["noise_level"], df["domain_randomized"], marker="o", linewidth=2, label="Trained with domain randomization (0.0-0.4)")

plt.xlabel("Test-time noise level (std)")
plt.ylabel("Average episode reward")
plt.title("Generalization across noise levels: fixed vs domain-randomized training")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("generalization_comparison.png", dpi=150)
plt.show()

print("Saved comparison to generalization_comparison.png")