import pandas as pd
import matplotlib.pyplot as plt

baseline_300k = pd.read_csv("logs_reacher_baseline_300k/monitor.csv", skiprows=1)
action_noise = pd.read_csv("logs_reacher_action_noise/monitor.csv", skiprows=1)

for df in [baseline_300k, action_noise]:
    df["cumulative_steps"] = df["l"].cumsum()
    df["reward_smooth"] = df["r"].rolling(window=20).mean()

plt.figure(figsize=(10, 6))
plt.plot(baseline_300k["cumulative_steps"], baseline_300k["reward_smooth"], linewidth=2, label="Baseline, no noise (300k steps)")
plt.plot(action_noise["cumulative_steps"], action_noise["reward_smooth"], linewidth=2, label="Action noise, std=0.2 (100k steps)")

plt.xlabel("Training timesteps")
plt.ylabel("Episode reward (smoothed)")
plt.title("Reacher: effect of action noise on learning")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("noise_comparison.png", dpi=150)
plt.show()

print("Saved comparison to noise_comparison.png")