import pandas as pd
import matplotlib.pyplot as plt

baseline_300k = pd.read_csv("logs_reacher_baseline_300k/monitor.csv", skiprows=1)
noise_300k = pd.read_csv("logs_reacher_action_noise_300k/monitor.csv", skiprows=1)

for df in [baseline_300k, noise_300k]:
    df["cumulative_steps"] = df["l"].cumsum()
    df["reward_smooth"] = df["r"].rolling(window=20).mean()

plt.figure(figsize=(10, 6))
plt.plot(baseline_300k["cumulative_steps"], baseline_300k["reward_smooth"], linewidth=2, label="Baseline, no noise (300k steps)")
plt.plot(noise_300k["cumulative_steps"], noise_300k["reward_smooth"], linewidth=2, label="Action noise, std=0.2 (300k steps)")

plt.xlabel("Training timesteps")
plt.ylabel("Episode reward (smoothed)")
plt.title("Reacher: action noise at equal training budget (300k steps)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("noise_final_comparison.png", dpi=150)
plt.show()

print("Saved comparison to noise_final_comparison.png")