import pandas as pd
import matplotlib.pyplot as plt

baseline_300k = pd.read_csv("logs_reacher_baseline_300k/monitor.csv", skiprows=1)
high_damping = pd.read_csv("logs_reacher_high_damping/monitor.csv", skiprows=1)
low_gear = pd.read_csv("logs_reacher_low_gear/monitor.csv", skiprows=1)

for df in [baseline_300k, high_damping, low_gear]:
    df["cumulative_steps"] = df["l"].cumsum()
    df["reward_smooth"] = df["r"].rolling(window=20).mean()

plt.figure(figsize=(10, 6))
plt.plot(baseline_300k["cumulative_steps"], baseline_300k["reward_smooth"], linewidth=2, label="Baseline, extended (gear=200, damping=1, 300k steps)")
plt.plot(high_damping["cumulative_steps"], high_damping["reward_smooth"], linewidth=2, label="High damping (damping=5, 100k steps)")
plt.plot(low_gear["cumulative_steps"], low_gear["reward_smooth"], linewidth=2, label="Low gear (gear=50, 100k steps)")

plt.xlabel("Training timesteps")
plt.ylabel("Episode reward (smoothed)")
plt.title("Reacher: does the baseline catch up with more training?")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("extended_comparison.png", dpi=150)
plt.show()

print("Saved comparison to extended_comparison.png")