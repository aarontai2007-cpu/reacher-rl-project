import pandas as pd
import matplotlib.pyplot as plt

baseline = pd.read_csv("logs_reacher/monitor.csv", skiprows=1)
low_gear = pd.read_csv("logs_reacher_low_gear/monitor.csv", skiprows=1)

baseline["cumulative_steps"] = baseline["l"].cumsum()
low_gear["cumulative_steps"] = low_gear["l"].cumsum()

baseline["reward_smooth"] = baseline["r"].rolling(window=20).mean()
low_gear["reward_smooth"] = low_gear["r"].rolling(window=20).mean()

plt.figure(figsize=(10, 6))
plt.plot(baseline["cumulative_steps"], baseline["reward_smooth"], linewidth=2, label="Baseline (gear=200)")
plt.plot(low_gear["cumulative_steps"], low_gear["reward_smooth"], linewidth=2, label="Low gear (gear=50)")

plt.xlabel("Training timesteps")
plt.ylabel("Episode reward (smoothed)")
plt.title("Reacher: baseline vs weaker motor (gear ratio)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("gear_comparison.png", dpi=150)
plt.show()

print("Saved comparison to gear_comparison.png")