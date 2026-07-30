import pandas as pd
import matplotlib.pyplot as plt

# Load both runs
baseline = pd.read_csv("logs_reacher/monitor.csv", skiprows=1)
high_damping = pd.read_csv("logs_reacher_high_damping/monitor.csv", skiprows=1)

baseline["cumulative_steps"] = baseline["l"].cumsum()
high_damping["cumulative_steps"] = high_damping["l"].cumsum()

baseline["reward_smooth"] = baseline["r"].rolling(window=20).mean()
high_damping["reward_smooth"] = high_damping["r"].rolling(window=20).mean()

plt.figure(figsize=(10, 6))
plt.plot(baseline["cumulative_steps"], baseline["reward_smooth"], linewidth=2, label="Baseline (damping=1)")
plt.plot(high_damping["cumulative_steps"], high_damping["reward_smooth"], linewidth=2, label="High damping (damping=5)")

plt.xlabel("Training timesteps")
plt.ylabel("Episode reward (smoothed)")
plt.title("Reacher: baseline vs high joint damping")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("damping_comparison.png", dpi=150)
plt.show()

print("Saved comparison to damping_comparison.png")