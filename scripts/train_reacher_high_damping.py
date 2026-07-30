import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import os

log_dir = "logs_reacher_high_damping"
os.makedirs(log_dir, exist_ok=True)

xml_path = os.path.abspath("reacher_damping_high.xml")

env = gym.make("Reacher-v5", xml_file=xml_path)
env = Monitor(env, log_dir)

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)

model.save("reacher_high_damping_agent")

print("Training done!")

env = gym.make("Reacher-v5", xml_file=xml_path, render_mode="human")
obs, info = env.reset()

for _ in range(2000):
    action, _states = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()