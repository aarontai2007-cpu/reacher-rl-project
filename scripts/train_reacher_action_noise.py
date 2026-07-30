import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import numpy as np
import os

# Custom wrapper that adds Gaussian noise to every action
class NoisyActionWrapper(gym.ActionWrapper):
    def __init__(self, env, noise_std=0.2):
        super().__init__(env)
        self.noise_std = noise_std

    def action(self, action):
        noise = np.random.normal(0, self.noise_std, size=action.shape)
        noisy_action = action + noise
        # Keep it within the valid action range [-1, 1]
        return np.clip(noisy_action, self.action_space.low, self.action_space.high)

log_dir = "logs_reacher_action_noise"
os.makedirs(log_dir, exist_ok=True)

env = gym.make("Reacher-v5")
env = NoisyActionWrapper(env, noise_std=0.2)
env = Monitor(env, log_dir)

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)

model.save("reacher_action_noise_agent")

print("Training done!")

env = gym.make("Reacher-v5", render_mode="human")
env = NoisyActionWrapper(env, noise_std=0.2)
obs, info = env.reset()

for _ in range(2000):
    action, _states = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
env.close()