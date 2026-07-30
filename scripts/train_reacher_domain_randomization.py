import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import numpy as np
import os

# Domain randomization: noise level itself varies EVERY EPISODE
class RandomizedNoiseWrapper(gym.ActionWrapper):
    def __init__(self, env, noise_std_range=(0.0, 0.4)):
        super().__init__(env)
        self.noise_std_range = noise_std_range
        self.current_noise_std = 0.0

    def reset(self, **kwargs):
        # Pick a new random noise level at the start of every episode
        self.current_noise_std = np.random.uniform(*self.noise_std_range)
        return self.env.reset(**kwargs)

    def action(self, action):
        noise = np.random.normal(0, self.current_noise_std, size=action.shape)
        noisy_action = action + noise
        return np.clip(noisy_action, self.action_space.low, self.action_space.high)

log_dir = "logs_reacher_domain_randomization"
os.makedirs(log_dir, exist_ok=True)

env = gym.make("Reacher-v5")
env = RandomizedNoiseWrapper(env, noise_std_range=(0.0, 0.4))
env = Monitor(env, log_dir)

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)

model.save("reacher_domain_randomization_agent")

print("Training done!")