import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from stable_baselines3 import PPO
from racing_env1 import RacingEnv


env = RacingEnv(render_mode=None)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1
)

model.learn(total_timesteps=90000)

model.save("ppo_racing")

env.close()

print("Training Complete!")