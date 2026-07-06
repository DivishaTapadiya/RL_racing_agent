
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from stable_baselines3 import PPO
from racing_env1 import RacingEnv
import pygame

# Create environment with rendering enabled
env = RacingEnv(render_mode="human")

# Load trained model
model = PPO.load("ppo_racing")

# Reset environment
state, info = env.reset()

running = True

while running:

    # Allow window to close
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # AI chooses an action
    action, _ = model.predict(state, deterministic=True)

    # Take action
    state, reward, terminated, truncated, info = env.step(action)

    # Draw environment
    env.render()

    # Slow down visualization slightly
    pygame.time.delay(50)

    # Restart episode when finish line is reached
    if terminated or truncated:
        print("Episode Finished")
        state, info = env.reset()

env.close()