from stable_baselines3 import PPO, SAC, DDPG
from FingerBallsEnv import FingerBallsEnv


filename = "guide_and_vel/PPO_fingerballs_high_guide10_squared_offset_actions_small_step_guide_olny_til_end_2e7_goal_cost_scaler_s9e52"

env = FingerBallsEnv(9, 52, guiding=True, use_vel=True, stepsize=.03, max_steps=30)

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=2e7)
model.save(filename)

model = PPO.load(filename, env=env)

obs, _ = env.reset()
env.render()
done = False

while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    env.render()

