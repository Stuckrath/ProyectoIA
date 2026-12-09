import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# 1. Crear entorno de evaluación con cámara de seguimiento
eval_env = gym.make(
    "Walker2d-v5",
    render_mode="rgb_array",
    camera_name="track",
    width=1280,
    height=720,
)
eval_env = RecordVideo(
    eval_env,
    video_folder="videos_walker",
    name_prefix="ppo_custom_track",
    episode_trigger=lambda ep: ep < 2,
    fps=60,
)

# 2. Cargar normalización y modelo ya entrenado
eval_vec_env = DummyVecEnv([lambda: eval_env])
eval_vec_env = VecNormalize.load("ppo_walker2d_custom_v2_vecnorm.pkl", eval_vec_env)
eval_vec_env.training = False
eval_vec_env.norm_reward = False

model = PPO.load("ppo_walker2d_custom_v2")

# 3. Grabar 2 episodios
obs = eval_vec_env.reset()
episodios = 0
while episodios < 2:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, dones, info = eval_vec_env.step(action)
    if dones[0]:
        episodios += 1

eval_vec_env.close()
print("Video regrabado con seguimiento de cámara en ./videos_walker/")