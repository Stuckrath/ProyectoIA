import os
from config import ExperimentConfig

CFG = ExperimentConfig.from_cli()
os.environ["OMP_NUM_THREADS"] = str(CFG.algo_config.num_threads)
os.environ["MKL_NUM_THREADS"] = str(CFG.algo_config.num_threads)

import torch
torch.set_num_threads(CFG.algo_config.num_threads)
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.base_class import BaseAlgorithm
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3 import PPO, SAC

from callbacks.rl_callbacks import RewardTermsCallback
from wrappers.reward_registry import aplicar_reward_wrapper


def crear_modelo(cfg: ExperimentConfig, vec_env) -> BaseAlgorithm:
    """Instancia el algoritmo seleccionado en `cfg.algo` sobre el entorno vectorizado."""
    if cfg.algo == "ppo":
        return PPO(
            policy=cfg.ppo.policy,
            env=vec_env,
            learning_rate=cfg.ppo.learning_rate,
            n_steps=cfg.ppo.n_steps,
            batch_size=cfg.ppo.batch_size,
            n_epochs=cfg.ppo.n_epochs,
            gamma=cfg.ppo.gamma,
            gae_lambda=cfg.ppo.gae_lambda,
            clip_range=cfg.ppo.clip_range,
            device=cfg.ppo.device,
            verbose=1,
            tensorboard_log=cfg.paths.logs_dir,
            seed=cfg.seed,
        )

    if cfg.algo == "sac":
        return SAC(
            policy=cfg.sac.policy,
            env=vec_env,
            learning_rate=cfg.sac.learning_rate,
            buffer_size=cfg.sac.buffer_size,
            learning_starts=cfg.sac.learning_starts,
            batch_size=cfg.sac.batch_size,
            tau=cfg.sac.tau,
            gamma=cfg.sac.gamma,
            train_freq=cfg.sac.train_freq,
            gradient_steps=cfg.sac.gradient_steps,
            ent_coef=cfg.sac.ent_coef,
            device=cfg.sac.device,
            verbose=1,
            tensorboard_log=cfg.paths.logs_dir,
            seed=cfg.seed,
        )

    raise ValueError(f"Algoritmo '{cfg.algo}' no soportado. Usa 'ppo' o 'sac'.")


def obtener_prefijo_video(videos_dir: str, prefijo_base: str) -> str:
    """Devuelve un prefijo con índice incremental (_1, _2, ...) para no sobrescribir videos."""
    existentes = os.listdir(videos_dir) if os.path.exists(videos_dir) else []
    indice = 1
    while any(nombre.startswith(f"{prefijo_base}_{indice}-") for nombre in existentes):
        indice += 1
    return f"{prefijo_base}_{indice}"


def entrenar_y_grabar(cfg: ExperimentConfig) -> None:
    cfg.paths.crear_directorios()
    activo = cfg.algo_config
    vec_cls = SubprocVecEnv if activo.use_subproc else DummyVecEnv

    env_slug = cfg.env.env_id.lower().split("-")[0]  # "walker2d" o "humanoid"
    etiqueta = f"{cfg.modo_recompensa}_s{cfg.seed}"
    prefijo = f"{cfg.algo}_{env_slug}_{etiqueta}"

    print(
        f"=== [{cfg.algo.upper()}] {prefijo} | Entorno: {cfg.env.env_id} | "
        f"Pasos: {cfg.total_timesteps:,} | Envs: {cfg.env.n_envs} ({vec_cls.__name__}) ==="
    )


    # ===> Creación y vectorización del entorno de entrenamiento

    # make_vec_env crea simulaciones independientes de Walker2d-v5 en paralelo para evitar experiencias correlacionadas entre si:
    # - vec_env_cls : Ejecuta cada entorno como un subproceso independiente (PPO) o en hilo principal (SAC).
    # - Se usa wrapper_kwargs para facilitar hacer cambios a la configuración (solo se cambia el valor de un argumento en cfg)
    vec_env = make_vec_env(
        cfg.env.env_id,
        n_envs=cfg.env.n_envs,
        seed=cfg.seed,
        vec_env_cls=vec_cls,
        wrapper_class=aplicar_reward_wrapper,
        wrapper_kwargs={"modo": cfg.modo_recompensa},
    )

    # VecNormalize envuelve los entornos para estandarizar los números:
    # - norm_obs=True: escala las 17 observaciones con media 0 y varianza 1.
    # - norm_reward=True: escala las recompensas para estabilizar los gradientes.
    # - clip_obs=10.0: recorta valores extremos atípicos para evitar picos numéricos.
    vec_env = VecNormalize(
        vec_env,
        norm_obs=cfg.env.norm_obs,
        norm_reward=cfg.env.norm_reward,
        clip_obs=cfg.env.clip_obs,
    )

    # ===> Construcción y entrenamiento del modelo
    model = crear_modelo(cfg, vec_env)
    model.learn(
        total_timesteps=cfg.total_timesteps,
        tb_log_name=f"{cfg.algo}_{etiqueta}",
        callback=RewardTermsCallback(),
    )

    ruta_modelo = os.path.join(cfg.paths.models_dir, prefijo)
    ruta_vecnorm = os.path.join(cfg.paths.models_dir, f"{prefijo}_vecnorm.pkl")
    model.save(ruta_modelo)
    vec_env.save(ruta_vecnorm)
    vec_env.close()

    # ===> Preparación del entorno de evaluación/grabación

    # Creamos un único entorno nuevo exclusivamente para evaluar y grabar:
    # - render_mode="rgb_array": obligatorio para grabar video. En lugar de abrir una
    #   ventana en pantalla ("human"), entrega cada fotograma como una matriz de píxeles.
    render_mode = "rgb_array" if cfg.record_video else None
    eval_kwargs = {"width": 1280, "height": 720, "camera_name": "track"} if cfg.record_video else {}
    eval_env = gym.make(cfg.env.env_id, render_mode=render_mode, **eval_kwargs)
    eval_env = aplicar_reward_wrapper(eval_env, modo=cfg.modo_recompensa)
    if cfg.record_video:
        prefijo_video = obtener_prefijo_video(cfg.paths.videos_dir, prefijo)
        eval_env = RecordVideo(
            eval_env,
            video_folder=cfg.paths.videos_dir,
            name_prefix=prefijo_video,
            episode_trigger=lambda ep: ep < cfg.eval_episodes,
            fps=cfg.video_fps,
        )
    
    # Aunque solo tenemos 1 entorno de evaluación, SB3 exige que tenga interfaz vectorizada
    # para poder aplicarle VecNormalize. DummyVecEnv envuelve 1 solo entorno en el hilo principal.
    eval_vec_env = DummyVecEnv([lambda: eval_env])
    # Cargamos las estadísticas de normalización guardadas durante el entrenamiento.
    eval_vec_env = VecNormalize.load(ruta_vecnorm, eval_vec_env)
    # training=False: congela las medias/desviaciones para que la evaluación no las altere.
    eval_vec_env.training = False
    # norm_reward=False: desactiva el escalado de recompensa para ver el puntaje real en consola.
    eval_vec_env.norm_reward = False

    # ===> Evaluación determinista

    # Reinicia el entorno y devuelve la primera observación ya normalizada.
    obs = eval_vec_env.reset()
    episodios = 0
    recompensa_ep = 0.0

    while episodios < cfg.eval_episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, _infos = eval_vec_env.step(action)
        recompensa_ep += reward[0]

        if dones[0]:
            episodios += 1
            print(f"[{prefijo}] Episodio {episodios} | Recompensa: {recompensa_ep:.2f}")
            recompensa_ep = 0.0

    # Cierra el entorno y fuerza a RecordVideo a codificar y guardar el archivo .mp4 en disco.
    eval_vec_env.close()
    print(f"Archivos guardados: {ruta_modelo}.zip\n")


if __name__ == "__main__":
    entrenar_y_grabar(CFG)