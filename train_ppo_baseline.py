import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch
torch.set_num_threads(1)
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3 import PPO #Implementación de PPO

from wrappers.reward_wrapper import BipedRewardWrapper, RewardConfig

REWARD_REGISTRY = {
    # Opción 1: Recompensa original de Walker2d-v5 / Humanoid-v5
    "default": None,

    # Opción 2: Tu wrapper personalizado con los pesos base equilibrados
    "custom_base": (
        BipedRewardWrapper,
        {
            "config": RewardConfig(
                w_vel=1.5,
                v_max=3.0,
                w_alive=1.0,
                w_theta=2.0,
                w_z=2.0,
                w_ctrl=0.05,
                w_smooth=0.05,
            )
        },
    ),

    "custom_v2": (
        BipedRewardWrapper,
        {
            "config": RewardConfig(
                w_vel=2,
                v_max=2,
                w_theta=2.1,
                w_z=1.0,
            )
        },
    ),

    "custom_v3": (
            BipedRewardWrapper,
            {
                "config": RewardConfig(
                    w_vel=2,
                    v_max=2,
                    w_theta=2.1,
                    w_z=3.0,
                    w_ctrl= 0.015,
                    w_smooth = 0.015
                )
            },
        ),
}

def aplicar_reward_wrapper(env: gym.Env, modo: str) -> gym.Env:
    """Función fábrica que envuelve el entorno según el `modo` elegido.
    Definirla como función de nivel superior permite que SubprocVecEnv la serialice sin errores al crear procesos paralelos."""
    
    if modo not in REWARD_REGISTRY:
        opciones = list(REWARD_REGISTRY.keys())
        raise ValueError(f"Modo '{modo}' no existe. Opciones válidas: {opciones}")

    entrada = REWARD_REGISTRY[modo]

    # Si es "default" (None), devuelve el entorno original intacto
    if entrada is None:
        return env

    wrapper_cls, kwargs = entrada
    return wrapper_cls(env, **kwargs)

class RewardTermsCallback(BaseCallback):
    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if infos and "reward_terms" in infos[0]:
            keys = infos[0]["reward_terms"].keys()
            for k in keys:
                valores = [info["reward_terms"][k] for info in infos if "reward_terms" in info]
                if valores:
                    self.logger.record_mean(f"reward_terms/{k}", float(np.mean(valores)))
        return True

def entrenar_y_grabar(modo_recompensa: str = "custom_base", total_timesteps: int = 1_500_000):
    print(f"=== Iniciando experimento con recompensa: [{modo_recompensa}] ===")

    #Definir rutas dentro de carpeta outputs, y crear las carpetas si es que no existen
    MODELS_DIR = os.path.join("outputs", "models")
    VIDEOS_DIR = os.path.join("outputs", "videos")
    LOGS_DIR = os.path.join("outputs", "logs")
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    # ===> CREACIÓN Y VECTORIZACIÓN DEL ENTORNO DE ENTRENAMIENTO

    # make_vec_env crea simulaciones independientes de Walker2d-v5 en paralelo para evitar experiencias correlacionadas entre si:
    # - vec_env_cls : Ejecuta cada entorno como un subproceso independiente, apropiado para "entornos pesados".
    # - Se usa wrapper_kwargs para facilitar hacer cambios a la configuración (solo se cambia el valor de un argumento en cfg)
    vec_env = make_vec_env("Walker2d-v5", n_envs=8, seed=42, vec_env_cls=SubprocVecEnv, wrapper_class=aplicar_reward_wrapper, wrapper_kwargs={"modo": modo_recompensa})

    # VecNormalize envuelve los 4 entornos para estandarizar los números:
    # - norm_obs=True: escala las 17 observaciones con media 0 y varianza 1.
    # - norm_reward=True: escala las recompensas para estabilizar los gradientes.
    # - clip_obs=10.0: recorta valores extremos atípicos para evitar picos numéricos.
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)


    # ===> CONFIGURACIÓN DEL ALGORITMO PPO
    model = PPO(
        policy="MlpPolicy", # Multi-Layer Perceptron, para observaciones en formato de vector numérico 
        env=vec_env,
        learning_rate=3e-4, # Velocidad a la que se actualizan los pesos de la red (HP)
        n_steps=2048, # Número de pasos por entorno antes de pausar para entrenar la red
        batch_size=64, #Cantidad de pasos que se usa por "lote" para cada paso del gradient descent
        n_epochs=10, # Cuantes veces se reutiliza el lote de pasos antes de descartarlo
        gamma=0.99, #Cuanto se valora recompensas futuras frente a las inmediatas
        gae_lambda=0.95, # Parámetro de Generalized Advantage Estimation. suaviza la estimación de qué tan buena fue una acción frente al promedio esperado.
        clip_range=0.2, #Máximo que una actualización puede modificar a la política
        verbose=1, #Imprime en conla las métricas cada iteración
        tensorboard_log=LOGS_DIR, # Carpeta donde se guardan los registros para graficar curvas.
        seed=42,
    )

    # ===> Entrenamiento del modelo (PPO)
    
    model.learn(total_timesteps=total_timesteps, tb_log_name=f"ppo_{modo_recompensa}", callback=RewardTermsCallback())
    ruta_modelo = os.path.join(MODELS_DIR, f"ppo_walker2d_{modo_recompensa}")
    ruta_vecnorm = os.path.join(MODELS_DIR, f"ppo_walker2d_{modo_recompensa}_vecnorm.pkl")
    model.save(ruta_modelo)
    vec_env.save(ruta_vecnorm)
    vec_env.close()

    # ===> Preparación del entorno de evaluación/grabación

    # Creamos un único entorno nuevo exclusivamente para evaluar y grabar:
    # - render_mode="rgb_array": obligatorio para grabar video. En lugar de abrir una
    #   ventana en pantalla ("human"), entrega cada fotograma como una matriz de píxeles.
    eval_env = gym.make(
        "Walker2d-v5",
        render_mode="rgb_array",
        width=1280,
        height=720,
        camera_name="track",  # Sigue el centro de masa automáticamente
    )
    eval_env = aplicar_reward_wrapper(eval_env, modo=modo_recompensa)

    # Envolvemos eval_env con RecordVideo para capturar esos fotogramas en un archivo .mp4:
    # - episode_trigger: función que recibe el número de episodio (0, 1, 2...) y devuelve True si debe grabarlo. Aquí graba el episodio 0 y el 1 (los 2 primeros).
    eval_env = RecordVideo(
        eval_env,
        video_folder=VIDEOS_DIR,
        name_prefix=f"ppo_{modo_recompensa}",
        episode_trigger=lambda ep: ep < 2,
        fps=60,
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

    while episodios < 2:
        # Durante el entrenamiento, PPO añade ruido aleatorio a las acciones para explorar.
        # Con deterministic=True apagamos ese ruido y usamos la mejor acción aprendida.
        # El segundo valor devuelto (_) es el estado interno (solo usado en redes recurrentes LSTM).
        action, _ = model.predict(obs, deterministic=True)

        # Ejecuta la acción en el simulador. Como eval_vec_env es un VecEnv (vectorizado),
        # devuelve listas/arreglos de tamaño 1 (por eso accedemos con [0]).
        obs, reward, dones, infos = eval_vec_env.step(action)
        recompensa_ep += reward[0]

        # En entornos vectorizados (VecEnv), cuando un episodio termina (dones[0] == True),
        # SB3 reinicia el entorno automáticamente en el fondo; no hace falta llamar a reset().
        if dones[0]:
            episodios += 1
            print(f"[{modo_recompensa}] Episodio {episodios} | Recompensa: {recompensa_ep:.2f}")
            recompensa_ep = 0.0

    # Cierra el entorno y fuerza a RecordVideo a codificar y guardar el archivo .mp4 en disco.
    eval_vec_env.close()
    print(f"Archivos guardados: {ruta_modelo}.zip\n")


# ===> Punto de entrada del Script
# Para asegurar que la función solo se ejecute en el proceso principal y no en procesos hijo.
if __name__ == "__main__":
    MODO_ACTIVO = "custom_v3"
    entrenar_y_grabar(modo_recompensa=MODO_ACTIVO, total_timesteps=1_500_000)