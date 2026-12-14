import argparse
import os
import gymnasium as gym
from gymnasium.wrappers import FlattenObservation, FrameStackObservation, RecordVideo
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import PathsConfig
from wrappers.reward_registry import REWARD_REGISTRY, aplicar_reward_wrapper
from wrappers.terrain_wrapper import TerrainPerturbationWrapper, asegurar_xml_terreno

ALGORITMOS = {
    "ppo": PPO,
    "sac": SAC,
}


def obtener_prefijo_video(videos_dir: str, prefijo_base: str) -> str:
    """Devuelve un prefijo con índice incremental (_1, _2, ...) para no sobrescribir videos."""
    existentes = os.listdir(videos_dir) if os.path.exists(videos_dir) else []
    indice = 1
    while any(nombre.startswith(f"{prefijo_base}_{indice}-") for nombre in existentes):
        indice += 1
    return f"{prefijo_base}_{indice}"


def resolver_prefijo_modelo(args: argparse.Namespace) -> str:
    """Construye el nombre base del modelo siguiendo la convención de `train.py`."""
    env_slug = args.env.lower().split("-")[0]
    if args.task == "legacy":
        return f"{args.algo}_{env_slug}_{args.modo}_s{args.seed}"

    sufijo_xfer = "_xfer" if args.xfer else ""
    return f"{args.algo}_{env_slug}_{args.task}{sufijo_xfer}_{args.modo}_s{args.seed}"


def evaluar_modelo(args: argparse.Namespace) -> None:
    paths = PathsConfig()
    paths.crear_directorios()

    prefijo_modelo = resolver_prefijo_modelo(args)
    ruta_modelo = os.path.join(paths.models_dir, f"{prefijo_modelo}.zip")
    ruta_vecnorm = os.path.join(paths.models_dir, f"{prefijo_modelo}_vecnorm.pkl")

    if not os.path.exists(ruta_modelo):
        raise FileNotFoundError(f"No se encontró el modelo: {ruta_modelo}")
    if not os.path.exists(ruta_vecnorm):
        raise FileNotFoundError(f"No se encontró VecNormalize: {ruta_vecnorm}")

    ruta_xml = asegurar_xml_terreno(args.env)
    render_mode = "rgb_array" if not args.no_video else None
    cam_kwargs = {"width": 1280, "height": 720, "camera_name": "track"} if not args.no_video else {}

    min_push = (
        args.push_min
        if args.push_min is not None
        else (args.push * 0.5 if args.push > 0.0 else 0.0)
    )

    env = gym.make(
        args.env,
        render_mode=render_mode,
        xml_file=ruta_xml,
        healthy_z_range=(-50.0, 50.0),
        **cam_kwargs,
    )
    env = TerrainPerturbationWrapper(
        env,
        max_slope_deg=args.slope,
        flat_prob=args.flat_prob,
        min_push_force=min_push,
        max_push_force=args.push,
    )
    env = aplicar_reward_wrapper(env, modo=args.modo)

    if args.frame_stack > 1:
        env = FrameStackObservation(env, stack_size=args.frame_stack)
        env = FlattenObservation(env)

    if not args.no_video:
        prefijo_eval = f"eval_{prefijo_modelo}_s{int(args.slope)}_p{int(args.push)}"
        prefijo_video = obtener_prefijo_video(paths.videos_dir, prefijo_eval)
        env = RecordVideo(
            env,
            video_folder=paths.videos_dir,
            name_prefix=prefijo_video,
            episode_trigger=lambda ep: ep < args.episodes,
            fps=60,
        )

    eval_vec_env = DummyVecEnv([lambda: env])
    eval_vec_env = VecNormalize.load(ruta_vecnorm, eval_vec_env)
    eval_vec_env.training = False
    eval_vec_env.norm_reward = False

    model = ALGORITMOS[args.algo].load(ruta_modelo, env=eval_vec_env)

    print(
        f"=== Evaluando {prefijo_modelo} | Pendiente: ±{args.slope}° | "
        f"Empujón: {min_push:.0f}–{args.push:.0f} N | Episodios: {args.episodes} ==="
    )

    eval_vec_env.seed(args.seed)
    obs = eval_vec_env.reset()

    episodios = 0
    recompensa_ep = 0.0
    pasos_ep = 0
    max_x = 0.0

    historial_pasos: list[int] = []
    historial_dist: list[float] = []
    historial_rew: list[float] = []

    while episodios < args.episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, _infos = eval_vec_env.step(action)

        recompensa_ep += float(reward[0])
        pasos_ep += 1

        if not dones[0]:
            x_actual = float(eval_vec_env.envs[0].unwrapped.data.qpos[0])
            if x_actual > max_x:
                max_x = x_actual
        else:
            episodios += 1
            historial_pasos.append(pasos_ep)
            historial_dist.append(max_x)
            historial_rew.append(recompensa_ep)

            print(
                f"Episodio {episodios}/{args.episodes} | "
                f"Pasos: {pasos_ep:4d} | Distancia: {max_x:5.2f} m | "
                f"Recompensa: {recompensa_ep:7.2f}"
            )
            recompensa_ep = 0.0
            pasos_ep = 0
            max_x = 0.0

    eval_vec_env.close()

    print(
        f"--- Promedio ({args.episodes} eps) | "
        f"Pasos: {np.mean(historial_pasos):.1f} | "
        f"Distancia: {np.mean(historial_dist):.2f} m | "
        f"Recompensa: {np.mean(historial_rew):.2f} ---"
    )
    if not args.no_video:
        print(f"Videos guardados en: {paths.videos_dir}/{prefijo_video}-episode-*.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluación de modelos entrenados en rampas y perturbaciones."
    )
    parser.add_argument("--algo", type=str, default="ppo", choices=["ppo", "sac"])
    parser.add_argument(
        "--task",
        type=str,
        default="ramps",
        choices=["ramps", "forces", "flat", "legacy"],
        help="Currículo con el que fue entrenado el modelo ('legacy' para modelos previos).",
    )
    parser.add_argument(
        "--xfer",
        action="store_true",
        help="Carga el modelo resultante de transferencia cruzada (_xfer).",
    )
    parser.add_argument(
        "--modo", type=str, default="custom_v6", choices=list(REWARD_REGISTRY.keys())
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env", type=str, default="Walker2d-v5")
    parser.add_argument(
        "--frame-stack",
        type=int,
        default=4,
        help="Cuadros apilados (4 para modelos con currículo, 1 para legacy).",
    )
    parser.add_argument("--slope", type=float, default=8.0, help="Ángulo máximo de rampa (grados).")
    parser.add_argument("--flat-prob", type=float, default=0.25, help="Probabilidad de tramo plano.")
    parser.add_argument("--push", type=float, default=0.0, help="Fuerza máxima de empujón (N).")
    parser.add_argument(
        "--push-min",
        type=float,
        default=None,
        help="Fuerza mínima de empujón (N). Por defecto es 50%% de --push.",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Cantidad de episodios a evaluar.")
    parser.add_argument("--no-video", action="store_true", help="Desactiva grabación de video.")
    evaluar_modelo(parser.parse_args())