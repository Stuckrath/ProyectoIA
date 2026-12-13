from dataclasses import dataclass, field
import argparse
import os

@dataclass
class PathsConfig:
    models_dir: str = os.path.join("outputs", "models")
    videos_dir: str = os.path.join("outputs", "videos")
    logs_dir: str = os.path.join("outputs", "logs")

    def crear_directorios(self) -> None:
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.videos_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)


@dataclass
class EnvConfig:
    env_id: str = "Walker2d-v5"
    n_envs: int = 8
    norm_obs: bool = True
    norm_reward: bool = True
    clip_obs: float = 10.0


@dataclass
class PPOConfig:
    policy: str = "MlpPolicy" # Multi-Layer Perceptron, para observaciones en formato de vector numérico 
    learning_rate: float = 3e-4 # Velocidad a la que se actualizan los pesos de la red (HP)
    n_steps: int = 2048 # Número de pasos por entorno antes de pausar para entrenar la red
    batch_size: int = 64 #Cantidad de pasos que se usa por "lote" para cada paso del gradient descent
    n_epochs: int = 10 # Cuantes veces se reutiliza el lote de pasos antes de descartarlo
    gamma: float = 0.99 #Cuanto se valora recompensas futuras frente a las inmediatas
    gae_lambda: float = 0.95  # Parámetro de Generalized Advantage Estimation. suaviza la estimación de qué tan buena fue una acción frente al promedio esperado.
    clip_range: float = 0.2 #Máximo que una actualización puede modificar a la política
    n_envs: int = 8
    use_subproc: bool = True
    num_threads: int = 1
    default_timesteps: int = 1_500_000
    device: str = "cpu"


@dataclass
class SACConfig:
    policy: str = "MlpPolicy" # Multi-Layer Perceptron, para observaciones en formato de vector numérico 
    learning_rate: float = 3e-4 # Velocidad a la que se actualizan los pesos de la red (HP)
    buffer_size: int = 300_000
    learning_starts: int = 10_000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    train_freq: int = 4          # Actualiza cada 4 pasos de entorno (reduce overhead de Python)
    gradient_steps: int = 4      # Ratio UTD 1:1 ejecutado cada 4 pasos (reduce overhead de Python)
    ent_coef: str = "auto"
    n_envs: int = 4              # DummyVecEnv con 4 entornos evita la latencia IPC de SubprocVecEnv
    use_subproc: bool = False
    num_threads: int = 4
    default_timesteps: int = 400_000
    device: str = "auto"


@dataclass
class ExperimentConfig:
    algo: str = "ppo"
    modo_recompensa: str = "custom_v3"
    total_timesteps: int = 1_500_000
    seed: int = 42
    eval_episodes: int = 2
    record_video: bool = True
    video_fps: int = 60
    paths: PathsConfig = field(default_factory=PathsConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sac: SACConfig = field(default_factory=SACConfig)

    @property
    def algo_config(self) -> PPOConfig | SACConfig:
        return self.ppo if self.algo == "ppo" else self.sac

    @classmethod
    def from_cli(cls) -> "ExperimentConfig":
        """Crea la configuración base y sobreescribe valores desde argumentos de consola."""
        from wrappers.reward_registry import REWARD_REGISTRY

        cfg = cls()
        parser = argparse.ArgumentParser(
            description="Entrenamiento unificado (PPO / SAC) para agentes bípedos en MuJoCo."
        )
        parser.add_argument(
            "--algo",
            type=str,
            default=cfg.algo,
            choices=["ppo", "sac"],
            help=f"Algoritmo de RL a ejecutar (default: {cfg.algo})",
        )
        parser.add_argument(
            "--modo",
            type=str,
            default=cfg.modo_recompensa,
            choices=list(REWARD_REGISTRY.keys()),
            help=f"Función de recompensa registrada (default: {cfg.modo_recompensa})",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=cfg.seed,
            help=f"Semilla aleatoria (default: {cfg.seed})",
        )
        parser.add_argument(
            "--timesteps",
            type=int,
            default=None,
            help="Pasos totales de entrenamiento (default: según algoritmo)",
        )
        parser.add_argument(
            "--n-envs",
            type=int,
            default=None,
            help="Entornos paralelos (default: según algoritmo)",
        )
        parser.add_argument(
            "--env",
            type=str,
            default=cfg.env.env_id,
            help=f"ID del entorno Gymnasium (default: {cfg.env.env_id})",
        )
        parser.add_argument(
            "--no-video",
            action="store_true",
            help="Desactiva la grabación de video .mp4 al finalizar.",
        )

        args = parser.parse_args()
        cfg.algo = args.algo.lower()
        cfg.modo_recompensa = args.modo
        cfg.seed = args.seed
        cfg.env.env_id = args.env
        cfg.record_video = not args.no_video

        activo = cfg.algo_config
        cfg.env.n_envs = args.n_envs if args.n_envs is not None else activo.n_envs
        cfg.total_timesteps = (
            args.timesteps if args.timesteps is not None else activo.default_timesteps
        )
        return cfg