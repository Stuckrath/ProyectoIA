import gymnasium as gym
from wrappers.reward_wrapper import BipedRewardWrapper, RewardConfig


REWARD_REGISTRY: dict[str, tuple[type[gym.Wrapper], dict] | None] = {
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
        
    "custom_v4": (
                BipedRewardWrapper,
                {
                    "config": RewardConfig(
                        w_vel=2,
                        v_max=2,
                        w_theta=2.1,
                        w_z=3.0,
                        w_ctrl= 0.015,
                        w_smooth = 0.015,
                        w_double_air = 1.2
                    )
                },
            ),
    "custom_v5": (
                    BipedRewardWrapper,
                    {
                        "config": RewardConfig(
                            w_vel=2,
                            v_max=2,
                            w_theta=2.1,
                            w_z=3.0,
                            w_ctrl= 0.015,
                            w_smooth = 0.015,
                            w_double_air = 0.5,
                            w_alt_step= 0.3,
                            min_swing_steps = 6,
                            min_foot_lead = -0.05
                        )
                    },
                ),
    "custom_v6": (
        BipedRewardWrapper,
        {
            "config": RewardConfig(
                w_vel=2.0,
                v_max=2.0,
                w_theta=3.0,          # Subido de 2.1 -> 3.0 para enderezar el torso y quitar el contrapeso
                w_z=3.0,
                w_ctrl=0.015,
                w_smooth=0.015,
                w_double_air=0.5,
                w_alt_step=0.35,      # Ligero refuerzo al bono de alternancia 1-1
                min_swing_steps=6,
                min_foot_lead=-0.25,  # Relajado de -0.05 -> -0.25 para reactivar r_alt_step en pasos reales
                max_air_steps=45,     # Reducido de 75 -> 45 (~0.36 s) para impedir que retenga una pierna 2 pasos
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