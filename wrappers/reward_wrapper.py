# ==============================================================================
# reward_wrapper.py
# Módulo independiente con la función de recompensa personalizada para agentes
# bípedos en Gymnasium + MuJoCo (diseñado en Walker2d-v5, escalable a Humanoid-v5).
# ==============================================================================

from dataclasses import dataclass
import gymnasium as gym
import numpy as np


@dataclass
class RewardConfig:
    """Contenedor de hiperparámetros de la función de recompensa."""
    # --- Objetivo principal: avance ---
    w_vel: float = 1.5       # Peso de la velocidad horizontal hacia adelante (v_x)
    v_max: float = 3.0       # Tope de velocidad premiada (m/s) (~4.5 cuadros/s)

    # --- Estabilidad postural (elimina el salto en 45°) ---
    w_alive: float = 1.0     # Bono base por cada paso que el agente sigue de pie
    w_theta: float = 2.0     # Penalización por inclinar el torso lejos de 0 rad
    w_z: float = 2.0         # Penalización por alejarse de la altura ideal del torso
    z_ref: float = 1.25      # Altura erguida de referencia en Walker2d-v5 (en metros)

    # --- Eficiencia y suavidad motora (prepara para empujones externos) ---
    w_ctrl: float = 0.05     # Penalización por consumo energético (suma de torques^2)
    w_smooth: float = 0.05   # Penalización por cambios bruscos entre acciones consecutivas

    # --- Control de contacto (evita el salto a pies juntos) ---
    w_double_air: float = 0.4
    foot_right_geom: str = "foot_geom"
    foot_left_geom: str = "foot_left_geom"

    # --- Alternancia de pies
    w_air_limit: float = 0.03      # Evita mantener una pierna colgada indefinidamente
    max_air_steps: int = 75        # ~0.60 s por zancada antes de penalizar (no afecta trote normal)
    w_alt_step: float = 0.25       # Bono cada vez que aterriza el pie opuesto al anterior
    min_swing_steps: int = 15
    min_foot_lead: float = -0.05

class BipedRewardWrapper(gym.Wrapper):
    """
    Wrapper personalizado que intercepta cada paso (step) del entorno MuJoCo,
    lee el estado físico interno del robot y reemplaza la recompensa por defecto.

    Nota técnica: Heredamos de gym.Wrapper en lugar de gym.RewardWrapper porque
    RewardWrapper.reward(r) solo recibe el número de la recompensa original, mientras
    que nosotros necesitamos acceder al vector `action` y reiniciar `prev_action` en reset().
    """

    def __init__(self, env: gym.Env, config: RewardConfig | None = None):
        super().__init__(env)
        # Si no se pasa una configuración explícita, usa los valores por defecto
        self.cfg = config if config is not None else RewardConfig()
        # Guarda la acción del paso anterior (t - 1) para calcular suavidad
        self.prev_action: np.ndarray | None = None
        self.id_torso = self.unwrapped.model.body("torso").id
        self.id_pie_der = self.unwrapped.model.geom(self.cfg.foot_right_geom).id
        self.id_pie_izq = self.unwrapped.model.geom(self.cfg.foot_left_geom).id

        self.air_steps_der = 0
        self.air_steps_izq = 0
        self.prev_contacto_der = False
        self.prev_contacto_izq = False
        self.ultimo_pie_apoyo: str | None = None

    def reset(self, **kwargs):
        """
        Se ejecuta al iniciar cada episodio. Limpia la memoria de la acción previa
        para no penalizar al agente en el primer paso (t = 0).
        """
        obs, info = self.env.reset(**kwargs)
        self.prev_action = None
        self.air_steps_der = 0
        self.air_steps_izq = 0
        self.prev_contacto_der = False
        self.prev_contacto_izq = False
        self.ultimo_pie_apoyo = None
        return obs, info

    def step(self, action: np.ndarray):
        """
        Ejecuta un paso físico en MuJoCo y calcula nuestra recompensa modular.
        """
        # 1. Avanzar un paso en el simulador original
        obs, _original_reward, terminated, truncated, info = self.env.step(action)

        # 2. Leer magnitudes físicas directamente desde MuJoCo y el diccionario info
        vx = float(info.get("x_velocity", self.unwrapped.data.qvel[0]))

        # En Walker2d-v5, qpos almacena las posiciones generalizadas:
        # - qpos[0]: posición horizontal X del torso
        # - qpos[1]: altura vertical Z del torso (erguido ≈ 1.25 m)
        # - qpos[2]: ángulo de inclinación del torso en radianes (0.0 = totalmente vertical)
        torso_z = float(self.unwrapped.data.qpos[1])
        torso_angle = float(self.unwrapped.data.qpos[2])

        # Altura relativa al suelo (0.0 en plano; interpolada cuando uses DynamicTerrainWrapper)
        ground_z = float(info.get("ground_z", 0.0))
        torso_z_rel = torso_z - ground_z

        # 3. Calcular cada componente de la recompensa por separado

        # a) Recompensa de avance (acotada en v_max para evitar carreras inestables)
        vx_efectiva = np.clip(vx, -self.cfg.v_max, self.cfg.v_max)
        r_vel = self.cfg.w_vel * vx_efectiva

        # b) Bono de supervivencia (0.0 si el agente cayó en este paso)
        r_alive = self.cfg.w_alive if not terminated else 0.0

        # c) Penalizaciones posturales (cuadráticas para castigar desviaciones grandes)
        p_angle = self.cfg.w_theta * (torso_angle ** 2)
        p_height = self.cfg.w_z * ((torso_z_rel - self.cfg.z_ref) ** 2)

        # d) Costo energético: suma de los cuadrados de los torques aplicados
        p_ctrl = self.cfg.w_ctrl * float(np.sum(np.square(action)))

        # e) Suavidad de acción: diferencia cuadrática frente al torque del paso previo
        if self.prev_action is None:
            p_smooth = 0.0
        else:
            p_smooth = self.cfg.w_smooth * float(np.sum(np.square(action - self.prev_action)))

        # Actualizar memoria de acción para el siguiente paso
        self.prev_action = np.array(action, copy=True)

        # f) Penalización por tener ambos pies en el aire al mismo tiempo
        if self.unwrapped.data.ncon > 0:
            geoms_contacto = set(self.unwrapped.data.contact.geom1) | set(self.unwrapped.data.contact.geom2)
            contacto_der = self.id_pie_der in geoms_contacto
            contacto_izq = self.id_pie_izq in geoms_contacto
        else:
            contacto_der = False
            contacto_izq = False

        p_double_air = self.cfg.w_double_air if (not contacto_der and not contacto_izq) else 0.0

        # g) Recompensa por alternar pies
        swing_valido_der = self.air_steps_der >= self.cfg.min_swing_steps
        swing_valido_izq = self.air_steps_izq >= self.cfg.min_swing_steps

        self.air_steps_der = 0 if contacto_der else self.air_steps_der + 1
        self.air_steps_izq = 0 if contacto_izq else self.air_steps_izq + 1

        exceso_der = max(0, self.air_steps_der - self.cfg.max_air_steps)
        exceso_izq = max(0, self.air_steps_izq - self.cfg.max_air_steps)
        p_air_limit = self.cfg.w_air_limit * (exceso_der + exceso_izq)

        torso_x = float(self.unwrapped.data.xpos[self.id_torso][0])
        pie_der_x = float(self.unwrapped.data.geom_xpos[self.id_pie_der][0])
        pie_izq_x = float(self.unwrapped.data.geom_xpos[self.id_pie_izq][0])

        paso_adelante_der = (pie_der_x - torso_x) >= self.cfg.min_foot_lead
        paso_adelante_izq = (pie_izq_x - torso_x) >= self.cfg.min_foot_lead

        nuevo_der = contacto_der and not self.prev_contacto_der
        nuevo_izq = contacto_izq and not self.prev_contacto_izq

        if nuevo_der and not nuevo_izq:
            valido = swing_valido_der and paso_adelante_der
            r_alt_step = self.cfg.w_alt_step if (valido and self.ultimo_pie_apoyo == "izq") else 0.0
            if valido:
                self.ultimo_pie_apoyo = "der"
        elif nuevo_izq and not nuevo_der:
            valido = swing_valido_izq and paso_adelante_izq
            r_alt_step = self.cfg.w_alt_step if (valido and self.ultimo_pie_apoyo == "der") else 0.0
            if valido:
                self.ultimo_pie_apoyo = "izq"
        else:
            r_alt_step = 0.0

        self.prev_contacto_der = contacto_der
        self.prev_contacto_izq = contacto_izq

        # 4. Recompensa total final
        custom_reward = r_vel + r_alive + r_alt_step - p_angle - p_height - p_ctrl - p_smooth - p_double_air - p_air_limit

        # 5. Guardar el desglose en `info` para diagnóstico y análisis posterior
        info["reward_terms"] = {
            "r_vel": r_vel,
            "r_alive": r_alive,
            "r_alt_step": r_alt_step,
            "p_angle": -p_angle,
            "p_height": -p_height,
            "p_ctrl": -p_ctrl,
            "p_smooth": -p_smooth,
            "p_double_air": -p_double_air,
            "p_air_limit": -p_air_limit,
            "vx_raw": vx,
        }

        return obs, custom_reward, terminated, truncated, info