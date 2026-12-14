import math
import os
import xml.etree.ElementTree as ET
import gymnasium as gym
import mujoco
import numpy as np


DEFAULT_TERRAIN_XML = os.path.join("assets", "walker2d_terrain.xml")


def asegurar_xml_terreno(
    env_id: str = "Walker2d-v5",
    ruta_salida: str | None = None,
    num_rampas: int = 24,
    largo_inicio: float = 4.0,
    largo_rampa: float = 3.5,
    ancho_pista: float = 4.0,
    grosor_losa: float = 0.5,
) -> str:
    """
    Genera `assets/<env>_terrain.xml` a partir del XML nativo de Gymnasium,
    reemplazando el plano infinito por una secuencia de tramos rectos con colisión activa.
    """
    es_humanoid = "humanoid" in env_id.lower()
    xml_nombre = "humanoid.xml" if es_humanoid else "walker2d.xml"
    if ruta_salida is None:
        slug = "humanoid" if es_humanoid else "walker2d"
        ruta_salida = os.path.join("assets", f"{slug}_terrain.xml")

    if os.path.exists(ruta_salida):
        return os.path.abspath(ruta_salida)

    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    xml_base = os.path.join(
        os.path.dirname(gym.__file__), "envs", "mujoco", "assets", xml_nombre
    )

    tree = ET.parse(xml_base)
    root = tree.getroot()
    worldbody = root.find("worldbody")

    for geom in list(worldbody.findall("geom")):
        if geom.get("name") == "floor":
            worldbody.remove(geom)

    hz = grosor_losa / 2.0
    hy = ancho_pista / 2.0

    # Segmento 0: plataforma inicial plana donde aparece el agente (x in [-1.0, 3.0])
    seg0 = ET.Element(
        "geom",
        {
            "name": "ramp_seg_0",
            "type": "box",
            "size": f"{largo_inicio / 2.0:.4f} {hy:.4f} {hz:.4f}",
            "pos": f"{(largo_inicio / 2.0) - 1.0:.4f} 0.0 {-hz:.4f}",
            "quat": "1 0 0 0",
            "contype": "0",
            "conaffinity": "1",
            "condim": "3",
            "friction": ".7 .1 .1",
            "rgba": "0.75 0.82 0.78 1",
        },
    )
    worldbody.insert(0, seg0)

    # Segmentos 1..N: tramos rectos cuya inclinación se actualiza por episodio
    x_actual = largo_inicio - 1.0
    for i in range(1, num_rampas + 1):
        seg = ET.Element(
            "geom",
            {
                "name": f"ramp_seg_{i}",
                "type": "box",
                "size": f"{largo_rampa / 2.0:.4f} {hy:.4f} {hz:.4f}",
                "pos": f"{x_actual + largo_rampa / 2.0:.4f} 0.0 {-hz:.4f}",
                "quat": "1 0 0 0",
                "contype": "0",
                "conaffinity": "1",
                "condim": "3",
                "friction": ".7 .1 .1",
                "rgba": "0.75 0.82 0.78 1",
            },
        )
        worldbody.insert(i, seg)
        x_actual += largo_rampa

    ET.indent(tree, space="  ")
    tree.write(ruta_salida, encoding="utf-8", xml_declaration=True)
    return os.path.abspath(ruta_salida)


class TerrainPerturbationWrapper(gym.Wrapper):
    """
    Controla de forma independiente:
      1. Pista modular de tramos rectos con pendientes variables (`max_slope_deg`).
      2. Empujones horizontales aleatorios sobre el torso (`min_push_force`..`max_push_force`).
      3. Altura relativa al suelo (`torso_z_rel`) para evaluar caídas sobre rampas.
    """

    def __init__(
        self,
        env: gym.Env,
        max_slope_deg: float = 0.0,
        flat_prob: float = 0.30,
        min_push_force: float = 0.0,
        max_push_force: float = 0.0,
        push_duration_steps: int = 12,
        push_interval_range: tuple[int, int] = (180, 320),
        healthy_z_rel_range: tuple[float, float] | None = None,
    ):
        super().__init__(env)
        env_id = env.spec.id if env.spec is not None else ""
        es_humanoid = "humanoid" in env_id.lower()

        if healthy_z_rel_range is None:
            healthy_z_rel_range = (1.0, 2.0) if es_humanoid else (0.8, 2.0)
        self.healthy_z_min, self.healthy_z_max = healthy_z_rel_range
        self.max_slope_deg = float(max_slope_deg)
        self.flat_prob = float(flat_prob)
        self.min_push_force = float(min_push_force)
        self.max_push_force = float(max_push_force)
        self.push_duration_steps = int(push_duration_steps)
        self.push_interval_min, self.push_interval_max = push_interval_range

        model = self.unwrapped.model
        self.torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.torso_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso_geom")
        self.torso_rgba_orig = (
            model.geom_rgba[self.torso_geom_id].copy() if self.torso_geom_id != -1 else None
        )

        self.segment_ids: list[int] = []
        idx = 0
        while True:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"ramp_seg_{idx}")
            if geom_id == -1:
                break
            self.segment_ids.append(geom_id)
            idx += 1

        if not self.segment_ids:
            raise RuntimeError(
                "No se encontraron 'ramp_seg_i' en el modelo. Usa `asegurar_xml_terreno()`."
            )

        self.tramos: list[tuple[float, float, float, float, float]] = []
        self.steps_until_push = 0
        self.push_steps_remaining = 0
        self.active_push_fx = 0.0

    def set_curriculum(
        self,
        max_slope_deg: float | None = None,
        flat_prob: float | None = None,
        min_push_force: float | None = None,
        max_push_force: float | None = None,
    ) -> None:
        """Actualiza dificultad de rampas y/o fuerzas (invocado vía `env_method`)."""
        if max_slope_deg is not None:
            self.max_slope_deg = float(max_slope_deg)
        if flat_prob is not None:
            self.flat_prob = float(flat_prob)
        if min_push_force is not None:
            self.min_push_force = float(min_push_force)
        if max_push_force is not None:
            self.max_push_force = float(max_push_force)

    def _construir_pista(self) -> None:
        model = self.unwrapped.model
        self.tramos.clear()

        x_cursor = -1.0
        z_cursor = 0.0

        # Un único ángulo constante para toda la rampa del episodio
        if self.max_slope_deg <= 0.0 or self.np_random.random() < self.flat_prob:
            angulo_episodio = 0.0
        else:
            angulo_episodio = float(
                self.np_random.uniform(-self.max_slope_deg, self.max_slope_deg)
            )

        for idx, geom_id in enumerate(self.segment_ids):
            largo = float(model.geom_size[geom_id][0]) * 2.0
            hz = float(model.geom_size[geom_id][2])

            # Segmento 0 plano para que el spawn en x=0 sea siempre estable;
            # segmentos 1..N colineales con la misma inclinación constante
            angulo_deg = 0.0 if idx == 0 else angulo_episodio

            theta = math.radians(angulo_deg)
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)

            x_fin = x_cursor + largo * cos_t
            z_fin = z_cursor + largo * sin_t

            x_top_mid = x_cursor + 0.5 * largo * cos_t
            z_top_mid = z_cursor + 0.5 * largo * sin_t

            model.geom_pos[geom_id] = [
                x_top_mid + hz * sin_t,
                0.0,
                z_top_mid - hz * cos_t,
            ]
            model.geom_quat[geom_id] = [
                math.cos(theta / 2.0),
                0.0,
                -math.sin(theta / 2.0),
                0.0,
            ]

            if angulo_deg > 0.25:
                intensidad = min(1.0, abs(angulo_deg) / 12.0)
                model.geom_rgba[geom_id] = [
                    0.85,
                    0.72 - 0.25 * intensidad,
                    0.55 - 0.25 * intensidad,
                    1.0,
                ]
            elif angulo_deg < -0.25:
                intensidad = min(1.0, abs(angulo_deg) / 12.0)
                model.geom_rgba[geom_id] = [
                    0.55 - 0.20 * intensidad,
                    0.72 - 0.15 * intensidad,
                    0.88,
                    1.0,
                ]
            else:
                model.geom_rgba[geom_id] = [0.75, 0.82, 0.78, 1.0]

            self.tramos.append((x_cursor, x_fin, z_cursor, math.tan(theta), angulo_deg))
            x_cursor = x_fin
            z_cursor = z_fin

        mujoco.mj_forward(model, self.unwrapped.data)

    def _consultar_suelo(self, x: float) -> tuple[float, float]:
        for x_ini, x_fin, z_ini, tan_t, angulo_deg in self.tramos:
            if x_ini <= x <= x_fin:
                return z_ini + (x - x_ini) * tan_t, angulo_deg

        if x < self.tramos[0][0]:
            return 0.0, 0.0
        _, x_fin, z_ini, tan_t, angulo_deg = self.tramos[-1]
        return z_ini + (x - x_fin) * tan_t, angulo_deg

    def _limpiar_fuerza(self) -> None:
        self.unwrapped.data.xfrc_applied[self.torso_id] = 0.0
        self.active_push_fx = 0.0
        self.push_steps_remaining = 0
        if self.torso_geom_id != -1 and self.torso_rgba_orig is not None:
            self.unwrapped.model.geom_rgba[self.torso_geom_id] = self.torso_rgba_orig

    def _actualizar_perturbacion(self) -> None:
        if self.max_push_force <= 0.0:
            if self.active_push_fx != 0.0:
                self._limpiar_fuerza()
            return

        if self.push_steps_remaining > 0:
            self.unwrapped.data.xfrc_applied[self.torso_id] = [
                self.active_push_fx, 0.0, 0.0, 0.0, 0.0, 0.0
            ]
            self.push_steps_remaining -= 1
            if self.push_steps_remaining == 0:
                self._limpiar_fuerza()
                self.steps_until_push = int(
                    self.np_random.integers(self.push_interval_min, self.push_interval_max + 1)
                )
            return

        self.steps_until_push -= 1
        if self.steps_until_push <= 0:
            magnitud = float(self.np_random.uniform(self.min_push_force, self.max_push_force))
            signo = -1.0 if self.np_random.random() < 0.5 else 1.0
            self.active_push_fx = signo * magnitud
            self.push_steps_remaining = self.push_duration_steps
            self.unwrapped.data.xfrc_applied[self.torso_id] = [
                self.active_push_fx, 0.0, 0.0, 0.0, 0.0, 0.0
            ]
            if self.torso_geom_id != -1:
                self.unwrapped.model.geom_rgba[self.torso_geom_id] = [0.95, 0.25, 0.25, 1.0]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._limpiar_fuerza()
        self._construir_pista()
        self.steps_until_push = int(
            self.np_random.integers(self.push_interval_min, self.push_interval_max + 1)
        )

        torso_x = float(self.unwrapped.data.xpos[self.torso_id][0])
        ground_z, slope_deg = self._consultar_suelo(torso_x)
        info["ground_z"] = ground_z
        info["slope_deg"] = slope_deg
        info["push_force"] = 0.0
        return obs, info

    def step(self, action: np.ndarray):
        self._actualizar_perturbacion()
        obs, reward, terminated, truncated, info = self.env.step(action)

        torso_pos = self.unwrapped.data.xpos[self.torso_id]
        torso_x = float(torso_pos[0])
        torso_z = float(torso_pos[2])
        ground_z, slope_deg = self._consultar_suelo(torso_x)
        torso_z_rel = torso_z - ground_z

        if not (self.healthy_z_min < torso_z_rel < self.healthy_z_max):
            terminated = True

        info["ground_z"] = ground_z
        info["slope_deg"] = slope_deg
        info["torso_z_rel"] = torso_z_rel
        info["push_force"] = self.active_push_fx
        return obs, reward, terminated, truncated, info