import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from config import CurriculumConfig


class RewardTermsCallback(BaseCallback):
    """Registra en TensorBoard el promedio de cada término de recompensa por rollout."""

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if infos and "reward_terms" in infos[0]:
            for k in infos[0]["reward_terms"].keys():
                valores = [info["reward_terms"][k] for info in infos if "reward_terms" in info]
                if valores:
                    self.logger.record_mean(f"reward_terms/{k}", float(np.mean(valores)))
        return True

class CurriculumCallback(BaseCallback):
    """
    Avanza el nivel de dificultad cuando el agente alcanza el umbral de recompensa
    cruda (`ep_info_buffer`) tras completar al menos `window_size` episodios en el nivel activo.
    """

    def __init__(
        self,
        cfg: CurriculumConfig,
        task: str = "ramps",
        log_freq: int = 2048,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.cfg = cfg
        self.task = task
        self.log_freq = log_freq
        self.current_level = 0
        self.max_level = len(cfg.reward_thresholds)
        self.episodes_in_level = 0
        self.unlock_steps: dict[int, int] = {0: 0}

    def _parametros_nivel(self, level: int) -> dict[str, float]:
        if self.task == "ramps":
            return {
                "max_slope_deg": self.cfg.slope_levels[level],
                "flat_prob": self.cfg.flat_probs[level],
                "min_push_force": 0.0,
                "max_push_force": 0.0,
            }
        if self.task == "forces":
            return {
                "max_slope_deg": 0.0,
                "flat_prob": 1.0,
                "min_push_force": self.cfg.push_min_levels[level],
                "max_push_force": self.cfg.push_max_levels[level],
            }
        return {
            "max_slope_deg": 0.0,
            "flat_prob": 1.0,
            "min_push_force": 0.0,
            "max_push_force": 0.0,
        }

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_curriculum", **self._parametros_nivel(0))

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        if dones is not None:
            self.episodes_in_level += int(np.sum(dones))

        mean_reward = 0.0
        ep_buffer = self.model.ep_info_buffer
        if ep_buffer and len(ep_buffer) >= self.cfg.window_size:
            ultimos = list(ep_buffer)[-self.cfg.window_size :]
            mean_reward = float(np.mean([ep["r"] for ep in ultimos]))

            if (
                self.task != "flat"
                and self.current_level < self.max_level
                and self.episodes_in_level >= self.cfg.window_size
            ):
                umbral = self.cfg.reward_thresholds[self.current_level]
                if mean_reward >= umbral:
                    self.current_level += 1
                    self.episodes_in_level = 0
                    self.unlock_steps[self.current_level] = self.num_timesteps
                    params = self._parametros_nivel(self.current_level)
                    self.training_env.env_method("set_curriculum", **params)

                    self.logger.record(
                        f"curriculum/unlock_step_lvl_{self.current_level}",
                        float(self.num_timesteps),
                    )
                    if self.verbose:
                        print(
                            f"\n>>> [CURRICULUM {self.task.upper()}] Nivel {self.current_level}/"
                            f"{self.max_level} desbloqueado en paso {self.num_timesteps:,} "
                            f"(Recompensa media: {mean_reward:.1f} >= {umbral:.1f}) | {params}\n"
                        )

        if self.n_calls == 1 or self.n_calls % self.log_freq == 0:
            params = self._parametros_nivel(self.current_level)
            self.logger.record("curriculum/level", float(self.current_level))
            self.logger.record("curriculum/mean_ep_reward", mean_reward)
            self.logger.record("curriculum/max_slope_deg", params["max_slope_deg"])
            self.logger.record("curriculum/max_push_force", params["max_push_force"])

        return True