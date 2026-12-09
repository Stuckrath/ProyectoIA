import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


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