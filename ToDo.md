# Hoja de Ruta Experimental y Criterios de Validación (`ToDo.md`)

Este documento define el orden de ejecución de los experimentos, las métricas que deben registrarse en cada etapa y las **condiciones mínimas** requeridas antes de avanzar a la siguiente fase.

## Fase 1: Especialistas desde Cero (`Walker2d-v5`)
Objetivo: Obtener las líneas base de aprendizaje desde cero en ambos dominios bajo `custom_v6`.

- [ ] **1.1 — Especialista Rampas (PPO):**
  ```bash
  python train.py --algo ppo --task ramps --modo custom_v6
  ```
- [ ] **1.2 — Especialista Empujones (PPO):**
  ```bash
  python train.py --algo ppo --task forces --modo custom_v6
  ```
- [ ] **1.3 — Comparación de Algoritmos (SAC):**
  ```bash
  python train.py --algo sac --task ramps --modo custom_v6
  python train.py --algo sac --task forces --modo custom_v6
  ```
- [ ] **1.4 — Evaluación cuantitativa (10 episodios por condición):**
  ```bash
  # Rampas (PPO)
  python eval.py --algo ppo --task ramps --modo custom_v6 --slope 4 --episodes 10 --no-video
  python eval.py --algo ppo --task ramps --modo custom_v6 --slope 8 --episodes 10 --no-video
  python eval.py --algo ppo --task ramps --modo custom_v6 --slope 12 --episodes 10 --no-video

  # Fuerzas (PPO)
  python eval.py --algo ppo --task forces --modo custom_v6 --slope 0 --push 30 --episodes 10 --no-video
  python eval.py --algo ppo --task forces --modo custom_v6 --slope 0 --push 45 --episodes 10 --no-video
  python eval.py --algo ppo --task forces --modo custom_v6 --slope 0 --push 60 --episodes 10 --no-video
  ```
- [ ] **1.5 — Registro de métricas:** Anotar desde TensorBoard los pasos de desbloqueo (`curriculum/unlock_step_lvl_1`, `lvl_2`, `lvl_3`) y los promedios de `eval.py` (pasos, distancia en m, recompensa cruda). Guardar un video representativo de cada nivel para cada algoritmo (usa flags --episodes 3)

---

## Fase 2: Transferencia Cruzada (`--pretrained`)
Objetivo: Evaluar si el conocimiento motor adquirido en un dominio acelera el desbloqueo de niveles en el dominio opuesto.

- [ ] **2.1 — Transferencia `Forces -> Ramps` (PPO):**
  ```bash
  python train.py --algo ppo --task ramps --modo custom_v6 --pretrained outputs/models/ppo_walker2d_forces_custom_v6_s42
  ```
- [ ] **2.2 — Transferencia `Ramps -> Forces` (PPO):**
  ```bash
  python train.py --algo ppo --task forces --modo custom_v6 --pretrained outputs/models/ppo_walker2d_ramps_custom_v6_s42
  ```
- [ ] **2.3 — Evaluación comparativa (Zero-Shot vs. Transferencia `--xfer` vs. Combinado):**
  ```bash
  # Zero-shot (sin reentrenar en el dominio opuesto)
  python eval.py --algo ppo --task forces --modo custom_v6 --slope 8 --push 0 --episodes 10 --no-video
  python eval.py --algo ppo --task ramps --modo custom_v6 --slope 0 --push 45 --episodes 10 --no-video

  # Post-transferencia (--xfer)
  python eval.py --algo ppo --task ramps --xfer --modo custom_v6 --slope 8 --push 0 --episodes 10 --no-video
  python eval.py --algo ppo --task forces --xfer --modo custom_v6 --slope 0 --push 45 --episodes 10 --no-video

  ```
- [ ] **2.4 — Tabla comparativa de eficiencia muestral:** Comparar `unlock_steps` de `Desde Cero` vs. `Transferencia (--xfer)` para determinar si existe transferencia positiva o interferencia negativa.

**Condiciones para avanzar a Fase 3:**
1. La carga de `_vecnorm.pkl` en `--pretrained` mantiene estable el entrenamiento (sin colapso inicial de recompensa por desajuste de escala).
2. Se cuenta con la tabla completa de `unlock_steps` y métricas de evaluación (`Desde cero` vs. `Zero-shot` vs. `--xfer`).

---

## Fase 3: Escalamiento a 3D (`Humanoid-v5`)
Objetivo: Validar que la arquitectura modular soporta una morfología 3D de alta dimensionalidad (`348` obs, `17` actuadores).

- [x] **3.1 — Autodetección 3D implementada en el código base:**
  - `wrappers/terrain_wrapper.py`: `asegurar_xml_terreno("Humanoid-v5")` clona `humanoid.xml` $\to$ `assets/humanoid_terrain.xml`, ajusta `healthy_z_rel_range=(1.0, 2.0)` y lee coordenadas mundiales con `data.xpos[torso_id]`.
  - `wrappers/reward_wrapper.py`: `BipedRewardWrapper` ajusta automáticamente `z_ref = 1.35`, activa penalización por deriva lateral (`w_lateral = 0.5`), resuelve *geoms* 3D (`right_foot` / `left_foot`) y mide inclinación 3D mediante `data.xmat`.
  - `config.py` y `train.py`: Al detectar `--env Humanoid-v5`, asigna automáticamente `net_arch = [256, 256]` y presupuesto de `5_000_000` pasos en PPO (`1_000_000` en SAC), sobrescribible con `--timesteps`.

- [ ] **3.2 — Validación base en plano (`Humanoid-v5`):**
  ```bash
  python train.py --algo sac --env Humanoid-v5 --task flat --modo custom_v6
  python train.py --algo ppo --env Humanoid-v5 --task flat --modo custom_v6
  ```

- [ ] **3.3 — Currículo en `Humanoid-v5` (`ramps` y `forces` en SAC y PPO):**
  ```bash
  # Prioridad 1: Rampas en 3D (comparación directa de eficiencia muestral SAC vs. PPO)
  python train.py --algo sac --env Humanoid-v5 --task ramps --modo custom_v6
  python train.py --algo ppo --env Humanoid-v5 --task ramps --modo custom_v6

  # Prioridad 2: Empujones externos en 3D
  python train.py --algo sac --env Humanoid-v5 --task forces --modo custom_v6
  python train.py --algo ppo --env Humanoid-v5 --task forces --modo custom_v6
  ```

- [ ] **3.4 — Evaluación cuantitativa y grabación de evidencia (`eval.py`):**
  ```bash
  # Métricas deterministas (10 episodios)
  python eval.py --algo sac --env Humanoid-v5 --task ramps --modo custom_v6 --slope 4 --episodes 10 --no-video
  python eval.py --algo sac --env Humanoid-v5 --task ramps --modo custom_v6 --slope 8 --episodes 10 --no-video
  python eval.py --algo ppo --env Humanoid-v5 --task ramps --modo custom_v6 --slope 4 --episodes 10 --no-video
  python eval.py --algo ppo --env Humanoid-v5 --task ramps --modo custom_v6 --slope 8 --episodes 10 --no-video

  # Grabación de clips .mp4 para presentación (2 episodios)
  python eval.py --algo sac --env Humanoid-v5 --task ramps --modo custom_v6 --slope 8 --episodes 2
  python eval.py --algo ppo --env Humanoid-v5 --task ramps --modo custom_v6 --slope 8 --episodes 2
  ```

**Condiciones para dar por cerrada la Fase 3:**
1. `assets/humanoid_terrain.xml` se genera automáticamente y `Humanoid-v5` logra locomoción bípeda estable en plano (`> 500` pasos promedio sin caída lateral).
2. Al menos uno de los algoritmos (`SAC` o `PPO`) desbloquea el **Nivel 1** ($\pm 4^\circ$ o $15\text{–}30\text{ N}$) en `Humanoid-v5` y queda evidencia visual en `.mp4`.

---

## Fase 4: Consolidación de Resultados para Presentación
- [ ] Exportar curvas de TensorBoard (`curriculum/level`, `rollout/ep_rew_mean`, `reward_terms/*`).
- [ ] Completar tablas de métricas (Diapositivas 7 y 8).
- [ ] Seleccionar 2–3 clips `.mp4` cortos (subida/bajada en $\pm 12^\circ$, recuperación de empujón con torso en rojo y prueba en `Humanoid-v5`).