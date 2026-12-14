# Control y Locomoción Autónoma de Agentes Bípedos

Proyecto de Aprendizaje por Refuerzo continuo utilizando **Gymnasium**, **MuJoCo** y **Stable-Baselines3** (prototipado en `Walker2d-v5` con arquitectura modular escalable a `Humanoid-v5`).

## 1. Instalación y Configuración

1. **Clonar el repositorio y entrar al directorio:**
   ```bash
   git clone <URL_DEL_REPOSITORIO>
   cd ProyectoIA
   ```

2. **Crear y activar el entorno virtual (Python 3.10 – 3.12):**

   * **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Nota: Si ejecutas en WSL o en un servidor sin pantalla, configura `export MUJOCO_GL=egl` en tu terminal antes de correr los scripts).*

## 2. Ejecución del Modelo (entrenamiento)

El entrenamiento y la evaluación se ejecutan desde un único punto de entrada (`train.py`) configurable mediante argumentos de consola:

* **Entrenar especialista en Rampas (PPO):**
  ```bash
  python train.py --algo ppo --task ramps --modo custom_v6 --seed 42
  ```

* **Entrenar especialista en Empujones (PPO):**
  ```bash
  python train.py --algo ppo --task forces --modo custom_v6 --seed 42
  ```

* **Entrenar línea base en terreno plano:**
  ```bash
  python train.py --algo ppo --task flat --modo custom_v6 --seed 42
  ```

* **Transferencia cruzada (`--pretrained`):**
  Carga los pesos (`.zip`) y estadísticas de normalización (`_vecnorm.pkl`) de un especialista para entrenar en el currículo opuesto:
  ```bash
  # Fuerzas -> Rampas
  python train.py --algo ppo --task ramps --modo custom_v6 --seed 42 --pretrained outputs/models/ppo_walker2d_forces_custom_v6_s42

  # Rampas -> Fuerzas
  python train.py --algo ppo --task forces --modo custom_v6 --seed 42 --pretrained outputs/models/ppo_walker2d_ramps_custom_v6_s42
  ```

* **Comparar algoritmos (PPO vs. SAC):**
  ```bash
  python train.py --algo sac --task ramps --modo custom_v6 --seed 42
  python train.py --algo sac --task forces --modo custom_v6 --seed 42
  ```

### Argumentos de `train.py`

| Argumento | Descripción | Valor por defecto |
| :--- | :--- | :--- |
| `--algo` | Algoritmo de RL (`ppo` o `sac`). | `ppo` |
| `--task` | Currículo físico (`ramps`, `forces` o `flat`). | `flat` |
| `--modo` | Función de recompensa en `wrappers/reward_registry.py` (`default`, `custom_base`, `custom_v2`, `custom_v3`, `custom_v6`). | `custom_v3` |
| `--pretrained` | Ruta base (sin `.zip`) de un modelo previo para transferencia cruzada. | `None` |
| `--seed` | Semilla aleatoria para entornos y redes neuronales. | `42` |
| `--timesteps` | Pasos totales de entrenamiento (`2000000` en PPO, `600000` en SAC). | Según algoritmo |
| `--n-envs` | Entornos paralelos (`8` en PPO con `SubprocVecEnv`, `4` en SAC con `DummyVecEnv`). | Según algoritmo |
| `--env` | ID del entorno Gymnasium (`Walker2d-v5` o `Humanoid-v5`). | `Walker2d-v5` |
| `--no-video` | Desactiva la grabación de video `.mp4` al finalizar. | `False` |

---

## 3. Evaluación y Pruebas Cruzadas (`eval.py`)

`eval.py` permite medir de forma determinista el desempeño de cualquier modelo guardado bajo pendientes específicas (`--slope`), fuerzas de empujón (`--push`) o escenarios combinados, reportando pasos sobrevividos, distancia recorrida (m) y recompensa cruda.

* **Evaluar especialista en Rampas (sin video, 10 episodios):**
  ```bash
  python eval.py --algo ppo --task ramps --modo custom_v6 --seed 42 --slope 12 --episodes 10 --no-video
  ```

* **Evaluar especialista en Empujones (con grabación de video):**
  ```bash
  python eval.py --algo ppo --task forces --modo custom_v6 --seed 42 --slope 0 --push 55 --episodes 3
  ```

* **Evaluación cruzada *zero-shot* vs. modelo transferido (`--xfer`):**
  ```bash
  # Zero-shot: modelo de fuerzas evaluado directamente en rampas de ±8°
  python eval.py --algo ppo --task forces --modo custom_v6 --seed 42 --slope 8 --push 0 --episodes 10 --no-video

  # Post-transferencia: modelo transferido (forces -> ramps) evaluado en ±8°
  python eval.py --algo ppo --task ramps --xfer --modo custom_v6 --seed 42 --slope 8 --push 0 --episodes 10 --no-video
  ```

* **Prueba de estrés combinada (pendiente + empujones simultáneos):**
  ```bash
  python eval.py --algo ppo --task ramps --xfer --modo custom_v6 --seed 42 --slope 8 --push 45 --episodes 5
  ```

### Argumentos de `eval.py`

| Argumento | Descripción | Valor por defecto |
| :--- | :--- | :--- |
| `--algo` | Algoritmo del modelo (`ppo` o `sac`). | `ppo` |
| `--task` | Currículo de origen (`ramps`, `forces`, `flat` o `legacy`). | `ramps` |
| `--xfer` | Carga el modelo resultante de transferencia cruzada (`_xfer`). | `False` |
| `--modo` | Función de recompensa usada durante el entrenamiento. | `custom_v6` |
| `--seed` | Semilla con la que se guardó el modelo. | `42` |
| `--frame-stack` | Cuadros apilados (`4` para modelos con currículo, `1` para `legacy`). | `4` |
| `--slope` | Ángulo máximo de rampa en grados (`±slope`). | `8.0` |
| `--flat-prob` | Probabilidad de que un episodio sea completamente plano. | `0.25` |
| `--push` | Fuerza máxima de empujón horizontal en Newtons. | `0.0` |
| `--push-min` | Fuerza mínima de empujón en Newtons (`50%` de `--push` si se omite). | `None` |
| `--episodes` | Cantidad de episodios deterministas a evaluar. | `3` |
| `--no-video` | Desactiva la grabación de video `.mp4`. | `False` |

---

## 3. Visualización de Resultados

Todos los archivos generados se almacenan automáticamente en `outputs/`:

* **Modelos entrenados:** `outputs/models/` (`.zip` con pesos de la red y `.pkl` con estadísticas de `VecNormalize`).
* **Videos de evaluación:** `outputs/videos/` (`.mp4` grabados con seguimiento de cámara).
* **Curvas de entrenamiento:** Ejecuta TensorBoard en una terminal con el entorno virtual activo:
  ```bash
  tensorboard --logdir outputs/logs
  ```
