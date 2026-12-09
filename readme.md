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

## 2. Ejecución del Modelo

El entrenamiento y la evaluación se ejecutan desde un único punto de entrada (`train.py`) configurable mediante argumentos de consola:

* **Ejecución por defecto (PPO + recompensa `custom_v3` + `seed=42`):**
  ```bash
  python train.py
  ```

* **Comparar algoritmos bajo las mismas condiciones (PPO vs. SAC):**
  ```bash
  python train.py --algo ppo --seed 100
  python train.py --algo sac --seed 100
  ```

* **Comparar contra la recompensa original de Gymnasium:**
  ```bash
  python train.py --algo ppo --modo default --seed 42
  ```

* **Escalar a `Humanoid-v5`:**
  ```bash
  python train.py --algo sac --env Humanoid-v5 --modo custom_v3 --timesteps 3000000
  ```

### Argumentos disponibles (`python train.py --help`)

| Argumento | Descripción | Valor por defecto |
| :--- | :--- | :--- |
| `--algo` | Algoritmo de RL (`ppo` o `sac`). | `ppo` |
| `--modo` | Función de recompensa definida en `wrappers/reward_registry.py` (`default`, `custom_base`, `custom_v2`, `custom_v3`). | `custom_v3` |
| `--seed` | Semilla aleatoria para los entornos y la red neuronal. | `42` |
| `--timesteps` | Número total de pasos de simulación para entrenar. | `1500000` |
| `--n-envs` | Cantidad de entornos paralelos en `SubprocVecEnv`. | `8` |
| `--env` | Entorno de Gymnasium (`Walker2d-v5` o `Humanoid-v5`). | `Walker2d-v5` |
| `--no-video` | Desactiva la grabación de video `.mp4` al terminar (útil en barridos de varias semillas). | `False` |

## 3. Visualización de Resultados

Todos los archivos generados se almacenan automáticamente en `outputs/`:

* **Modelos entrenados:** `outputs/models/` (`.zip` con pesos de la red y `.pkl` con estadísticas de `VecNormalize`).
* **Videos de evaluación:** `outputs/videos/` (`.mp4` grabados con seguimiento de cámara).
* **Curvas de entrenamiento:** Ejecuta TensorBoard en una terminal con el entorno virtual activo:
  ```bash
  tensorboard --logdir outputs/logs
  ```
