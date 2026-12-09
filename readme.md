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

**Entrenar el agente con PPO y grabar videos de evaluación:**
   ```bash
   python train_ppo.py
   ```
   Para cambiar la función de recompensa utilizada en el entrenamiento, edita la variable `MODO_ACTIVO` al final de `train_ppo.py` de acuerdo a las definidas en el REWARD_REGISTRY al inicio del archivo (como `"default"` o `"custom_base"`)

## 3. Visualización de Resultados

Todos los archivos generados se almacenan automáticamente en `outputs/`:

* **Modelos entrenados:** `outputs/models/` (`.zip` con pesos de la red y `.pkl` con estadísticas de `VecNormalize`).
* **Videos de evaluación:** `outputs/videos/` (`.mp4` grabados con seguimiento de cámara).
* **Curvas de entrenamiento:** Ejecuta TensorBoard en una terminal con el entorno virtual activo:
  ```bash
  tensorboard --logdir outputs/logs
  ```
