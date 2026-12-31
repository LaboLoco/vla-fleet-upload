# Shared setup for the new-task jobs (sourced).
module load StdEnv/2023 gcc python/3.12 cuda/12.6 opencv mujoco/3.3.0 ffmpeg/7.1.1 arrow/25.0.0
source /path/to/net27/venv.sh
export HF_HOME=/path/to/net27/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
[[ "${CUDA_VISIBLE_DEVICES:-}" == MIG-* ]] && export CUDA_VISIBLE_DEVICES=0
NT=/path/to/net27/nt; CODE=$NT/code; TAG=${TAG:-}
RM='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
sp() { python -c "import json;b=json.load(open('$NT/splits.json'))['$1'];print(str($2).replace(' ',''))"; }
