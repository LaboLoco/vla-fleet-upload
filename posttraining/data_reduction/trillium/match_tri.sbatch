#!/bin/bash
# Matched-resolution check on Trillium: train SmolVLA on half-resolution video (as h4 in Fig. 2a) and evaluate each model twice,
# on full-resolution test images (as in Fig. 2a) and on test images degraded the same way (eval_degrade.py). Array index = seed.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gpus-per-node=1
#SBATCH --time=0-06:00:00
#SBATCH --job-name=net27-match
#SBATCH --output=/path/to/net27/logs/%x-%A_%a.out
set -euo pipefail
module load StdEnv/2023 gcc python/3.12 cuda/12.6 opencv mujoco/3.3.0 ffmpeg/7.1.1 arrow/25.0.0
source /path/to/net27/venv/bin/activate
export HF_HOME=/path/to/net27/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export LIBERO_CONFIG_PATH=$SLURM_TMPDIR/libero_cfg; mkdir -p $LIBERO_CONFIG_PATH
python - <<'P'
import os, yaml
d = os.environ["LIBERO_CONFIG_PATH"]; import libero, pathlib
root = pathlib.Path(libero.__file__).parent / "libero"
yaml.safe_dump(dict(benchmark_root=str(root), bddl_files=str(root / "bddl_files"), init_states=str(root / "init_files"),
                    datasets=str(root.parent / "datasets"), assets="/path/to/net27/libero_assets"), open(f"{d}/config.yaml", "w"))
P
C=/path/to/net27/code; S=$SLURM_ARRAY_TASK_ID
get() { python -c "import json;r=json.load(open('$C/comp_runs_h4.json'))[$S];print(str(r['$1']).replace(' ',''))"; }
NAME=$(get name); EPS=$(get episodes); STEPS=${STEPS:-10000}; NEV=${NEV:-20}
RM='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
NJ=12 python $C/make_h4_tri.py $SLURM_TMPDIR/ds
W=$SLURM_TMPDIR/run
lerobot-train --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero --dataset.root=$SLURM_TMPDIR/ds --dataset.episodes="$EPS" --rename_map="$RM" \
  --batch_size=32 --steps=$STEPS --save_freq=$STEPS --log_freq=500 --num_workers=6 --seed=$S \
  --trackio.enable=false --output_dir=$W --job_name=$NAME
python $C/fix_ckpt.py $W/checkpoints/last/pretrained_model
P=$W/checkpoints/last/pretrained_model; mkdir -p /path/to/net27/results/comp
for D in full half; do
  DEGRADE=$D python $C/eval_degrade.py --policy.path=$P --policy.device=cuda \
    --env.type=libero --env.task=libero_object,libero_spatial --env.observation_height=256 --env.observation_width=256 \
    --rename_map="$RM" --eval.n_episodes=$NEV --eval.batch_size=10 --env.max_parallel_tasks=1 --seed=5000 --output_dir=$SLURM_TMPDIR/eval_$D
  cp $SLURM_TMPDIR/eval_$D/eval_info.json /path/to/net27/results/comp/${NAME}_tri_test$D.json
done
echo "=== MATCH DONE $NAME ==="
