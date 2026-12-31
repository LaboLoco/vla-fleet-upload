#!/bin/bash
# Resolution downsampling (h4) runs again on Nibi, each evaluated twice: on full-resolution test images (as in Fig. 2a)
# and on test images degraded the same way as the training video (eval_degrade.py). Array index = run in comp_runs.json.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00-04:00:00
#SBATCH --job-name=net27-match
#SBATCH --output=/path/to/net27/logs/%x-%A_%a.out
set -euo pipefail
module load StdEnv/2023 gcc python/3.12 cuda/12.6 opencv mujoco/3.3.0 ffmpeg/7.1.1 arrow/25.0.0
source /path/to/net27/venv.sh
export HF_HOME=/path/to/net27/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
[[ "${CUDA_VISIBLE_DEVICES:-}" == MIG-* ]] && export CUDA_VISIBLE_DEVICES=0
STEPS=${STEPS:-10000}; NEV=${NEV:-20}; TAG=${TAG:-}
get() { python -c "import json;r=json.load(open('/path/to/net27/code/comp_runs.json'))[$SLURM_ARRAY_TASK_ID];print(str(r['$1']).replace(' ',''))"; }
export KEEP=$(python -c "import json;print(json.load(open('/path/to/net27/code/comp_runs.json'))[$SLURM_ARRAY_TASK_ID].get('keep',1))")
V=$(get v); S=$(get seed); NAME=$(get name)$TAG; EPS=$(get episodes)
RM='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
W=$SLURM_TMPDIR/run; rm -rf $W
# read videos from node-local disk; meta and data are links to the original dataset
cp -rL /path/to/net27/data_comp/$V $SLURM_TMPDIR/ds
if [ $KEEP -gt 1 ]; then train() { python /path/to/net27/code/train_keep.py "$@"; }; else train() { lerobot-train "$@"; }; fi
train --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero --dataset.root=$SLURM_TMPDIR/ds --dataset.episodes="$EPS" --rename_map="$RM" \
  --batch_size=32 --steps=$STEPS --save_freq=$STEPS --log_freq=500 --num_workers=6 --seed=$S \
  --trackio.enable=false --output_dir=$W --job_name=$NAME
python /path/to/net27/code/fix_ckpt.py $W/checkpoints/last/pretrained_model
P=$W/checkpoints/last/pretrained_model; mkdir -p /path/to/net27/results/comp
for D in full half; do
  DEGRADE=$D python /path/to/net27/code/eval_degrade.py --policy.path=$P --policy.device=cuda \
    --env.type=libero --env.task=libero_object,libero_spatial --env.observation_height=256 --env.observation_width=256 \
    --rename_map="$RM" --eval.n_episodes=$NEV --eval.batch_size=10 --env.max_parallel_tasks=1 --seed=5000 --output_dir=$SLURM_TMPDIR/eval_$D
  cp $SLURM_TMPDIR/eval_$D/eval_info.json /path/to/net27/results/comp/${NAME}_nibi_test$D.json
done
echo "=== MATCH DONE $NAME ==="
