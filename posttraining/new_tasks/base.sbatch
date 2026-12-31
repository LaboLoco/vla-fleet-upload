#!/bin/bash
# Base policy of one block: smolvla_base trained on 12 demonstrations of each old task. Array index = block.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00-02:30:00
#SBATCH --job-name=net27-ntbase
#SBATCH --output=/path/to/net27/logs/%x-%A_%a.out
set -euo pipefail
source /path/to/net27/nt/code/common.sh
B=$SLURM_ARRAY_TASK_ID; W=$SLURM_TMPDIR/run; STEPS=${STEPS:-10000}
cp -rL /path/to/net27/data_comp/ref $SLURM_TMPDIR/ds
lerobot-train --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero --dataset.root=$SLURM_TMPDIR/ds --dataset.episodes="$(sp $B "b['base']")" --rename_map="$RM" \
  --batch_size=32 --steps=$STEPS --save_freq=$STEPS --log_freq=500 --num_workers=6 --seed=$(sp $B "b['seed']") \
  --trackio.enable=false --output_dir=$W --job_name=ntbase_b$B
P=$W/checkpoints/last/pretrained_model
python /path/to/net27/code/fix_ckpt.py $P
D=$NT/ckpt/b$B$TAG; rm -rf $D; mkdir -p $NT/ckpt; cp -rL $P $D
echo "=== NTBASE DONE $B ==="
