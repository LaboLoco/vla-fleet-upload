#!/bin/bash
# Record a block's base policy from starts 0-19 of every task of one suite. Array index = block.
# Args: suite, switch step (80 = the expert takes over then; none = no expert)
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00-03:00:00
#SBATCH --job-name=net27-ntrec
#SBATCH --output=/path/to/net27/logs/%x-%A_%a.out
set -euo pipefail
source /path/to/net27/nt/code/common.sh
S=$1; SW=$2; B=$SLURM_ARRAY_TASK_ID; N=${N:-20}; BS=${BS:-10}; NAME=b${B}_${S}_$SW$TAG; OUT=$SLURM_TMPDIR/$NAME
X=""; if [ $SW != none ]; then X="--expert_path=$(ls -d /path/to/net27/hf/hub/models--lerobot--smolvla_libero/snapshots/*) --switch_at=$SW"; fi
mkdir -p $NT/rec
python $CODE/nt_collect.py $X --log_path=$SLURM_TMPDIR/$NAME.log.json --policy.path=$NT/ckpt/b$B$TAG --policy.device=cuda \
  --env.type=libero --env.task=$S ${TASKS:+--env.task_ids=$TASKS} --env.observation_height=256 --env.observation_width=256 --rename_map="$RM" \
  --eval.n_episodes=$N --eval.batch_size=$BS --eval.recording=true --env.max_parallel_tasks=1 --seed=7000 --output_dir=$OUT
rm -rf $OUT/videos
tar cf $NT/rec/$NAME.tar.tmp -C $SLURM_TMPDIR $NAME $NAME.log.json && mv $NT/rec/$NAME.tar.tmp $NT/rec/$NAME.tar
python -c "import json;print('success',json.load(open('$OUT/eval_info.json'))['overall']['pc_success'])"
echo "=== NTREC DONE $NAME ==="
