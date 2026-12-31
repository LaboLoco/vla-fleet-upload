#!/bin/bash
# Fine-tune a block's base policy for one arm and evaluate from starts 20-49. Array index = block. Arg: none | demos | random_all | random_drop | uncertainty | outcome | ours | ours_whole | event_takeover
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00-03:00:00
#SBATCH --job-name=net27-ntft
#SBATCH --output=/path/to/net27/logs/%x-%A_%a.out
set -euo pipefail
source /path/to/net27/nt/code/common.sh
ARM=$1; B=$SLURM_ARRAY_TASK_ID; W=$SLURM_TMPDIR/run; STEPS=${STEPS:-3000}; NNEW=${NNEW:-30}; NOLD=${NOLD:-15}; BN=${BN:-10}; BO=${BO:-5}
case $ARM in
  none|demos) cp -rL /path/to/net27/data_comp/ref $SLURM_TMPDIR/ds
    if [ $ARM = none ]; then EPS=$(sp $B "b['base']"); else EPS=$(sp $B "sorted(b['base']+b['demos'])"); fi;;
  random_all|random_drop|uncertainty|outcome|ours|ours_whole|event_takeover) tar xf $NT/ds/b$B.tar -C $SLURM_TMPDIR; mv $SLURM_TMPDIR/merged $SLURM_TMPDIR/ds
    EPS=$(python -c "import json;print(str(json.load(open('$NT/deliver/b${B}_arms.json'))['$ARM']).replace(' ',''))");;
  *) echo "unknown arm"; exit 1;;
esac
lerobot-train --policy.path=$NT/ckpt/b$B$TAG --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero --dataset.root=$SLURM_TMPDIR/ds --dataset.episodes="$EPS" --rename_map="$RM" \
  --batch_size=32 --steps=$STEPS --save_freq=$STEPS --log_freq=500 --num_workers=6 --seed=$(sp $B "b['seed']") \
  --trackio.enable=false --output_dir=$W --job_name=nt_b${B}_$ARM
P=$W/checkpoints/last/pretrained_model
python -c "import json;f=json.load(open('$P/config.json'))['input_features'];assert f['observation.state']['shape']==[8] and 'observation.images.camera3' not in f,f"
OUT=$NT/results/b${B}_$ARM$TAG; rm -rf $OUT; mkdir -p $OUT
for G in new old; do for S in libero_object libero_spatial; do
  if [ $G = new ]; then N=$NNEW; BS=$BN; else N=$NOLD; BS=$BO; fi
  INIT_OFFSET=20 python $CODE/nt_eval.py --policy.path=$P --policy.device=cuda --env.type=libero --env.task=$S \
    --env.task_ids="$(sp $B "b['${G}_ids']['$S']")" --env.observation_height=256 --env.observation_width=256 --rename_map="$RM" \
    --eval.n_episodes=$N --eval.batch_size=$BS --env.max_parallel_tasks=1 --seed=5000 --output_dir=$SLURM_TMPDIR/ev_${G}_$S
  cp $SLURM_TMPDIR/ev_${G}_$S/eval_info.json $OUT/${G}_$S.json
done; done
echo "=== NTFT DONE b${B}_$ARM ==="
