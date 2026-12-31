#!/bin/bash
# Fleet day of a block, what each strategy delivers, and the training set with all delivered episodes. Array index = block.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00-02:00:00
#SBATCH --job-name=net27-ntdel
#SBATCH --output=/path/to/net27/logs/%x-%A_%a.out
set -euo pipefail
source /path/to/net27/nt/code/common.sh
B=$SLURM_ARRAY_TASK_ID; R=$SLURM_TMPDIR/rec; W=$SLURM_TMPDIR/work; mkdir -p $R $W $NT/deliver $NT/ds
for S in libero_object libero_spatial; do for w in none 80; do tar xf $NT/rec/b${B}_${S}_$w.tar -C $R; done; done
python $CODE/nt_deliver.py $B $R $NT/ckpt/b$B $W/b$B.json
cp $W/b$B.json $NT/deliver/b$B.json
python $CODE/nt_build.py $W/b$B.json $R $W
tar cf $NT/ds/b$B.tar.tmp -C $W merged && mv $NT/ds/b$B.tar.tmp $NT/ds/b$B.tar
cp $W/arms.json $NT/deliver/b${B}_arms.json
echo "=== NTDEL DONE b$B ==="
