#!/bin/bash
# Only the training set of a block, from its saved delivery (deliver.sbatch does both). Array index = block.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00-00:40:00
#SBATCH --job-name=net27-ntbuild
#SBATCH --output=/path/to/net27/logs/%x-%A_%a.out
set -euo pipefail
source /path/to/net27/nt/code/common.sh
B=$SLURM_ARRAY_TASK_ID; R=$SLURM_TMPDIR/rec; W=$SLURM_TMPDIR/work; mkdir -p $R $W $NT/ds
for S in libero_object libero_spatial; do for w in none 80; do tar xf $NT/rec/b${B}_${S}_$w.tar -C $R; done; done
python $CODE/nt_build.py $NT/deliver/b$B.json $R $W 2> >(grep -vE "libx264|mp4 @|Generating|mov," >&2)
if [ -n "${LIMIT:-}" ]; then echo "=== TEST OK ==="; exit 0; fi
tar cf $NT/ds/b$B.tar.tmp -C $W merged && mv $NT/ds/b$B.tar.tmp $NT/ds/b$B.tar
cp $W/arms.json $NT/deliver/b${B}_arms.json
echo "=== NTBUILD DONE b$B ==="
