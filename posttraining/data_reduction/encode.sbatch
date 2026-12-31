#!/bin/bash
# Re-encode the LIBERO videos at reference quality and compressed; pick CRFs by total size.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=00-02:30:00
#SBATCH --job-name=net27-enc
#SBATCH --output=/path/to/net27/logs/%x-%j.out
set -euo pipefail
module load StdEnv/2023 gcc python/3.12 opencv ffmpeg/7.1.1 arrow/25.0.0
source /path/to/net27/venv.sh
rm -rf $SLURM_TMPDIR/lossless
python /path/to/net27/code/encode.py
echo "=== ENCODE DONE ==="
