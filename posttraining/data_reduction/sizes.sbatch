#!/bin/bash
# Sizes only: dropped frames (drop_size.py) and encoder features (feat_size.py).
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=00-02:00:00
#SBATCH --job-name=net27-size
#SBATCH --output=/path/to/net27/logs/%x-%j.out
set -uo pipefail
module load StdEnv/2023 gcc python/3.12 opencv mujoco/3.3.0 ffmpeg/7.1.1 arrow/25.0.0
source /path/to/net27/venv.sh
export HF_HOME=/path/to/net27/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
rc=0
python /path/to/net27/code/drop_size.py && echo "=== DROP DONE ===" || rc=1
python /path/to/net27/code/feat_size.py && echo "=== FEAT DONE ===" || rc=1
exit $rc
