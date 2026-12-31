#!/bin/bash
# Remake the half-resolution videos on Nibi from the ref videos (see make_h4.py).
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00-01:30:00
#SBATCH --job-name=net27-h4
#SBATCH --output=/path/to/net27/logs/%x-%j.out
set -euo pipefail
module load StdEnv/2023 gcc python/3.12 opencv ffmpeg/7.1.1 arrow/25.0.0
python /path/to/net27/code/make_h4.py
echo "=== H4 DONE ==="
