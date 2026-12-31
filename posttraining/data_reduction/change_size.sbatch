#!/bin/bash
# Choose the kept frames by visual change, measure lossless sizes, and check the training sampler.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=00-03:00:00
#SBATCH --job-name=net27-chsize
#SBATCH --output=/path/to/net27/logs/%x-%j.out
set -euo pipefail
module load StdEnv/2023 gcc python/3.12 opencv mujoco/3.3.0 ffmpeg/7.1.1 arrow/25.0.0
source /path/to/net27/venv.sh
export HF_HOME=/path/to/net27/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd /path/to/net27/code
python change_size.py --test && echo "=== TEST DONE ==="
python change_size.py
python - <<'P'
import glob, json, numpy as np, pyarrow.parquet as pq
import train_change as C
t = pq.read_table(sorted(glob.glob("/path/to/net27/data_comp/ref/meta/episodes/*/*.parquet")), columns=["episode_index", "dataset_from_index", "dataset_to_index"]).to_pydict()
assert t["episode_index"] == list(range(len(t["episode_index"])))
run = [r for r in json.load(open("comp_runs.json")) if r["name"] == "change_n6_s0"][0]
a, b = t["dataset_from_index"], t["dataset_to_index"]
s = C.Listed(a, b, episode_indices_to_use=run["episodes"], shuffle=True, seed=0)
want = sorted(a[e] + k for e in run["episodes"] for k in C.KEEP[e])
assert sorted(s) == want == s.indices; print("=== SAMPLER OK ===", len(want))
P
