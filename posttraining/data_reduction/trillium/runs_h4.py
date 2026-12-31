"""Write code/comp_runs_h4.json on Trillium: the five h4 runs of Fig. 2a (same episode lists as make_runs.py)."""
import glob, json, random
import pyarrow.parquet as pq
ROOT = "/path/to/net27"; by = {}
for f in sorted(glob.glob(f"{ROOT}/data_libero/data/*/*.parquet")):
    d = pq.read_table(f, columns=["episode_index", "task_index"]).to_pydict()
    for e, t in set(zip(d["episode_index"], d["task_index"])): by.setdefault(t, set()).add(e)
def demos(n, seed):
    out = []
    for t in range(20, 40):
        eps = sorted(by[t]); random.Random(1000 * seed + t).shuffle(eps); out += eps[:n]
    return sorted(out)
runs = [dict(v="h4", n=6, seed=s, episodes=demos(6, s), name=f"h4_n6_s{s}") for s in range(5)]
json.dump(runs, open(f"{ROOT}/code/comp_runs_h4.json", "w")); print([r["name"] for r in runs], len(runs[0]["episodes"]))
