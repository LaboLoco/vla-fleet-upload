"""Write runs.json: one entry per array index (version, demos per task, seed, episode list)."""
import glob, json, os, random
import pyarrow.parquet as pq
ROOT = "/path/to/net27"
by = {}
for f in sorted(glob.glob(f"{ROOT}/data_libero/data/*/*.parquet")):
    d = pq.read_table(f, columns=["episode_index", "task_index"]).to_pydict()
    for e, t in set(zip(d["episode_index"], d["task_index"])):
        by.setdefault(t, set()).add(e)
def demos(n, seed):
    out = []
    for t in range(20, 40):
        eps = sorted(by[t]); random.Random(1000 * seed + t).shuffle(eps)
        out += eps[:n]                      # nested: the demos for n=3 are among those for n=6
    return sorted(out)
runs = [dict(v=v, n=6, seed=s) for s in range(5) for v in ("ref", "q4", "q16", "h4")]
runs += [dict(v="ref", n=n, seed=s) for s in range(3) for n in (3, 12, 24)]
for r in runs:
    r["episodes"] = demos(r["n"], r["seed"]); r["name"] = f"{r['v']}_n{r['n']}_s{r['seed']}"
    assert len(r["episodes"]) == 20 * r["n"]
json.dump(runs, open(f"{ROOT}/code/comp_runs.json", "w"))
print(len(runs), [r["name"] for r in runs])
# Dropped frames (added 18 Dec, see DESIGN.md): indices 29-33, the ref videos but images only from every k-th frame
k = json.load(open(f"{ROOT}/data_comp/drop_info.json"))["chosen_k"]
runs += [dict(v="ref", keep=k, n=6, seed=s, episodes=demos(6, s), name=f"drop{k}_n6_s{s}") for s in range(5)]
tmp = f"{ROOT}/code/comp_runs.json.tmp"; json.dump(runs, open(tmp, "w")); os.replace(tmp, f"{ROOT}/code/comp_runs.json")
print(len(runs), [r["name"] for r in runs[29:]])
# Frames that change most (added 19 Dec, see DESIGN.md): indices 34-38, run with change.sbatch
runs += [dict(v="ref", change=1, n=6, seed=s, episodes=demos(6, s), name=f"change_n6_s{s}") for s in range(5)]
json.dump(runs, open(tmp, "w")); os.replace(tmp, f"{ROOT}/code/comp_runs.json"); print(len(runs), [r["name"] for r in runs[34:]])
