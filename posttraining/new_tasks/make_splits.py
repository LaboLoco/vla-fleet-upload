"""Write nt/splits.json: for each block, old and new tasks, base demonstrations, and demonstrations of new tasks."""
import glob, json, os, random
import pyarrow.parquet as pq
ROOT = "/path/to/net27"
by = {}
for f in sorted(glob.glob(f"{ROOT}/data_comp/ref/data/*/*.parquet")):
    d = pq.read_table(f, columns=["episode_index", "task_index"]).to_pydict()
    for e, t in set(zip(d["episode_index"], d["task_index"])):
        by.setdefault(t, set()).add(e)
E = {int(k): v for k, v in json.load(open(f"{ROOT}/nt/env_to_dataset.json")).items()}
assert sorted(E) == sorted(E.values()) == list(range(20, 40))
blocks = {}
for b in range(1, 13):
    rng = random.Random(7000 + b)
    old = sorted(rng.sample(range(20, 30), 5) + rng.sample(range(30, 40), 5))     # 20-29 object, 30-39 spatial
    new = [t for t in range(20, 40) if t not in old]
    def demos(tasks, n):
        out = []
        for t in tasks:
            eps = sorted(by[t]); random.Random(100000 * b + t).shuffle(eps); assert len(eps) >= n
            out += eps[:n]
        return sorted(out)
    base, extra = demos(old, 12), demos(new, 5)
    assert len(base) == 120 and len(extra) == 50 and not set(base) & set(extra)
    # the simulator numbers the tasks differently from the dataset: E maps simulator number -> dataset number,
    # matched by the task sentence in the recordings
    ids = lambda ts, lo: sorted(e - lo for e, t in E.items() if t in ts and lo <= e < lo + 10)
    assert sum(len(ids(ts, lo)) for ts in (old, new) for lo in (20, 30)) == 20
    blocks[b] = dict(seed=100 + b, old=old, new=new, base=base, demos=extra,
                     old_ids=dict(libero_object=ids(old, 20), libero_spatial=ids(old, 30)),
                     new_ids=dict(libero_object=ids(new, 20), libero_spatial=ids(new, 30)))
os.makedirs(f"{ROOT}/nt", exist_ok=True)
json.dump(blocks, open(f"{ROOT}/nt/splits.json", "w"), indent=1)
for b, x in blocks.items(): print(b, "old", x["old"], x["old_ids"], "new", x["new"], x["new_ids"])
