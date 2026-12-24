"""One-factor-at-a-time sweeps around cap 300 Mbps, 20 robots, 70 Mbps per robot:
number of robots, per-robot data rate, overlap between robots (share of fleet-wide
situations), and the edge's situation-identification accuracy. Both trainer settings,
two seeds. Writes results/sweep.json."""
import json, os
from multiprocessing import Pool
from dataclasses import replace
from fleetsim import Config, run

METHODS = ["all_pf", "compress_pf", "trigger_pf", "tccn_ep", "dual_pub", "fleetal_pub", "dual_like",
           "ours", "ours_nooutcome", "ours_nofleet", "oracle"]
BASE = dict(cap=300, n_robots=20, r_data=70, shared=0.5, id_acc=0.8)
FACTORS = {"n_robots": [10, 20, 30], "r_data": [25, 70, 120], "shared": [0.1, 0.5, 0.9],
           "id_acc": [0.5, 0.8, 0.95]}


def job(args):
    over, m = args
    cfg = replace(Config(days=5, eta=30, n_sit=500), **over)
    r = run(cfg, m, record_hourly=False)
    r.pop("hourly")
    r.update(over)
    r["method"] = m
    return r


if __name__ == "__main__":
    grid = []
    for f, levels in FACTORS.items():
        for v in levels:
            for tof in (False, True):
                for s in (0, 1):
                    grid.append(dict(BASE, **{f: v}, train_on_failures=tof, seed=s, factor=f))
    jobs = [({k: v for k, v in g.items() if k != "factor"} | {}, m) for g in grid for m in METHODS]
    os.makedirs("results", exist_ok=True)
    with Pool(8) as p:
        out = p.map(job, jobs, chunksize=1)
    for r, (g, m) in zip(out, [(g, m) for g in grid for m in METHODS]):
        r["factor"] = g["factor"]
    json.dump(out, open("results/sweep.json", "w"))
    print("done", len(out))
