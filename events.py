"""New situations appear during deployment (a new product or
layout), hitting one robot group or the whole fleet. Cap 300 Mbps, 20 robots, 70 Mbps per robot,
1 or 3 events per day, both trainer settings, three seeds. Recovery time = hours until the
deployed skill on the new situation reaches 0.55 (from 0.3) (unrecovered events count until the run ends).
Writes results/events.json."""
import itertools, json, os
from multiprocessing import Pool
from dataclasses import replace
from fleetsim import Config, run

METHODS = ["all_pf", "compress_pf", "trigger_pf", "tccn_ep", "dual_pub", "fleetal_pub", "dual_like",
           "fleetal_like", "ours_nooutcome", "ours_nofleet", "ours", "ours_compress", "oracle"]


def job(args):
    over, m = args
    cfg = replace(Config(days=5, eta=30, n_sit=500, r_data=70, cap=300, recover_thr=0.55), **over)
    r = run(cfg, m, record_hourly=False)
    r.pop("hourly")
    r.update(over)
    r["method"] = m
    return r


if __name__ == "__main__":
    grid = [dict(events_per_day=e, event_scope=sc, train_on_failures=tof, seed=s)
            for e, sc, tof, s in itertools.product([1, 3], ["group", "fleet"], [False, True], [0, 1, 2])]
    jobs = [(g, m) for g in grid for m in METHODS]
    os.makedirs("results", exist_ok=True)
    with Pool(8) as p:
        out = p.map(job, jobs, chunksize=1)
    json.dump(out, open("results/events.json", "w"))
    print("done", len(out))
