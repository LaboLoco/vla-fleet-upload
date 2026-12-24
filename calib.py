"""Every method with 20 robots in 8-hour shifts, 70 Mbps each, on a 300 Mbps cell (the larger uplink of
Fig. 1a) and on a 150 Mbps cell, with failures labeled (the edge drops them) or not (the edge trains on
everything received), three seeds. Includes the earlier situation-aware design ("ours*", "oracle"),
which the paper only mentions. Writes results/calib.json."""
import itertools, json, os
from multiprocessing import Pool
from dataclasses import replace
from fleetsim import Config, run

METHODS = ["all_rr", "all_pf", "aoi", "offshift", "compress_pf", "trigger_pf", "tccn_clip", "tccn_ep",
           "dual_like", "fleetal_like", "dual_pub", "fleetal_pub", "enei_like", "backlog",
           "ours", "ours_nooutcome", "ours_nofleet", "ours_nochannel", "ours_episode", "ours_compress", "oracle"]


def job(args):
    over, m = args
    cfg = replace(Config(days=5, eta=30, n_sit=500, r_data=70), **over)
    r = run(cfg, m, record_hourly=False)
    r.pop("hourly")
    r.update(over)
    r["method"] = m
    return r


if __name__ == "__main__":
    grid = [dict(cap=c, train_on_failures=tof, seed=s)
            for c, tof, s in itertools.product([150, 300], [False, True], [0, 1, 2])]
    jobs = [(g, m) for g in grid for m in METHODS]
    os.makedirs("results", exist_ok=True)
    with Pool(8) as p:
        out = p.map(job, jobs, chunksize=1)
    json.dump(out, open("results/calib.json", "w"))
    print("done", len(out))
