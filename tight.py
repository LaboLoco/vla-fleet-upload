"""Every method with the tight uplink of Fig. 3b: 20 robots working around the clock at 200 Mbps
per robot on a 150 Mbps cell. Failures labeled or not, three seeds. Writes results/tight.json."""
import itertools, json
from multiprocessing import Pool
from dataclasses import replace
from fleetsim import Config, run
from calib import METHODS


def job(a):
    tof, s, m = a
    cfg = replace(Config(days=5, eta=30, n_sit=500), mode="247", r_data=200, cap=150, seed=s, train_on_failures=tof)
    r = run(cfg, m, record_hourly=False)
    r.pop("hourly")
    r.update(train_on_failures=tof, seed=s, method=m)
    return r


if __name__ == "__main__":
    jobs = list(itertools.product([False, True], [0, 1, 2], METHODS))
    with Pool(8) as p:
        out = p.map(job, jobs, chunksize=1)
    json.dump(out, open("results/tight.json", "w"), default=float)
    print("done", len(out))
