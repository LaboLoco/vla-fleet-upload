"""The two strongest existing methods with failures filtered on the robots.
Writes results/robot_filter.json."""
import json
from dataclasses import replace
from multiprocessing import Pool
from fleetsim import Config, Method, run, METHODS
from taxonomy import BASE
from robust import NET, CAP

METHODS["compress_nofail_pf"] = Method("compress_nofail_pf", admit="nofail", sched="pf", compress=True)
METHODS["tccn_ep_nofail"] = Method("tccn_ep_nofail", admit="nofail", prio="tccn_ep", sched="tccn_ep", evict="lowest", summaries=True)


def job(a):
    net, s, m = a
    r = run(replace(Config(**BASE), **NET[net], cap=CAP[net], train_on_failures=False, seed=s), m, record_hourly=False)
    r.pop("hourly"); r.update(net=net, seed=s, method=m); return r


if __name__ == "__main__":
    J = [(n, s, m) for n in NET for s in range(3) for m in ("compress_nofail_pf", "tccn_ep_nofail")]
    with Pool(3) as p:
        out = list(p.imap_unordered(job, J))
    json.dump(out, open("results/robot_filter.json", "w"), default=float); print("done", len(out))
