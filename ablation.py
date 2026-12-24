"""Ablation: (1) what corrected parts and the scheduler of Eq. (1) each add, in a 2x2 of
whole/corrected part and equal share/Eq. (1); (2) the success rate of each work area when the robots of one
group have similar SNRs (group 0 has the poorest channels). Writes results/ablation.json."""
import json, sys
from dataclasses import replace
from multiprocessing import Pool
import fleetsim
from fleetsim import Config, Method, run, METHODS
from taxonomy import BASE
from robust import NET, CAP, FIG1

METHODS["outcome_cut_rr"] = Method("outcome_cut_rr", admit="nofail", unit="aware", prio="trigger", sched="rr", evict="lowest")
ABL = ("outcome_robot", "outcome_cut_rr", "fixed_whole", "outcome_channel")   # whole/rr, cut/rr, whole/Eq.1, cut/Eq.1


def job(a):
    test, net, over, m = a
    o = dict(cap=CAP[net]); o.update(over)
    r = run(replace(Config(**BASE), **NET[net], **o), m, record_hourly=False)
    r.pop("hourly"); r.update(o, test=test, net=net, method=m); return r


if __name__ == "__main__":
    J = []
    for net in NET:
        for s in range(3):
            J += [("ablation", net, dict(train_on_failures=False, seed=s), m) for m in ABL]
            J += [("snrgroup", net, dict(snr_by_group=True, train_on_failures=False, seed=s), m) for m in FIG1]
            J += [("default", net, dict(train_on_failures=False, seed=s), m) for m in FIG1]
    print(len(J), "runs", flush=True)
    out = []
    with Pool(7) as p:
        for i, r in enumerate(p.imap_unordered(job, J, chunksize=1)):
            out.append(r)
            if i % 20 == 0: print(i, flush=True); json.dump(out, open("results/ablation.json", "w"), default=float)
    json.dump(out, open("results/ablation.json", "w"), default=float); print("done", len(out))
