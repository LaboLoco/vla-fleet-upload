"""Checks added after a pre-submission review: (1) no transfer between situations (transfer = 0);
(2) each group works on its own situations and its robots have similar SNRs (shared = 0, group 0 has the
poorest channels), with and without transfer; (3) corrected parts with proportional fair scheduling instead of
Eq. (1), without and with compression. Tight uplink unless noted, failures labeled. Writes results/review_checks.json."""
import json
from dataclasses import replace
from multiprocessing import Pool
from fleetsim import Config, run
from taxonomy import BASE
from robust import NET, CAP, FIG1

MATCHED = ["outcome_first_pf", "outcome_channel", "outcome_first_comp_pf", "outcome_channel_comp"]


def job(a):
    test, net, over, m = a
    o = dict(cap=CAP[net], train_on_failures=False); o.update(over)
    r = run(replace(Config(**BASE), **NET[net], **o), m, record_hourly=False)
    r.pop("hourly"); r.update(o, test=test, net=net, method=m); return r


if __name__ == "__main__":
    J = []
    for s in range(3):
        J += [("notransfer", "tight", dict(transfer=0.0, seed=s), m) for m in FIG1]
        J += [("private", net, dict(shared=0.0, snr_by_group=True, seed=s), m) for net in NET for m in FIG1]
        J += [("private_notransfer", "tight", dict(shared=0.0, snr_by_group=True, transfer=0.0, seed=s), m) for m in ["tccn_ep"] + MATCHED[:2]]
        J += [("matched", "tight", dict(seed=s), m) for m in MATCHED]
    print(len(J), "runs", flush=True)
    with Pool(7) as p:
        out = p.map(job, J, chunksize=1)
    json.dump(out, open("results/review_checks.json", "w"), default=float); print("done", len(out))
