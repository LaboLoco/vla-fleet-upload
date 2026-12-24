"""Robustness checks: (1) a takeover is worth less in n_k, (2) robots misjudge
success and failure, (3) uplink capacity sweep. Writes results/robust.json."""
import json, sys
from dataclasses import replace
from multiprocessing import Pool
from fleetsim import Config, run
from taxonomy import BASE
NET = {"larger": dict(r_data=70), "tight": dict(mode="247", r_data=200)}
CAP = {"larger": 300, "tight": 150}
FIG1 = ["compress_pf", "similar_1", "dual_pf", "info_pf", "balance_own", "coverage_pf", "utility_pf", "takeover_low", "trigger_pf",
        "coordinated", "offshift", "aoi", "all_pf", "maxweight", "tccn_clip", "tccn_ep", "outcome_robot", "outcome_channel", "outcome_channel_comp"]
OUTCOME = ["outcome_robot", "outcome_channel", "outcome_channel_comp", "trigger_pf"]
SWEEP = ["all_pf", "compress_pf", "dual_pf", "utility_pf", "takeover_low", "tccn_ep", "outcome_robot", "outcome_channel", "outcome_channel_comp"]


def job(a):
    test, net, over, m = a
    o = dict(cap=CAP[net]); o.update(over)
    r = run(replace(Config(**BASE), **NET[net], **o), m, record_hourly=False)
    r.pop("hourly"); r.update(o, test=test, net=net, method=m); return r


if __name__ == "__main__":
    J = []
    for net in NET:
        for f in (False, True):
            for s in range(3):
                for w in (0.5, 0.3, 0.15):
                    J += [("weight", net, dict(w_takeover=w, train_on_failures=f, seed=s), m) for m in FIG1]
                for e in (0.1, 0.2):
                    J += [("label", net, dict(out_err=e, train_on_failures=f, seed=s), m) for m in OUTCOME]
                for c in (100, 150, 200, 300, 450, 600, 900):
                    J += [("sweep", net, dict(cap=c, train_on_failures=f, seed=s), m) for m in SWEEP]
    print(len(J), "runs", flush=True)
    out = []
    with Pool(7) as p:
        for i, r in enumerate(p.imap_unordered(job, J, chunksize=1)):
            out.append(r)
            if i % 50 == 0: print(i, flush=True); json.dump(out, open("results/robust.json", "w"), default=float)
    json.dump(out, open("results/robust.json", "w"), default=float); print("done", len(out))
