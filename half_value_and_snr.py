"""Robustness checks: (1) a corrected part helps less than the
whole takeover (cut_value), (2) the robots of one group (work area) have similar SNRs, so the group-only
situations of the poor-channel group are seen only by robots with poor channels. Writes results/half_value_and_snr.json."""
import json, sys, time
from dataclasses import replace
from multiprocessing import Pool
from fleetsim import Config, run
from taxonomy import BASE
from robust import NET, CAP, FIG1


def job(a):
    test, net, over, m = a
    o = dict(cap=CAP[net]); o.update(over)
    r = run(replace(Config(**BASE), **NET[net], **o), m, record_hourly=False)
    r.pop("hourly"); r.update(o, test=test, net=net, method=m); return r


if __name__ == "__main__":
    if "--time" in sys.argv:
        t = time.time(); r = job(("t", "tight", dict(train_on_failures=False, seed=0), "outcome_channel")); print(time.time() - t, r["experienced"] - r["init"]); sys.exit()
    J = []
    for net in NET:
        for f in (False, True):
            for s in range(3):
                for v in (0.7, 0.5, 0.3):
                    J += [("cut", net, dict(cut_value=v, train_on_failures=f, seed=s), m) for m in ("outcome_channel", "outcome_channel_comp")]
                J += [("snrgroup", net, dict(snr_by_group=True, train_on_failures=f, seed=s), m) for m in FIG1]
    print(len(J), "runs", flush=True)
    out = []
    with Pool(7) as p:
        for i, r in enumerate(p.imap_unordered(job, J, chunksize=1)):
            out.append(r)
            if i % 25 == 0: print(i, flush=True); json.dump(out, open("results/half_value_and_snr.json", "w"), default=float)
    json.dump(out, open("results/half_value_and_snr.json", "w"), default=float); print("done", len(out))
