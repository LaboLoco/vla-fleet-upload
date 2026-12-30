"""Training uploads when inference needs more of the shared uplink. Writes results/inference_rate.json."""
import json
from dataclasses import replace
from multiprocessing import Pool
from fleetsim import Config, run
from taxonomy import BASE
NET = {"larger": (dict(r_data=70, cap=300), (1, 2, 4, 6.5, 12), (False, True)), "tight": (dict(mode="247", r_data=200, cap=150), (1, 2, 4, 6.5), (False,))}
M = ["all_pf", "compress_pf", "dual_pf", "takeover_low", "tccn_ep", "outcome_robot", "outcome_channel"]


def job(a):
    n, i, t, s, m = a; r = run(replace(Config(**BASE), **NET[n][0], r_inf=float(i), train_on_failures=t, seed=s), m, record_hourly=False)
    r.pop("hourly"); r.update(net=n, r_inf=i, train_on_failures=t, seed=s, method=m); return r


if __name__ == "__main__":
    old = {(r["setting"], r["train_on_failures"], r["seed"], r["method"]): r for f in ("taxonomy", "same_sched") for r in json.load(open(f"results/{f}.json")) if r["setting"] == "tight" or r.get("cap") == 300 and r["setting"] == "calib"}
    jobs = [(n, i, t, s, m) for n in NET for i in NET[n][1] for t in NET[n][2] for s in range(3) for m in M]; print(len(jobs), "runs", flush=True)
    with Pool(7) as p: out = p.map(job, jobs, chunksize=1)
    k = 0
    for r in out:
        o = old.get(({"larger": "calib", "tight": "tight"}[r["net"]], r["train_on_failures"], r["seed"], r["method"]))
        if r["r_inf"] == 4 and o: assert r["experienced"] == o["experienced"], (r["net"], r["method"]); k += 1
    json.dump(out, open("results/inference_rate.json", "w"), default=float); print("done", len(out), "; equal to stored runs:", k)
