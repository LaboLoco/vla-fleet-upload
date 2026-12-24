"""Further tests of outcome-and-channel upload and its parts (whole trajectories or corrected parts), with and
without compression. Writes results/rule.json."""
import itertools, json
from dataclasses import replace
from multiprocessing import Pool
from fleetsim import Config, run
from taxonomy import BASE, GRID
from sweep import BASE as SWB, FACTORS
TIGHT = dict(mode="247", r_data=200)
jobs = []
for g, (fix, grid) in GRID.items():
    for o in grid:
        if o["seed"] == 0:
            for s, m in itertools.product((3, 4, 5), ("all_pf", "compress_pf", "dual_like", "ours_nofleet", "ours", "ours_compress", "outcome_channel", "outcome_channel_comp", "oracle")):
                jobs.append(("fresh", g, {**fix}, {**o, "seed": s}, m))
        for m in ("rule_episode", "rule_nochannel", "rule_nooutcome"): jobs.append(("parts", g, {**fix}, o, m))
for eta, n, sh, reg, s in itertools.product((3, 10, 30), (20, 50), (0.5, 0.9), ("larger", "tight"), range(3)):
    fix = dict(r_data=70, cap=300) if reg == "larger" else dict(TIGHT, cap=150 if n == 20 else 300)
    for m, sat in (("ours", True), ("ours", False), ("ours_nofleet", False), ("outcome_channel", True), ("oracle", True)):
        jobs.append(("hard", reg, fix, dict(eta=eta, n_robots=n, shared=sh, seed=s, sat_rule=sat), m))
for f, lv in FACTORS.items():
    for v, t, s, m in itertools.product(lv, (False, True), (0, 1), ("outcome_channel", "outcome_channel_comp")):
        jobs.append(("sweep", f, {}, {**SWB, f: v, "train_on_failures": t, "seed": s}, m))


def job(a):
    test, sett, fix, over, m = a
    r = run(replace(Config(**BASE), **fix, **over) if not set(fix) & set(over) else replace(Config(**BASE), **{**fix, **over}), m, record_hourly=False)
    r.pop("hourly"); r.update(over, method=m, test=test, setting=sett); return r


if __name__ == "__main__":
    print(len(jobs), "runs", flush=True); out = []
    with Pool(8) as p:
        for r in p.imap_unordered(job, jobs):
            out.append(r)
            if len(out) % 100 == 0: print(len(out), flush=True)
    json.dump(out, open("results/rule.json", "w"), default=float); print("done", len(out))
