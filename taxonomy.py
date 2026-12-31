"""More methods of Figs. 3 and 4 (selection, event-based, coordinated reporting, channel and buffer, outcome-based
selection and outcome-and-channel upload) in the settings of calib.py, tight.py and events.py. Writes results/taxonomy.json."""
import itertools, json, os
from dataclasses import replace
from multiprocessing import Pool
from fleetsim import Config, run
NEW = ["nofail_pf", "takeover_pf", "takeover_cut_pf", "takeover_cut_comp_pf", "outcome_first_pf", "outcome_first_comp_pf", "outcome_channel", "outcome_channel_comp",
       "similar_1", "similar_10", "balance_own", "coverage", "coordinated", "maxweight"]
OLD = ["all_pf", "ours", "dual_pub", "trigger_pf", "tccn_clip", "offshift"]        # rerun to check that nothing else changed
BASE = dict(days=5, eta=30, n_sit=500)
GRID = {
    "calib": (dict(r_data=70), [dict(cap=c, train_on_failures=f, seed=s) for c, f, s in itertools.product([150, 300], [False, True], range(3))]),
    "tight": (dict(mode="247", r_data=200, cap=150), [dict(train_on_failures=f, seed=s) for f, s in itertools.product([False, True], range(3))]),
    "events": (dict(r_data=70, cap=300, recover_thr=0.55), [dict(events_per_day=e, event_scope=c, train_on_failures=f, seed=s)
               for e, c, f, s in itertools.product([1, 3], ["group", "fleet"], [False, True], range(3))]),
}


def job(a):
    setting, over, m = a
    r = run(replace(Config(**BASE), **GRID[setting][0], **over), m, record_hourly=False)
    r.pop("hourly"); r.update(over, method=m, setting=setting)
    return r


if __name__ == "__main__":
    have = json.load(open("results/taxonomy.json")) if os.path.exists("results/taxonomy.json") else []
    done = {(r["setting"], r["method"]) for r in have}; stored = {}
    for g in GRID:
        for r in json.load(open(f"results/{g}.json")): stored[g, tuple(r[k] for k in GRID[g][1][0]), r["method"]] = r
    chk = [(g, GRID[g][1][-1], m) for g in GRID for m in OLD if (g, tuple(GRID[g][1][-1].values()), m) in stored]
    jobs = [(g, o, m) for g in GRID for o in GRID[g][1] for m in NEW if (g, m) not in done]
    with Pool(8) as p:
        for (g, o, m), r in zip(chk, p.map(job, chk, chunksize=1)):
            assert abs(r["experienced"] - stored[g, tuple(o.values()), m]["experienced"]) < 1e-12, (g, m)
        print("existing strategies unchanged:", len(chk), flush=True)
        out = have + p.map(job, jobs, chunksize=1)
    json.dump(out, open("results/taxonomy.json", "w"), default=float); print("done", len(out))
