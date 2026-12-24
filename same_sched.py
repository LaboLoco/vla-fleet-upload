"""Data selection methods with one common scheduler. Writes results/same_sched.json."""
import json
from multiprocessing import Pool
from taxonomy import GRID, job
NEW = ["dual_pf", "info_pf", "coverage_pf", "utility_pf", "takeover_low"]
KEEP = {"calib": lambda o: o["cap"] == 300, "tight": lambda o: True, "events": lambda o: o["events_per_day"] == 3 and o["event_scope"] == "fleet" and o["train_on_failures"]}
if __name__ == "__main__":
    old = {(r["setting"], r["train_on_failures"], r["seed"], r.get("cap")): r for r in json.load(open("results/taxonomy.json")) if r["method"] == "takeover_pf"}
    jobs = [(g, o, m) for g in GRID for o in GRID[g][1] if KEEP[g](o) for m in NEW]
    with Pool(8) as p:
        c = p.apply(job, (("tight", dict(train_on_failures=False, seed=0), "takeover_pf"),)); assert c["experienced"] == old["tight", False, 0, None]["experienced"]
        # learning-aware scheduling was not run with new situations
        jobs += [("events", o, m) for o in GRID["events"][1] if KEEP["events"](o) for m in ("tccn_clip", "tccn_ep")]
        out = p.map(job, jobs, chunksize=1)
    json.dump(out, open("results/same_sched.json", "w"), default=float); print("done", len(out))
