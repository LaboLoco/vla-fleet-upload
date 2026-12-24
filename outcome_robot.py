"""Our rule on the robots alone (whole trajectories, uplink shared equally), to match the new-task arm `outcome`. Writes results/outcome_robot.json."""
import json
from multiprocessing import Pool
from taxonomy import GRID, job
KEEP = {"calib": lambda o: o["cap"] == 300, "tight": lambda o: True}
if __name__ == "__main__":
    old = {(r["setting"], r["train_on_failures"], r["seed"]): r for r in json.load(open("results/same_sched.json")) if r["method"] == "dual_pf"}
    jobs = [(g, o, "outcome_robot") for g in KEEP for o in GRID[g][1] if KEEP[g](o)]
    with Pool(8) as p:
        c = p.apply(job, (("tight", dict(train_on_failures=False, seed=0), "dual_pf"),)); assert c["experienced"] == old["tight", False, 0]["experienced"], "simulator changed"
        out = p.map(job, jobs, chunksize=1)
    json.dump(out, open("results/outcome_robot.json", "w"), default=float); print("done", len(out))
