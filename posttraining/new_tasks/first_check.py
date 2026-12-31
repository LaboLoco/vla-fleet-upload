"""Block 1 checks of newtasks/DESIGN.md: base success and expert rescues from the recordings, and demos - none. Run on the cluster in nt/."""
import json, os, sys, tarfile
b = sys.argv[1] if len(sys.argv) > 1 else "1"
sp = json.load(open("splits.json"))[b]
new = {(s, int(t)) for s, ts in sp["new_ids"].items() for t in ts}
def rec(s, w):
    p = f"rec/b{b}_{s}_{w}.tar"
    if not os.path.exists(p): return None
    d = json.load(tarfile.open(p).extractfile(f"b{b}_{s}_{w}/eval_info.json")); return {t["task_id"]: [e["success"] for e in sorted(t["metrics"]["per_episode"], key=lambda e: e["episode_ix"])] for t in d["per_task"]}
tot = {}
for s in ("libero_object", "libero_spatial"):
    a, e = rec(s, "none"), rec(s, "80")
    if a is None or e is None: print(s, "recordings missing"); continue
    for t in a:
        assert len(a[t]) == len(e[t]) == 20; k = "new" if (s, t) in new else "old"
        x = tot.setdefault(k, [0, 0, 0, 0]); x[0] += len(a[t]); x[1] += sum(a[t]); x[2] += sum(e[t]); x[3] += sum(y for z, y in zip(a[t], e[t]) if not z)
        print(s, t, k, "base", sum(a[t]), "with expert", sum(e[t]), "rescued", sum(y for z, y in zip(a[t], e[t]) if not z), "of", 20 - sum(a[t]))
for k, (n, ok, ex, r) in tot.items(): print(f"{k}: base {100*ok/n:.1f}% of {n}; expert takes over in every episode {100*ex/n:.1f}%; rescues {r} of {n-ok} failed ({100*r/max(1,n-ok):.0f}%)")
for arm in ("none", "demos"):
    for g in ("new", "old"):
        x = []
        for s in ("libero_object", "libero_spatial"):
            p = f"results/b{b}_{arm}/{g}_{s}.json"
            if os.path.exists(p): x += [v for t in json.load(open(p))["per_task"] for v in t["metrics"]["successes"]]
        print(arm, g, f"{100*sum(x)/len(x):.1f}% of {len(x)}" if x else "-")
