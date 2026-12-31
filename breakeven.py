"""Where outcome-and-channel upload stops beating the best existing method: a corrected part worth 45%, 40% or 35% of the
whole takeover, with the tight uplink and failures labeled. Writes results/breakeven.json."""
import json, statistics as st
from multiprocessing import Pool
from half_value_and_snr import job

if __name__ == "__main__":
    J = [("cut", "tight", dict(cut_value=v, train_on_failures=False, seed=s), "outcome_channel") for v in (0.45, 0.4, 0.35) for s in range(3)]
    with Pool(7) as p: out = p.map(job, J, chunksize=1)
    json.dump(out, open("results/breakeven.json", "w"), default=float)
    for v in (0.45, 0.4, 0.35):
        print(v, round(st.mean(100 * (r["experienced"] - r["init"]) for r in out if r["cut_value"] == v), 2))
