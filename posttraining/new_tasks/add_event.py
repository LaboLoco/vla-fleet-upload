"""Add the strategy `event_takeover` (only takeovers, whole, uplink shared as in outcome) to the saved deliveries of blocks 1-6, without new recordings.
Replays the block's random draws to recover the tie order, checks that the saved `ours` is reproduced exactly, then adds event_takeover.
python add_event.py DELIVER_DIR BLOCK..."""
import json, math, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from nt_deliver import upload, table, ROBOTS, W
D = Path(sys.argv[1])
for b in map(int, sys.argv[2:]):
    f = D / f"b{b}.json"; d = json.load(open(f)); eps = d["episodes"]
    if "event_takeover" in d["strategies"]: print("b", b, "already has event_takeover"); continue
    rng = np.random.default_rng(9000 + b)                        # same draws, in the same order, as fleet()
    rng.random(len(eps)); rng.permutation(len(eps))
    snr = 15. + rng.uniform(-8, 4, ROBOTS) + rng.normal(0, 5.5, ROBOTS)
    q = np.clip(np.log2(1 + 10 ** (snr / 10)) / math.log2(1 + 10 ** 1.5), .05, 2.)
    rng.permutation(len(eps)); tie = rng.permutation(ROBOTS)
    assert np.allclose(q, d["rates"]), b
    out = lambda e, o, t: W[e["kind"]]
    again = upload(eps, q, tie, out, nofail=True, edge=True, cut=True)
    assert [i["id"] for i in again["items"]] == [i["id"] for i in d["strategies"]["ours"]["items"]], f"b{b}: saved ours not reproduced"
    for k, kw in (("outcome", dict(nofail=True)), ("ours_whole", dict(nofail=True, edge=True))):
        assert [i["id"] for i in upload(eps, q, tie, out, **kw)["items"]] == [i["id"] for i in d["strategies"][k]["items"]], f"b{b}: saved {k} not reproduced"
    d["strategies"]["event_takeover"] = upload(eps, q, tie, out, only="correction")
    d["table"] = table(eps, d["strategies"])
    shutil.copy(f, D / f"b{b}.before_event_takeover.json"); json.dump(d, open(f, "w"))
    print("b", b, "outcome", d["table"]["outcome"], "\n     event_takeover", d["table"]["event_takeover"])
