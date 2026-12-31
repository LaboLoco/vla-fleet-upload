"""Add the strategy `ours_whole` (ours with whole takeovers) to the saved deliveries of blocks 1-6, without new recordings.
Replays the block's random draws to recover the tie order, checks that the saved `ours` is reproduced exactly, then adds ours_whole.
python add_arm.py DELIVER_DIR BLOCK..."""
import json, math, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from nt_deliver import upload, table, ROBOTS, W
D = Path(sys.argv[1])
for b in map(int, sys.argv[2:]):
    f = D / f"b{b}.json"; d = json.load(open(f)); eps = d["episodes"]
    if "ours_whole" in d["strategies"]: print("b", b, "already has ours_whole"); continue
    rng = np.random.default_rng(9000 + b)                        # same draws, in the same order, as fleet()
    rng.random(len(eps)); rng.permutation(len(eps))
    snr = 15. + rng.uniform(-8, 4, ROBOTS) + rng.normal(0, 5.5, ROBOTS)
    q = np.clip(np.log2(1 + 10 ** (snr / 10)) / math.log2(1 + 10 ** 1.5), .05, 2.)
    rng.permutation(len(eps)); tie = rng.permutation(ROBOTS)
    assert np.allclose(q, d["rates"]), b
    out = lambda e, o, t: W[e["kind"]]
    again = upload(eps, q, tie, out, nofail=True, edge=True, cut=True)
    assert [i["id"] for i in again["items"]] == [i["id"] for i in d["strategies"]["ours"]["items"]], f"b{b}: saved ours not reproduced"
    d["strategies"]["ours_whole"] = upload(eps, q, tie, out, nofail=True, edge=True)
    d["table"] = table(eps, d["strategies"])
    shutil.copy(f, D / f"b{b}.before_ours_whole.json"); json.dump(d, open(f, "w"))
    print("b", b, "ours", d["table"]["ours"], "\n     ours_whole", d["table"]["ours_whole"])
