"""Total size of the LIBERO videos when only every k-th frame of each episode is kept (CRF 18)."""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common_media import ROOT, decode, episodes, start_frame, video_file
from common_media import x264_size
KS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15)
rows = episodes(); keys = sorted({c.split("/")[1] for c in rows[0] if c.startswith("videos/")})
where = defaultdict(list)
for r in rows:
    for k in keys:
        where[video_file(r, k)].append((start_frame(r, k), r["length"]))


def one(item):
    path, eps = item; fr = decode(path); pos = np.full(len(fr), -1)
    for s, n in eps:
        assert s + n <= len(fr) and (pos[s:s + n] == -1).all(), path
        pos[s:s + n] = np.arange(n)
    assert (pos >= 0).all(), path          # every video frame belongs to exactly one episode
    out = {}
    for k in KS:
        keep = fr[pos % k == 0]
        out[k] = (len(keep), x264_size(keep, 10), x264_size(keep, max(1, round(10 / k))))
    return out


res = list(ThreadPoolExecutor(12).map(one, sorted(where.items())))
tot = {k: [sum(r[k][j] for r in res) for j in range(3)] for k in KS}
info = {k: dict(frames=v[0], mb_gop10=v[1] / 1e6, ratio_gop10=tot[1][1] / v[1], mb_1s=v[2] / 1e6, ratio_1s=tot[1][1] / v[2]) for k, v in tot.items()}
for k, v in info.items(): print(k, v, flush=True)
fit = [k for k in KS if info[k]["ratio_gop10"] >= 4]
info["chosen_k"] = min(fit) if fit else max(KS)
print("chosen k", info["chosen_k"])
json.dump(info, open(ROOT / "data_comp/drop_info.json", "w"), indent=1)
