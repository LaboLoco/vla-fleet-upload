"""Frames that change most: pick the threshold whose size matches every 6th frame, and store the kept frames.
Also the size of the same videos with lossless coding. Rules fixed in DESIGN.md. Needs SLURM_TMPDIR and ffmpeg."""
import json, os, subprocess as sp, sys, tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common_media import ROOT, decode, episodes, start_frame, video_file, x264_size
FRACS = [1 / k for k in (5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10, 12, 14, 16)]
TEST = "--test" in sys.argv                       # a few files only, writes nothing
rows = episodes(); keys = sorted({c.split("/")[1] for c in rows[0] if c.startswith("videos/")}); assert len(keys) == 2, keys
where = defaultdict(list)
for j, r in enumerate(rows):
    for k in keys: where[video_file(r, k)].append((start_frame(r, k), j))
files = sorted(where.items()); pool = ThreadPoolExecutor(12)
small = {k: [None] * len(rows) for k in keys}


def lossless_size(fr, codec):
    ext, opt = {"h264": ("mp4", ["-c:v", "libx264rgb", "-preset", "medium", "-qp", "0", "-g", "10"]), "ffv1": ("mkv", ["-c:v", "ffv1", "-level", "3", "-g", "10"])}[codec]
    with tempfile.NamedTemporaryFile(suffix="." + ext, dir=os.environ["SLURM_TMPDIR"]) as t:
        sp.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x256", "-r", "10", "-i", "-", *opt, "-threads", "2", t.name],
               input=np.ascontiguousarray(fr).data, check=True)
        return os.path.getsize(t.name)


def scan(item):
    """Small gray copies for the change rule, and the lossless sizes."""
    path, eps = item; fr = decode(path); key = next(k for k in keys if f"/{k}/" in str(path))
    g = np.empty((len(fr), 64, 64), np.float32)
    for a in range(0, len(fr), 500):
        x = fr[a:a + 500].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        g[a:a + 500] = x.reshape(-1, 64, 4, 64, 4).mean((2, 4))
    for s, j in eps: small[key][j] = g[s:s + rows[j]["length"]].copy()
    return fr.nbytes, x264_size(fr, 10), lossless_size(fr, "h264"), lossless_size(fr, "ffv1")


if TEST:                                          # files that share the first episodes
    use = {video_file(rows[0], k) for k in keys}; files = [f for f in files if f[0] in use]
tot = np.sum(list(pool.map(scan, files)), 0)
loss = dict(raw_mb=tot[0] / 1e6, ref_mb=tot[1] / 1e6, h264_rgb_mb=tot[2] / 1e6, ffv1_mb=tot[3] / 1e6)
for c in ("h264_rgb", "ffv1"): loss[c + "_vs_raw"] = loss["raw_mb"] / loss[c + "_mb"]; loss[c + "_vs_ref"] = loss[c + "_mb"] / loss["ref_mb"]
print("lossless", loss, flush=True)
done = [j for j in range(len(rows)) if all(small[k][j] is not None for k in keys)]
assert TEST or len(done) == len(rows)
pair = {j: np.stack([small[k][j] for k in keys], 1) for j in done}
for j in done: assert len(pair[j]) == rows[j]["length"]
nall = sum(len(p) for p in pair.values())


def keep(p, th):
    """First frame, then every frame that differs enough from the last kept one."""
    out = [0]; last = p[0]
    for i in range(1, len(p)):
        if np.abs(p[i] - last).mean() > th: out.append(i); last = p[i]
    return np.array(out)


grid = np.geomspace(0.2, 40, 60)
cnt = np.array(list(pool.map(lambda th: sum(len(keep(p, th)) for p in pair.values()), grid)))
ths = np.exp(np.interp(np.log(FRACS), np.log(cnt / nall)[::-1], np.log(grid)[::-1]))
kept = [{j: keep(p, th) for j, p in pair.items()} for th in ths]


def sizes(item):
    path, eps = item; fr = decode(path); eps = [(s, j) for s, j in sorted(eps) if j in pair]; out = []
    for kp in kept: out.append(x264_size(fr[np.concatenate([s + kp[j] for s, j in eps])], 10))
    return [x264_size(np.concatenate([fr[s:s + rows[j]["length"]] for s, j in eps]), 10)] + out


sz = np.sum(list(pool.map(sizes, files)), 0); ratio = sz[0] / sz[1:]
target = json.load(open(ROOT / "data_comp/drop_info.json"))["6"]["ratio_gop10"]
for th, kp, r in zip(ths, kept, ratio): print(f"threshold {th:.3f} keeps 1/{nall / sum(map(len, kp.values())):.2f} of frames, {r:.3f} times smaller", flush=True)
b = int(np.argmin(np.abs(np.log(ratio / target)))); kp = kept[b]
gaps = np.concatenate([np.diff(np.append(kp[j], len(pair[j]))) for j in kp])
info = dict(lossless=loss, target=target, threshold=float(ths[b]), ratio=float(ratio[b]), frames_kept=int(sum(map(len, kp.values()))), frames_all=int(nall),
            gap_median=float(np.median(gaps)), gap_p95=float(np.percentile(gaps, 95)), gap_max=int(gaps.max()),
            tried=[dict(threshold=float(t), ratio=float(r), kept=int(sum(map(len, k.values())))) for t, k, r in zip(ths, kept, ratio)])
print("chosen", {k: v for k, v in info.items() if k != "tried"})
if not TEST:
    assert 0.95 < ratio[b] / target < 1.05, "no threshold within 5% of the target size"
    json.dump({str(rows[j]["episode_index"]): kp[j].tolist() for j in kp}, open(ROOT / "data_comp/change_keep.json", "w"))
    json.dump(info, open(ROOT / "data_comp/change_info.json", "w"), indent=1); print("=== CHANGE DONE ===")
