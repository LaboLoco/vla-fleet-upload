"""Remake the half-resolution version (h4) on Nibi, where the lossless source of encode.py is not available.
Same settings as encode.py (scale to 128x128 with area, x264 CRF 19.90, then back to 256x256 bicubic at CRF 8),
but starting from the ref videos (x264 CRF 18) instead of the lossless copy. Writes data_comp/h4 and h4_info.json."""
import json, os, shutil, subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path("/path/to/net27"); REF = ROOT / "data_comp" / "ref"; OUT = ROOT / "data_comp" / "h4"
TMP = Path(os.environ["SLURM_TMPDIR"]); GOP = "10"; CRF_H4 = 19.90234375
files = sorted(p.relative_to(REF) for p in (REF / "videos").rglob("*.mp4")); pool = ThreadPoolExecutor(16)


def enc(src, dst, crf, vf):
    dst.parent.mkdir(parents=True, exist_ok=True)
    sp.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", vf, "-an", "-c:v", "libx264", "-preset", "medium", "-crf", f"{crf:.2f}", "-g", GOP,
            "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-video_track_timescale", "10240", "-threads", "2", str(dst)], check=True)
    return dst.stat().st_size


def nframes(p):
    return int(sp.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(p)],
                      capture_output=True, text=True, check=True).stdout.strip().strip(","))


ref = sum((REF / f).stat().st_size for f in files)
h4 = sum(pool.map(lambda f: enc(REF / f, TMP / "h4" / f, CRF_H4, "scale=128:128:flags=area"), files))
list(pool.map(lambda f: enc(TMP / "h4" / f, TMP / "h4up" / f, 8, "scale=256:256:flags=bicubic"), files))
shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True)
shutil.copytree(TMP / "h4up" / "videos", OUT / "videos")
for x in ("data", "meta"): os.symlink(os.readlink(REF / x), OUT / x)
bad = [str(f) for f in files if nframes(OUT / f) != nframes(REF / f)]; assert not bad, bad
info = dict(source="ref (x264 CRF 18)", crf=CRF_H4, ref_mb=ref / 1e6, h4_mb=h4 / 1e6, ratio=ref / h4, fir_ratio=3.9653229540078634)
json.dump(info, open(ROOT / "data_comp" / "h4_info.json", "w"), indent=1); print(json.dumps(info, indent=1))
