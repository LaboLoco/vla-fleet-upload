"""Make ref / q4 / q16 / h4 versions of the LIBERO videos. Only files with episodes of tasks 20-39."""
import json, os, shutil, subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from torchcodec.decoders import VideoDecoder
ROOT = Path("/path/to/net27"); ORIG = (ROOT / "data_libero").resolve(); OUT = ROOT / "data_comp"
TMP = Path(os.environ["SLURM_TMPDIR"]); GOP = "10"
SRC = TMP / "lossless"                  # the module ffmpeg cannot decode AV1 on a CPU, torchcodec can
files = sorted(p.relative_to(ORIG) for p in (ORIG / "videos").rglob("*.mp4"))
pool = ThreadPoolExecutor(16)


def enc(src, dst, crf, vf=None):
    dst.parent.mkdir(parents=True, exist_ok=True)
    sp.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), *(["-vf", vf] if vf else []), "-an", "-c:v", "libx264",
            "-preset", "medium", "-crf", f"{crf:.2f}", "-g", GOP, "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
            "-video_track_timescale", "10240", "-threads", "2", str(dst)], check=True)
    return dst.stat().st_size


def lossless(f):
    """Decode one AV1 file and store it losslessly (yuv420p, 10 fps), checking the timestamps."""
    d = VideoDecoder(str(ORIG / f), device="cpu", num_ffmpeg_threads=2); n = d.metadata.num_frames
    dst = SRC / f; dst.parent.mkdir(parents=True, exist_ok=True)
    p = sp.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x256", "-r", "10", "-i", "-",
                  "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "2", str(dst)], stdin=sp.PIPE)
    for a in range(0, n, 500):
        b = d.get_frames_in_range(a, min(n, a + 500))
        assert np.allclose(b.pts_seconds.numpy(), np.arange(a, min(n, a + 500)) / 10, atol=1e-3), f
        p.stdin.write(b.data.permute(0, 2, 3, 1).contiguous().numpy().tobytes())
    p.stdin.close(); assert p.wait() == 0, f
    return n


def total(name, crf, vf=None, sub=files):
    return sum(pool.map(lambda f: enc(SRC / f, TMP / name / f, crf, vf), sub))


def nframes(p):
    return int(sp.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries",
                       "stream=nb_read_packets", "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True).stdout.strip().strip(","))


nf = dict(zip(files, pool.map(lossless, files)))
print("lossless copy done, frames", sum(nf.values()), flush=True)
ref = total("ref", 18)
sample = files[::6]
ref_s = sum((TMP / "ref" / f).stat().st_size for f in sample)
print("ref MB", ref / 1e6, "source MB", sum((ORIG / f).stat().st_size for f in files) / 1e6, flush=True)
half = "scale=128:128:flags=area"
info = {"ref": dict(crf=18, mb=ref / 1e6, ratio=1.0)}
for name, target, vf in (("q4", 4, None), ("q16", 16, None), ("h4", 4, half)):
    lo, hi = (18, 51) if vf is None else (5, 40)
    for _ in range(7):
        mid = (lo + hi) / 2
        r = ref_s / total("probe", mid, vf, sample)
        print(name, f"crf {mid:.2f} ratio {r:.2f}", flush=True)
        lo, hi = (mid, hi) if r < target else (lo, mid)
    crf = (lo + hi) / 2
    size = total(name, crf, vf)
    info[name] = dict(crf=crf, mb=size / 1e6, ratio=ref / size)
    print(name, info[name], flush=True)
# half resolution: scale back up at near-lossless quality so the trainer sees 256x256 frames
list(pool.map(lambda f: enc(TMP / "h4" / f, TMP / "h4up" / f, 8, "scale=256:256:flags=bicubic"), files))
for name in ("ref", "q4", "q16", "h4"):      # PSNR of one file per version against the source
    f = files[20]; d = TMP / ("h4up" if name == "h4" else name) / f
    e = sp.run(["ffmpeg", "-i", str(d), "-i", str(SRC / f), "-lavfi", "psnr", "-f", "null", "-"], capture_output=True, text=True).stderr
    info[name]["psnr"] = [w for w in e.split() if w.startswith("average:")][-1]
for name in ("ref", "q4", "q16", "h4"):
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    shutil.copytree(TMP / ("h4up" if name == "h4" else name) / "videos", d / "videos")
    os.symlink(ORIG / "data", d / "data"); os.symlink(ORIG / "meta", d / "meta")
    bad = [str(f) for f in files if nframes(d / f) != nf[f]]
    assert not bad, (name, bad)
json.dump(info, open(OUT / "info.json", "w"), indent=1)
print(json.dumps(info, indent=1))
