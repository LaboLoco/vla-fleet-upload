"""Half-resolution LIBERO videos as in Fig. 2a (128x128 area, x264 CRF 19.90, back to 256x256 bicubic at CRF 8), decoded from the
AV1 originals with torchcodec. Writes $1/videos and links data and meta to the original dataset."""
import os, sys, subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from torchcodec.decoders import VideoDecoder
ORIG = Path("/path/to/net27/data_libero").resolve(); OUT = Path(sys.argv[1]); TMP = Path(os.environ["SLURM_TMPDIR"]) / "h4small"
CRF_H4 = 19.90234375; GOP = "10"
files = sorted(p.relative_to(ORIG) for p in (ORIG / "videos").rglob("*.mp4"))
X264 = ["-an", "-c:v", "libx264", "-preset", "medium", "-g", GOP, "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-video_track_timescale", "10240", "-threads", "2"]
def one(f):
    d = VideoDecoder(str(ORIG / f), device="cpu", num_ffmpeg_threads=2); n = d.metadata.num_frames
    small = TMP / f; small.parent.mkdir(parents=True, exist_ok=True)
    p = sp.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x256", "-r", "10", "-i", "-",
                  "-vf", "scale=128:128:flags=area", "-crf", f"{CRF_H4:.2f}", *X264, str(small)], stdin=sp.PIPE)
    for a in range(0, n, 500):
        b = d.get_frames_in_range(a, min(n, a + 500))
        assert np.allclose(b.pts_seconds.numpy(), np.arange(a, min(n, a + 500)) / 10, atol=1e-3), f
        p.stdin.write(b.data.permute(0, 2, 3, 1).contiguous().numpy().tobytes())
    p.stdin.close(); assert p.wait() == 0, f
    dst = OUT / f; dst.parent.mkdir(parents=True, exist_ok=True)
    sp.run(["ffmpeg", "-y", "-v", "error", "-i", str(small), "-vf", "scale=256:256:flags=bicubic", "-crf", "8", *X264, str(dst)], check=True)
    m = int(sp.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(dst)],
                   capture_output=True, text=True, check=True).stdout.strip().strip(","))
    assert m == n, (f, m, n)
    return n
tot = sum(ThreadPoolExecutor(int(os.environ.get("NJ", "10"))).map(one, files))
for x in ("data", "meta"): os.symlink(ORIG / x, OUT / x)
print("h4 files", len(files), "frames", tot, flush=True)
