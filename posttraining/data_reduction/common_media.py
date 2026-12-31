"""Shared helpers: episode positions in the LIBERO videos, decoding, and x264 size."""
import glob, os, subprocess as sp, tempfile
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder
ROOT = Path("/path/to/net27"); ORIG = (ROOT / "data_libero").resolve()


def episodes():
    """Rows of the episode table (dicts), with the columns that locate each episode in its video files."""
    rows = []
    for f in sorted(glob.glob(str(ORIG / "meta/episodes/*/*.parquet"))):
        t = pq.read_table(f); cols = [c for c in t.column_names if c.startswith("videos/") or c in ("episode_index", "length", "tasks")]
        rows += t.select(cols).to_pylist()
    return rows


def video_file(row, key):
    return ORIG / f"videos/{key}/chunk-{row[f'videos/{key}/chunk_index']:03d}/file-{row[f'videos/{key}/file_index']:03d}.mp4"


def start_frame(row, key):
    return round(row[f"videos/{key}/from_timestamp"] * 10)


def decode(path, a=0, b=None):
    d = VideoDecoder(str(path), device="cpu", num_ffmpeg_threads=2); b = d.metadata.num_frames if b is None else b
    return np.concatenate([d.get_frames_in_range(i, min(b, i + 500)).data.permute(0, 2, 3, 1).numpy() for i in range(a, b, 500)])


def x264_size(frames, gop, crf=18):
    """Bytes of the frames as H.264. Always labelled 10 fps: x264 changes quality with the frame rate at a fixed CRF."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=os.environ["SLURM_TMPDIR"]) as t:
        sp.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x256", "-r", "10", "-i", "-",
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-g", str(gop), "-pix_fmt", "yuv420p", "-threads", "2", t.name],
               input=np.ascontiguousarray(frames).data, check=True)
        return os.path.getsize(t.name)
