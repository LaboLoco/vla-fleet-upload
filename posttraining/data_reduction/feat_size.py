"""Size of SmolVLA's frozen image-encoder output for real LIBERO frames, against the ref video of the same frames."""
import json, lzma
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, resize_with_pad
from common_media import ROOT, decode, episodes, start_frame, video_file, x264_size
torch.set_num_threads(32)
pol = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to("cpu").eval(); vlm = pol.model.vlm_with_expert
m = vlm.get_vlm_model(); enc = [*m.vision_model.parameters(), *m.connector.parameters()]
frozen = not any(p.requires_grad for p in enc); print("image encoder and connector frozen:", frozen, flush=True)
rows = episodes(); keys = sorted({c.split("/")[1] for c in rows[0] if c.startswith("videos/")})
runs = json.load(open(ROOT / "code/comp_runs.json")); eps = next(r for r in runs if r["name"] == "ref_n6_s0")["episodes"][::12]
by = {r["episode_index"]: r for r in rows}
clips, feats = [], []
with torch.inference_mode():
    for e in eps:
        for k in keys:
            s = start_frame(by[e], k); fr = decode(video_file(by[e], k), s, s + by[e]["length"]); clips.append(fr); out = []
            for i in range(0, len(fr), 16):
                x = torch.from_numpy(fr[i:i + 16]).permute(0, 3, 1, 2).float() / 255
                x = resize_with_pad(x, 512, 512, pad_value=0) * 2 - 1
                out.append(vlm.embed_image(x).float().numpy())
            feats.append(np.concatenate(out)); print(e, k, feats[-1].shape, flush=True)
n = sum(len(f) for f in feats); allf = np.concatenate(feats); scale = np.abs(allf).max((0, 1)) / 127
q = [np.round(f / scale).astype(np.int8) for f in feats]
err = float(np.sqrt(((allf - np.concatenate(q) * scale) ** 2).mean() / (allf ** 2).mean()))
xz = lambda b: len(lzma.compress(b, preset=6))
delta = lambda f: np.concatenate([f[:1], np.diff(f, axis=0)])      # int8 wraps around, so this is lossless
# bytes are grouped by feature dimension (and by high/low byte for 16-bit), which compresses better
planes = lambda f: np.moveaxis(f.astype(np.float16), 2, 0).copy().view(np.uint8).reshape(-1, 2).T.tobytes()
pool = ThreadPoolExecutor(32); tot = lambda fn, xs: sum(pool.map(fn, xs)) / n / 1e3
kb = {"ref video": tot(lambda c: x264_size(c, 10), clips),
      "16-bit raw": allf[0].size * 2 / 1e3, "16-bit lossless": tot(lambda f: xz(planes(f)), feats),
      "8-bit raw": allf[0].size / 1e3, "8-bit lossless": tot(lambda f: xz(np.moveaxis(f, 2, 0).tobytes()), q),
      "8-bit lossless, change from previous frame": tot(lambda f: xz(np.moveaxis(delta(f), 2, 0).tobytes()), q)}
res = dict(images=n, episodes=len(eps), shape=list(allf.shape[1:]), encoder_frozen=frozen, rel_rms_error_8bit=err, kb_per_image=kb,
           times_ref={k: v / kb["ref video"] for k, v in kb.items()})
print(json.dumps(res, indent=1)); json.dump(res, open(ROOT / "data_comp/feat_info.json", "w"), indent=1)
