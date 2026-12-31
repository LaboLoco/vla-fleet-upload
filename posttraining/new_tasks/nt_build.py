"""Training set of a block: all reference demonstrations, unchanged, plus every episode that a trained arm receives.
python nt_build.py DELIVERY_JSON REC_DIR WORK_DIR   -> WORK_DIR/merged and WORK_DIR/arms.json (episode numbers per arm)"""
import json, os, shutil, sys
from pathlib import Path
import numpy as np, torch
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.aggregate import aggregate_datasets
REF = Path("/path/to/net27/data_comp/ref"); CUT = 70
KEEP = ["observation.images.image", "observation.images.image2", "observation.state", "action"]
D = json.load(open(sys.argv[1])); REC, WORK = Path(sys.argv[2]), Path(sys.argv[3]); E = {e["id"]: e for e in D["episodes"]}
base = json.load(open("/path/to/net27/nt/splits.json"))[str(D["block"])]["base"]
got = {k: [(i["id"], i["cut"]) for i in D["strategies"][k]["items"]] for k in ("random", "uncertainty", "outcome", "ours", "ours_whole", "event_takeover") if k in D["strategies"]}
ok = lambda x: [i for i in x if E[i[0]]["kind"] != "failure"]
arms = {"random_all": got["random"], "random_drop": ok(got["random"]), "uncertainty": ok(got["uncertainty"]), "outcome": ok(got["outcome"]), "ours": ok(got["ours"]), "ours_whole": ok(got["ours_whole"])}
if "event_takeover" in got: arms["event_takeover"] = ok(got["event_takeover"])
union = sorted({i for x in arms.values() for i in x})
if os.environ.get("LIMIT"): union = union[:int(os.environ["LIMIT"])]; arms = {k: [i for i in v if i in union] for k, v in arms.items()}      # quick test only
ref = LeRobotDataset("lerobot/libero", root=str(REF)); n_ref = ref.meta.total_episodes
dst = LeRobotDataset.create(repo_id="added", fps=int(ref.meta.fps), robot_type=ref.meta.robot_type, features={k: v for k, v in ref.meta.features.items() if k in KEEP},
                            root=str(WORK / "added"), use_videos=True, rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=10, g=10))
for i, cut in union:
    ds = LeRobotDataset("rec", root=str(REC / E[i]["root"])); assert len(ds) == E[i]["frames"]
    for j in range(CUT if cut else 0, len(ds)):
        x = ds[j]
        dst.add_frame({k: (x[k].permute(1, 2, 0).clamp(0, 1) * 255).round().to(torch.uint8).numpy() if "images" in k else x[k].numpy().astype(np.float32) for k in KEEP} | {"task": x["task"]})
    dst.save_episode()
dst.finalize()
# the reference videos were stored again as H.264, but their metadata still says AV1: correct the label in a copy
R2 = WORK / "ref"; R2.mkdir(); shutil.copytree(REF / "meta", R2 / "meta")
for f in [R2, *R2.rglob("*")]: f.chmod(f.stat().st_mode | 0o200)      # the reference files are read-only
for d in ("data", "videos"): (R2 / d).symlink_to(REF / d)
info = json.load(open(R2 / "meta" / "info.json"))
for f in info["features"].values():
    if f["dtype"] == "video": assert f["info"]["video.codec"] == "av1"; f["info"]["video.codec"] = "h264"
json.dump(info, open(R2 / "meta" / "info.json", "w"), indent=1)
# the episode table of the reference has no columns for its own file (there is one file) and for the task sentence
import pandas as pd
tb = list((R2 / "meta" / "episodes").rglob("*.parquet")); assert len(tb) == 1 and tb[0].parent.name == "chunk-000" and tb[0].name == "file-000.parquet"
t = pd.read_parquet(tb[0]); assert not {"meta/episodes/chunk_index", "tasks"} & set(t.columns)
name = {int(v): k for k, v in ref.meta.tasks["task_index"].items()}
ep = pd.concat(pd.read_parquet(f, columns=["episode_index", "task_index"]).drop_duplicates() for f in sorted((REF / "data").rglob("*.parquet")))
assert ep.episode_index.is_unique; ep = ep.set_index("episode_index").task_index
t["tasks"] = [[name[int(ep[e])]] for e in t.episode_index]; t["meta/episodes/chunk_index"] = 0; t["meta/episodes/file_index"] = 0
t.to_parquet(tb[0])
aggregate_datasets(["ref", "added"], "merged", roots=[R2, WORK / "added"], aggr_root=WORK / "merged", concatenate_videos=False, concatenate_data=False)
shutil.copy(REF / "meta" / "stats.json", WORK / "merged" / "meta" / "stats.json")
index = {u: n_ref + j for j, u in enumerate(union)}
out = {k: sorted(base + [index[i] for i in v]) for k, v in arms.items()}
json.dump(out, open(WORK / "arms.json", "w"))
# checks: the base demonstrations are identical, the added episodes match their recordings
m = LeRobotDataset("merged", root=str(WORK / "merged")); assert m.meta.total_episodes == n_ref + len(union) and m.meta.total_tasks == 40
fr = lambda d, e: int(d.meta.episodes["dataset_from_index"][e]); to = lambda d, e: int(d.meta.episodes["dataset_to_index"][e])
for e in base[::8]:
    a, b = fr(ref, e), fr(m, e); assert to(ref, e) - a == to(m, e) - b
    for o in (0, (to(ref, e) - a) // 2, to(ref, e) - a - 1):
        x, y = ref[a + o], m[b + o]; assert x["task"] == y["task"] and all(torch.equal(x[k], y[k]) for k in KEEP), (e, o)
err = []
for u, e in list(index.items()):
    ds = LeRobotDataset("rec", root=str(REC / E[u[0]]["root"])); s = CUT if u[1] else 0; b = fr(m, e); n = to(m, e) - b; assert n == len(ds) - s
    for o in (0, n // 2, n - 1):
        x, y = ds[s + o], m[b + o]; assert x["task"] == y["task"] and torch.allclose(x["action"], y["action"]) and torch.allclose(x["observation.state"], y["observation.state"])
        err += [float((x[k] - y[k]).pow(2).mean()) for k in KEEP[:2]]
print("added", len(union), "episodes; arms", {k: len(v) - len(base) for k, v in out.items()}, "; PSNR of added frames against the recording: mean %.1f, lowest %.1f dB" % (-10 * np.log10(np.mean(err)), -10 * np.log10(np.max(err))))
