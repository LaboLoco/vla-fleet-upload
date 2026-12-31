"""One day of fleet data for a block and what each strategy delivers (newtasks/DESIGN.md).
python nt_deliver.py BLOCK REC_DIR POLICY OUT_JSON      REC_DIR holds the unpacked recordings of the block."""
import json, math, subprocess as sp, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

NT = Path("/path/to/net27/nt"); CAMS = ("observation.images.image", "observation.images.image2")
SUITES = {"libero_object": 20, "libero_spatial": 30}
SWITCH, CUT = 80, 70                          # the expert acts from frame 80; a cut correction starts at frame 70
W = {"success": .15, "failure": 0., "correction": 1.}
ETA, ALPHA, SHARE, ROBOTS = 30., .5, .05, 20


def catalog(b, rec):
    """400 starts, each with its recording without and with the expert."""
    split = json.load(open(NT / "splits.json"))[str(b)]; eps = []
    for s, off in SUITES.items():
        info = {}
        for w in ("none", "80"):
            d = json.load(open(rec / f"b{b}_{s}_{w}" / "eval_info.json"))
            info[w] = {t["task_id"]: {e["episode_ix"]: bool(e["success"]) for e in t["metrics"]["per_episode"]} for t in d["per_task"]}
        for t in range(10):
            for i in range(20):
                e = dict(id=len(eps), suite=s, tid=t, task=off + t, start=i, new=t in split["new_ids"][s])
                for w in ("none", "80"):
                    root = rec / f"b{b}_{s}_{w}" / "recordings" / f"{s}_{t}" / f"b{i // 10}" / f"env_{i % 10}"
                    m = json.load(open(root / "meta" / "info.json")); assert m["total_episodes"] == 1, root
                    e[w] = dict(root=str(root), frames=m["total_frames"], ok=info[w][t][i])
                eps.append(e)
    return eps


def packets(root, cam):
    f = Path(root) / "videos" / cam / "chunk-000" / "file-000.mp4"
    x = sp.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts,size,flags", "-of", "json", str(f)],
               capture_output=True, text=True, check=True).stdout
    return sorted(((int(p["pts"]), int(p["size"]), "K" in p["flags"]) for p in json.loads(x)["packets"]))


def fleet(b, eps):
    """Outcomes, sizes, robots and rates. Uses only the block number as a seed."""
    rng = np.random.default_rng(9000 + b)
    coin = rng.random(len(eps)) < .5
    for e, c in zip(eps, coin):
        e["kind"], use = ("success" if e["none"]["ok"] else "failure"), "none"
        e["asked"] = bool(c and not e["none"]["ok"])
        if e["asked"] and e["80"]["ok"] and e["80"]["frames"] > SWITCH: e["kind"], use = "correction", "80"
        elif e["asked"] and not e["80"]["ok"]: use = "80"
        e["root"], e["frames"], e["rec"] = e[use]["root"], e[use]["frames"], use
    order = rng.permutation(len(eps))
    for j, i in enumerate(order): eps[i]["robot"], eps[i]["time"] = j % ROBOTS, j // ROBOTS
    snr = 15. + rng.uniform(-8, 4, ROBOTS) + rng.normal(0, 5.5, ROBOTS)
    q = np.clip(np.log2(1 + 10 ** (snr / 10)) / math.log2(1 + 10 ** 1.5), .05, 2.)
    rand = rng.permutation(len(eps)); tie = rng.permutation(ROBOTS)
    for e, r in zip(eps, rand): e["rand"] = int(r)

    def size(e):
        a = [packets(e["root"], c) for c in CAMS]
        assert all(len(p) == e["frames"] for p in a), e["root"]
        e["bytes"] = sum(s for p in a for _, s, _ in p)
        if e["kind"] == "correction":
            # a cut video must begin at the start of a video group, so count from the last start up to frame 70
            first = [max(j for j in range(CUT + 1) if p[j][2]) for p in a]; e["cut_from"] = first
            e["cut_bytes"] = sum(s for p, f in zip(a, first) for _, s, _ in p[f:])
    list(ThreadPoolExecutor(8).map(size, eps))
    return q, tie


def upload(eps, q, tie, score, nofail=False, edge=False, cut=False, only=None):
    """score(e, own, fleet_counts, weight) -> value. Returns the uploads in order and the airtime used.
    only: upload only episodes of this kind (the airtime budget still counts all episodes)."""
    N = len({e["task"] for e in eps}); lim = SHARE * sum(e["bytes"] for e in eps) / q.mean()
    left = [[e for e in eps if e["robot"] == r and not (nofail and e["kind"] == "failure") and (only is None or e["kind"] == only)] for r in range(ROBOTS)]
    air, own, tot, out, used = np.zeros(ROBOTS), [{} for _ in range(ROBOTS)], {}, [], 0.
    rank = {int(r): i for i, r in enumerate(tie)}
    sz = lambda e: e["cut_bytes"] if cut and e["kind"] == "correction" else e["bytes"]
    val = lambda r, e: score(e, own[r].get(e["task"], 0.), tot.get(e["task"], 0.))
    while used < lim and any(left):
        heads = {r: max(left[r], key=lambda e: (val(r, e), -e["time"])) for r in range(ROBOTS) if left[r]}
        if edge: r = max(heads, key=lambda r: (val(r, heads[r]) * q[r] / sz(heads[r]), -rank[r]))
        else: r = min(heads, key=lambda r: (air[r], rank[r]))
        e = heads[r]; left[r].remove(e); a = sz(e) / q[r]; air[r] += a; used += a
        # count: 1 per upload for novelty, the outcome weight for the need of a task
        own[r][e["task"]] = own[r].get(e["task"], 0.) + 1.; tot[e["task"]] = tot.get(e["task"], 0.) + W[e["kind"]]
        out.append(dict(id=e["id"], cut=bool(cut and e["kind"] == "correction"), airtime=a))
    return dict(items=out, airtime=used / lim)


def strategies(eps, q, tie):
    nov = lambda n: (1 + n / ETA) ** -ALPHA
    seen, ok = {}, {}
    for e in eps: seen[e["task"]] = seen.get(e["task"], 0) + 1; ok[e["task"]] = ok.get(e["task"], 0) + (e["kind"] == "success")

    def need(e, own, tot):
        k, w = e["task"], W[e["kind"]]; gap = max(0., .95 - ok[k] / seen[k]); f = nov(tot)
        return seen[k] / len(eps) * gap * (f - nov(tot + w)) / f
    rnd = lambda e, o, t: float(e["rand"]); out = lambda e, o, t: W[e["kind"]]; unc = lambda e, o, t: e["u"] * nov(o)
    return {
        "random": upload(eps, q, tie, rnd),
        "uncertainty": upload(eps, q, tie, unc),
        "outcome": upload(eps, q, tie, out, nofail=True),
        "ours": upload(eps, q, tie, out, nofail=True, edge=True, cut=True),
        # added 23 Dec 2026, after the results of blocks 1-6: ours with whole takeovers instead of corrected parts
        "ours_whole": upload(eps, q, tie, out, nofail=True, edge=True),
        # added 24 Dec 2026, after the paper review: event-based selection with a takeover as the event, uplink shared as in `outcome`
        "event_takeover": upload(eps, q, tie, out, only="correction"),
        # compared without training
        "uncertainty_nofail": upload(eps, q, tie, unc, nofail=True),
        "failures_takeovers": upload([e for e in eps if e["kind"] != "success"], q, tie, out),
        "outcome_novelty": upload(eps, q, tie, lambda e, o, t: W[e["kind"]] * nov(o), nofail=True),
        "ours_need": upload(eps, q, tie, need, nofail=True, edge=True, cut=True),
    }


def uncertainty(eps, policy_dir):
    """Spread of 8 sampled action sequences of the base policy at frames 0, 10, ..., 70 of the recording used."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(policy_dir); cfg.device = "cuda"
    pol = get_policy_class(cfg.type).from_pretrained(policy_dir, config=cfg).to("cuda").eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=policy_dir)
    noise = torch.randn(8, cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(0)).cuda()
    pred, real = [], []

    def load(e):
        ds = LeRobotDataset("rec", root=e["root"]); ix = list(range(0, min(SWITCH, e["frames"]), 10)); x = [ds[i] for i in ix]
        return {"observation.images.camera1": torch.stack([v[CAMS[0]] for v in x]), "observation.images.camera2": torch.stack([v[CAMS[1]] for v in x]),
                "observation.state": torch.stack([v["observation.state"] for v in x]), "task": [v["task"] for v in x]}, torch.stack([v["action"] for v in x])
    with ThreadPoolExecutor(6) as ex:
        for n, (e, (x, act)) in enumerate(zip(eps, ex.map(load, eps))):
            m = len(act); y = pre(x)
            y = {k: (v.repeat_interleave(8, 0) if torch.is_tensor(v) and v.shape[:1] == (m,) else v) for k, v in y.items()}
            pol.reset()
            with torch.no_grad(): a = pol.predict_action_chunk(y, noise=noise.repeat(m, 1, 1))
            a = a.reshape(m, 8, *a.shape[1:]); assert a.shape[-1] == 7 and a.shape[2] == 50, a.shape
            e["u"] = float(a.std(1).mean())
            pred.append(post(a[:, :, 0].mean(1)).cpu()); real.append(act)
            if n % 50 == 0: print("uncertainty", n, round(e["u"], 4), flush=True)
    p, r = torch.cat(pred), torch.cat(real)
    c = [round(float(np.corrcoef(p[:, j], r[:, j])[0, 1]), 3) for j in range(7)]
    print("check: correlation of predicted and recorded action at the same frame, per dimension", c, flush=True)
    assert np.mean(c) > .5, "the policy does not see the recordings as it saw the simulator"
    return c


def table(eps, S):
    E = {e["id"]: e for e in eps}; rows = {}
    for k, s in S.items():
        x = [(E[i["id"]], i["cut"]) for i in s["items"]]; n = lambda kind, new=None: sum(e["kind"] == kind and (new is None or e["new"] == new) for e, _ in x)
        rows[k] = dict(uploads=len(x), corr_new=n("correction", True), corr_old=n("correction", False), succ_new=n("success", True), succ_old=n("success", False),
                       fail=n("failure"), new_tasks=len({e["task"] for e, _ in x if e["new"] and e["kind"] != "failure"}),
                       frames=sum(e["frames"] - CUT * c for e, c in x if e["kind"] != "failure"), airtime=round(s["airtime"], 3))
    return rows


def auc(u, y):
    u, y = np.asarray(u), np.asarray(y, bool); return float((u[y][:, None] > u[~y][None]).mean()) if y.any() and not y.all() else None


if __name__ == "__main__":
    b, rec, pol, dst = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    eps = catalog(b, rec); q, tie = fleet(b, eps); corr = uncertainty(eps, pol); S = strategies(eps, q, tie); rows = table(eps, S)
    pool = {g: {k: sum(e["kind"] == k and e["new"] == (g == "new") for e in eps) for k in W} for g in ("new", "old")}
    fail = [not e["none"]["ok"] for e in eps]
    a = {"all": auc([e["u"] for e in eps], fail)} | {g: auc([e["u"] for e in eps if e["new"] == (g == "new")], [f for e, f in zip(eps, fail) if e["new"] == (g == "new")]) for g in ("new", "old")}
    for e in eps:                                   # paths relative to the recordings
        e["root"] = str(Path(e["root"]).relative_to(rec)); e["none"].pop("root"); e["80"].pop("root")
    json.dump(dict(block=b, pool=pool, rates=q.tolist(), auc_failure=a, action_check=corr, table=rows, strategies=S, episodes=eps), open(dst, "w"))
    print("pool", pool, "\nAUC of uncertainty for failed episodes", a)
    for k, r in rows.items(): print(f"{k:20s}", r)
