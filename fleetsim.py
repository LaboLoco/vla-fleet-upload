"""Fleet simulator: robots upload training data to an edge server over a shared uplink.

One run = one method under one configuration.
Units: time in seconds, data in megabits (Mb) unless noted, rates in Mbps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

SUCCESS, FAILURE, TAKEOVER = 0, 1, 2


@dataclass
class Config:
    # fleet and operation
    n_robots: int = 20
    days: float = 2.0
    mode: str = "shift"            # "shift": 8 h work, 16 h idle; "247": 24/7 with charging breaks
    shift_hours: float = 8.0
    charge_every_h: float = 8.0    # 24/7 mode: each robot charges 1 h every 8 h (staggered)
    dt: float = 10.0
    # data
    r_data: float = 25.0           # sensor data rate while working (Mbps)
    r_inf: float = 4.0             # inference uplink per working robot (Mbps), served first
    ep_min: float = 60.0
    ep_max: float = 180.0
    storage_gb: float = 64.0
    summary_mb: float = 0.8        # summary size in megabits (0.1 MB)
    seg_frac: float = 0.35         # takeover segment + context as a fraction of the episode
    clip_s: float = 10.0
    frag_penalty: float = 0.3      # value of a partial episode relative to its share of bytes
    # uplink
    cap: float = 150.0             # cell uplink capacity at reference SNR (Mbps)
    snr_ref_db: float = 15.0
    snr_offset_lo: float = -8.0    # per-robot mean SNR offset range (dB), from position
    snr_offset_hi: float = 4.0
    shadow_sigma: float = 5.5      # dB (3GPP InF range 4-7.2)
    mobile_frac: float = 0.3       # share of mobile robots (others at fixed stations)
    rb: int = 20                   # resource blocks per step
    # situations and learning
    n_sit: int = 200
    n_groups: int = 4
    shared: float = 0.5            # weight of fleet-wide situations vs group-private ones
    zipf: float = 1.1
    unlearnable_frac: float = 0.1
    eta: float = 2.0
    alpha: float = 0.5
    transfer: float = 0.01
    retrain_h: float = 4.0
    recipe: str = "bc"             # "bc" (corrections) or "recap" (advantage-conditioned)
    # Our post-training runs (SmolVLA on LIBERO): fine-tuning on only failures cut success from
    # 58% to 44%; uploading everything (43% failures) cut it to 51%. fail_harm was fit on the first
    # three runs; the five runs of the trajectory type test in Fig. 2 give 57.9% to 44.1% and 50.0%. No run was held out.
    # The harm follows the share of failures in a situation's new data, not their count.
    # Default: the edge trainer drops failures by their outcome label for every method, so
    # failures only waste airtime. With train_on_failures=True it trains on all it receives.
    train_on_failures: bool = False
    fail_harm: float = 0.28        # relative skill loss when a situation's new data is all failures (bc only)
    fail_h0: float = 2.0           # pseudo-count of good episodes: harm = fail_harm * f / (f + g + fail_h0)
    p_takeover: float = 0.5        # share of failures where a human takes over
    # new situations appearing during deployment (e.g., a new product or layout)
    events_per_day: float = 0.0
    event_scope: str = "group"     # "group" or "fleet"
    event_share: float = 0.3       # share of affected robots' episodes from the new situation
    event_base: float = 0.3        # initial skill on a new situation
    recover_thr: float = 0.8       # skill on a new situation that counts as recovered
    # robots with different histories
    join_frac: float = 0.0         # share of robots that join late, with no upload history
    join_day: float = 2.0          # day on which they start working
    move_every_h: float = 0.0      # robots rotate to another group's work area this often (0 = never)
    # scoring rule in ours: after sat_n uploads without visible improvement, cut the value by 90%
    sat_rule: bool = True
    sat_n: float = 8.0
    # when storage is full, evict episodes whose upload has started only if nothing else is left
    # (all methods); uploads can still pause and resume
    protect_started: bool = True
    diag: bool = False             # record how often fleet and per-robot scores agree
    seen_tau_h: float = 6.0        # edge forgets old situation frequencies over this time
    # signals
    id_acc: float = 0.8            # edge situation-identification accuracy
    u_noise: float = 0.15          # noise of the robot's uncertainty signal
    misspec: str = "none"          # edge's assumed weights: "none" or "swap" (assumes the other recipe)
    # compression baseline
    comp_ratio: float = 0.25
    comp_value: float = 0.8
    # robustness checks: true value of a takeover in n_k (bc), and how often a robot takes a
    # success for a failure or the reverse (takeovers are always known)
    w_takeover: float = 1.0
    out_err: float = 0.0
    # robustness checks: true value of a corrected part relative to the whole takeover
    # (the edge still assumes 1), and robots of one group sharing similar SNRs
    cut_value: float = 1.0
    snr_by_group: bool = False
    seed: int = 0


WEIGHTS = {
    "bc": np.array([0.15, 0.0, 1.0]),     # success, failure, takeover
    "recap": np.array([0.3, 0.6, 1.0]),
}


@dataclass
class Method:
    name: str
    admit: str = "all"          # "all" | "trigger" | "nofail" | "takeover"
    unit: str = "episode"       # "episode" | "clip" | "aware" (segment for takeovers under bc)
    prio: str = "fifo"          # fifo | aoi | dual | fleetal | enei | ours | ours_own | ours_noout | oracle | tccn_clip | tccn_ep | trigger
    sched: str = "rr"           # rr | pf | backlog | aoi | value | value_nochan | tccn_add | tccn_ep
    window: str = "always"      # "always" | "idle" (upload only when not working)
    compress: bool = False
    evict: str = "oldest"       # "oldest" | "lowest"
    summaries: bool = False
    sim_max: int = 0            # prio "similar": hold back a situation the robot has sent this many times


METHODS = {
    "all_rr": Method("all_rr"),
    "all_pf": Method("all_pf", sched="pf"),
    "backlog": Method("backlog", sched="backlog"),
    "aoi": Method("aoi", prio="aoi", sched="aoi"),
    "offshift": Method("offshift", sched="pf", window="idle"),
    "compress_pf": Method("compress_pf", sched="pf", compress=True),
    "trigger_pf": Method("trigger_pf", admit="trigger", prio="trigger", sched="pf", evict="lowest"),
    "tccn_clip": Method("tccn_clip", unit="clip", prio="tccn_clip", sched="tccn_add", evict="lowest", summaries=True),
    "tccn_ep": Method("tccn_ep", prio="tccn_ep", sched="tccn_ep", evict="lowest", summaries=True),
    "dual_like": Method("dual_like", prio="dual", sched="rr", evict="lowest"),
    "fleetal_like": Method("fleetal_like", prio="fleetal", sched="rr", evict="lowest", summaries=True),
    "dual_pub": Method("dual_pub", prio="dual_pub", sched="rr", evict="lowest"),
    "fleetal_pub": Method("fleetal_pub", prio="fleetal_pub", sched="rr", evict="lowest", summaries=True),
    "enei_like": Method("enei_like", prio="enei", sched="value", evict="lowest", summaries=True),
    "ours": Method("ours", unit="aware", prio="ours", sched="value", evict="lowest", summaries=True),
    "ours_nofleet": Method("ours_nofleet", unit="aware", prio="ours_own", sched="value", evict="lowest", summaries=True),
    "ours_nooutcome": Method("ours_nooutcome", unit="episode", prio="ours_noout", sched="value", evict="lowest", summaries=True),
    "ours_nochannel": Method("ours_nochannel", unit="aware", prio="ours", sched="value_nochan", evict="lowest", summaries=True),
    "ours_episode": Method("ours_episode", unit="episode", prio="ours", sched="value", evict="lowest", summaries=True),
    "ours_compress": Method("ours_compress", unit="aware", prio="ours", sched="value", evict="lowest", summaries=True, compress=True),
    "oracle": Method("oracle", unit="aware", prio="oracle", sched="value", evict="lowest"),
    # simple versions of the method categories in the paper
    "nofail_pf": Method("nofail_pf", admit="nofail", sched="pf"),
    "takeover_pf": Method("takeover_pf", admit="takeover", sched="pf"),
    "takeover_cut_pf": Method("takeover_cut_pf", admit="takeover", unit="aware", sched="pf"),
    "takeover_cut_comp_pf": Method("takeover_cut_comp_pf", admit="takeover", unit="aware", sched="pf", compress=True),
    "outcome_first_pf": Method("outcome_first_pf", admit="nofail", unit="aware", prio="trigger", sched="pf", evict="lowest"),
    "outcome_first_comp_pf": Method("outcome_first_comp_pf", admit="nofail", unit="aware", prio="trigger", sched="pf", evict="lowest", compress=True),
    "outcome_channel": Method("outcome_channel", admit="nofail", unit="aware", prio="trigger", sched="value", evict="lowest"),
    # without a success check: only takeovers (corrected parts), Eq. (1); every takeover counts as a correction
    "outcome_channel_nolabel": Method("outcome_channel_nolabel", admit="takeover", unit="aware", prio="trigger", sched="value", evict="lowest"),
    # the rule on the robots alone (new-task arm `outcome`): whole trajectories, uplink shared equally
    "outcome_robot": Method("outcome_robot", admit="nofail", unit="episode", prio="trigger", sched="rr", evict="lowest"),
    "outcome_channel_comp": Method("outcome_channel_comp", admit="nofail", unit="aware", prio="trigger", sched="value", evict="lowest", compress=True),
    # the trainer announces what each outcome is worth; "cut": corrected part only, for every trainer
    "trainer_rule": Method("trainer_rule", admit="worth", unit="aware", prio="trigger", sched="value", evict="lowest"),
    "trainer_rule_cut": Method("trainer_rule_cut", admit="worth", unit="cut", prio="trigger", sched="value", evict="lowest"),
    "fixed_whole": Method("fixed_whole", admit="nofail", unit="episode", prio="trigger", sched="value", evict="lowest"),
    "fixed_cut": Method("fixed_cut", admit="nofail", unit="cut", prio="trigger", sched="value", evict="lowest"),
    "rule_episode": Method("rule_episode", admit="nofail", prio="trigger", sched="value", evict="lowest"),
    "rule_nochannel": Method("rule_nochannel", admit="nofail", unit="aware", prio="trigger", sched="value_nochan", evict="lowest"),
    "rule_nooutcome": Method("rule_nooutcome", prio="same", sched="value", evict="oldest"),
    # data selection with one common scheduler (proportional fair), as in the paper
    "dual_pf": Method("dual_pf", prio="dual_pub", sched="pf", evict="lowest"),
    "info_pf": Method("info_pf", prio="enei", sched="pf", evict="lowest", summaries=True),
    "coverage_pf": Method("coverage_pf", prio="coverage", sched="pf", evict="lowest", summaries=True),
    "utility_pf": Method("utility_pf", prio="tccn_ep", sched="pf", evict="lowest", summaries=True),
    "takeover_low": Method("takeover_low", admit="takeover", prio="trigger", sched="pf", evict="lowest"),
    "similar_1": Method("similar_1", prio="similar", sim_max=1, sched="pf", evict="lowest"),
    "similar_10": Method("similar_10", prio="similar", sim_max=10, sched="pf", evict="lowest"),
    "balance_own": Method("balance_own", prio="balance_own", sched="pf", evict="lowest"),
    "coverage": Method("coverage", prio="coverage", sched="value", evict="lowest", summaries=True),
    "coordinated": Method("coordinated", prio="coordinated", sched="pf", evict="lowest", summaries=True),
    "maxweight": Method("maxweight", sched="maxweight"),
}


def zipf_weights(n, s, rng):
    w = 1.0 / np.arange(1, n + 1) ** s
    return rng.permutation(w / w.sum())


class World:
    """Situations, robots, true learning curve and channels."""

    def __init__(self, cfg: Config, rng):
        self.cfg = cfg
        K0, G, N = cfg.n_sit, cfg.n_groups, cfg.n_robots
        n_ev = rng.poisson(cfg.events_per_day * cfg.days)
        self.ev_time = np.sort(rng.uniform(0.25, 0.75, n_ev) * cfg.days * 86400)
        self.ev_group = rng.integers(G, size=n_ev)
        K = K0 + n_ev
        self.K = K
        # half of the situations are fleet-wide, the rest are split among groups
        k_shared = K0 // 2
        shared_w = np.zeros(K)
        shared_w[:k_shared] = zipf_weights(k_shared, cfg.zipf, rng)
        priv = np.array_split(np.arange(k_shared, K0), G)
        self.group_dist = np.zeros((G, K))
        for g in range(G):
            pw = np.zeros(K)
            pw[priv[g]] = zipf_weights(len(priv[g]), cfg.zipf, rng)
            self.group_dist[g] = cfg.shared * shared_w + (1 - cfg.shared) * pw
        self.robot_group = np.arange(N) % G
        self.robot_dist = self.group_dist[self.robot_group]
        self.fleet_dist = self.robot_dist.mean(axis=0)
        self.active = np.ones(N, bool)
        # pretrained skill: common situations start higher
        rank = np.argsort(np.argsort(-self.fleet_dist)) / K
        self.base = 0.4 + 0.5 * (1 - rank) ** 2
        self.ceil = np.full(K, 0.95)
        unl = rng.random(K) < cfg.unlearnable_frac
        unl[K0:] = False
        self.base[K0:] = cfg.event_base
        self.ceil[unl] = self.base[unl]
        self.K0 = K0
        self.unlearnable = unl
        # channels
        self.snr_off = rng.uniform(cfg.snr_offset_lo, cfg.snr_offset_hi, N)
        if cfg.snr_by_group:                     # group 0 gets the lowest SNRs, group G-1 the highest
            order = np.argsort(self.robot_group, kind="stable")
            self.snr_off[order] = np.sort(self.snr_off)
        self.mobile = rng.random(N) < cfg.mobile_frac
        self.shadow = rng.normal(0, cfg.shadow_sigma, N)
        # correlation per step: mobile robots ~1 m/s over 10 m correlation distance;
        # static robots change slowly (people and objects moving, ~10 min)
        self.rho = np.where(self.mobile, math.exp(-cfg.dt * 1.0 / 10.0), math.exp(-cfg.dt / 600.0))

    def apply_event(self, j):
        c = self.cfg
        k = self.K0 + j
        hit = np.ones(c.n_groups, bool) if c.event_scope == "fleet" else np.arange(c.n_groups) == self.ev_group[j]
        self.group_dist[hit] *= (1 - c.event_share)
        self.group_dist[hit, k] += c.event_share
        self.refresh()

    def refresh(self):
        """Robots follow their group's mix; the fleet mix is the mean over active robots."""
        self.robot_dist = self.group_dist[self.robot_group]
        self.fleet_dist = self.robot_dist[self.active].mean(axis=0)

    def skill(self, n, f=None, g=None):
        c = self.cfg
        tot = n.sum()
        eff = n + c.transfer * tot
        s = self.ceil - (self.ceil - self.base) * (1 + eff / c.eta) ** (-c.alpha)
        if f is not None and c.train_on_failures and c.recipe == "bc":
            g = np.zeros_like(f) if g is None else g
            s = s * (1 - c.fail_harm * f / (f + g + c.fail_h0))
        return s

    def step_channel(self, rng):
        c = self.cfg
        self.shadow = self.rho * self.shadow + np.sqrt(1 - self.rho ** 2) * rng.normal(0, c.shadow_sigma, len(self.shadow))
        snr_db = c.snr_ref_db + self.snr_off + self.shadow
        snr = 10 ** (snr_db / 10)
        q = np.log2(1 + snr) / math.log2(1 + 10 ** (c.snr_ref_db / 10))
        return np.clip(q, 0.05, 2.0), snr


class Items:
    """Growable arrays of upload items (episodes, segments or clips)."""

    FIELDS = dict(robot=int, ep=int, k=int, khat=int, out=int, w=float, what=float,
                  size=float, left=float, t_avail=float, t_end=float, u=float, status=int,
                  committed=bool, nclips=int)

    def __init__(self, cap=4096):
        self.n = 0
        self.a = {f: np.zeros(cap, dtype=t) for f, t in self.FIELDS.items()}

    def add(self, **kw):
        if self.n == len(self.a["robot"]):
            for f in self.a:
                self.a[f] = np.concatenate([self.a[f], np.zeros_like(self.a[f])])
        i = self.n
        for f, v in kw.items():
            self.a[f][i] = v
        self.n += 1
        return i


def run(cfg: Config, method: str, record_hourly=True):
    m = METHODS[method]
    rng = np.random.default_rng(cfg.seed)
    world = World(cfg, rng)
    rng_run = np.random.default_rng(cfg.seed + 1000)   # same world for every method
    N, dt = cfg.n_robots, cfg.dt
    K = world.K
    w_true = WEIGHTS[cfg.recipe].copy()
    other = "recap" if cfg.recipe == "bc" else "bc"
    w_hat = WEIGHTS[other].copy() if cfg.misspec == "swap" else w_true.copy()   # the methods' belief
    if cfg.recipe == "bc":
        w_true[TAKEOVER] = cfg.w_takeover
    rng_lab = np.random.default_rng(cfg.seed + 2000)
    T = int(cfg.days * 86400 / dt)

    items = Items()
    queues = [[] for _ in range(N)]
    stor = np.zeros(N)                       # stored megabits per robot
    stor_cap = cfg.storage_gb * 8000.0
    n_true = np.zeros(K)                     # delivered training weight per true situation
    f_true = np.zeros(K)                     # delivered failed episodes per true situation
    g_true = np.zeros(K)                     # delivered successful or taken-over episodes per true situation
    n_hat = np.zeros(K)                      # edge's count per estimated situation (incl. committed)
    n_own = np.zeros((N, K))                 # each robot's own uploaded count (estimated situation)
    c_hat = np.zeros(K)                      # plain episode counts (no outcome weighting), for published baselines
    c_own = np.zeros((N, K))
    c_com = np.zeros(K)                      # plain episode counts incl. uploads in progress
    round_sent = np.zeros(K, bool)           # situations sent by any robot since the last retraining
    ep_clips_done = {}                       # episode -> clips delivered (clip methods)
    # edge's view from summaries
    seen = np.ones(K) * 1e-3
    world.robot_dist = world.robot_dist.copy()
    succ_obs = np.ones(K) * 0.5
    cnt_obs = np.ones(K) * 1.0
    # the same statistics as seen by each robot alone (for robot-local ablations)
    seen_r = np.ones((N, K)) * 1e-3
    succ_r = np.ones((N, K)) * 0.5
    cnt_r = np.ones((N, K)) * 1.0
    LAM = 0.9          # recent outcomes count more (the policy changes after retraining)
    skill_first = None
    # late joiners: the last robot(s) of each group in turn; moves use their own random stream
    n_join = int(round(cfg.join_frac * N))
    joined = n_join == 0
    if n_join:
        world.active[N - n_join:] = False
        world.refresh()
    rng_move = np.random.default_rng(cfg.seed + 2000)
    next_move = cfg.move_every_h * 3600 if cfg.move_every_h > 0 else np.inf
    agree_rho, agree_top = [], []
    gen_out, del_out = np.zeros(3), np.zeros(3)      # episodes generated / delivered by outcome
    deployed = world.skill(n_true, f_true, g_true)
    init_success = float(world.fleet_dist @ deployed)
    init_group = world.group_dist @ deployed     # per work area
    avg_thr = np.ones(N) * 1.0
    delivered_bits = np.zeros(N)
    summary_bits = 0.0
    evicted_bits = 0.0
    evicted_value = 0.0
    wasted_bits = 0.0                        # airtime spent on episodes that were evicted half-sent
    generated_value = 0.0
    inf_miss = 0
    inf_total = 0
    delays = []                              # failure/takeover delivery delays
    tk_delays = []                           # the same for takeovers only (comparable across methods)
    hourly = []
    exp_sum = 0.0
    exp_cnt = 0
    grp_sum = np.zeros(cfg.n_groups)
    grp_cnt = np.zeros(cfg.n_groups)
    ep_counter = 0
    # current episode per robot
    cur_end = np.zeros(N)
    cur_start = np.zeros(N)
    cur_k = np.zeros(N, dtype=int)
    cur_out = np.zeros(N, dtype=int)
    cur_u = np.zeros(N)
    cur_ep = np.full(N, -1)
    charge_phase = rng_run.uniform(0, cfg.charge_every_h * 3600, N)

    def working(t):
        if cfg.mode == "shift":
            return np.full(N, (t % 86400) < cfg.shift_hours * 3600)
        ph = (t + charge_phase) % (cfg.charge_every_h * 3600)
        return ph >= 3600.0

    def unit_weight(out, unit, out_r=None):
        return w_true[out], w_hat[out if out_r is None else out_r]

    def gain_true(k, w):
        n2 = n_true.copy()
        n2[k] += w
        return float(world.fleet_dist @ (world.skill(n2, f_true, g_true) - world.skill(n_true, f_true, g_true)))

    LOSS = np.array([0.1, 0.8, 1.0])

    def gain_hat_vec(kh, w, counts, robots=None):
        if robots is None:
            p = seen[kh] / seen.sum()
            sk = succ_obs[kh] / cnt_obs[kh]
        else:
            p = seen_r[robots, kh] / seen_r[robots].sum(axis=1)
            sk = succ_r[robots, kh] / cnt_r[robots, kh]
        gap = np.maximum(0.0, 0.95 - sk)
        n0 = counts
        if skill_first is not None and cfg.sat_rule:
            sat = (n0 > cfg.sat_n) & (sk < skill_first[kh] + 0.05)
            gap = np.where(sat, gap * 0.1, gap)
        f0 = (1 + n0 / cfg.eta) ** (-cfg.alpha)
        f1 = (1 + (n0 + w) / cfg.eta) ** (-cfg.alpha)
        return p * gap * (f0 - f1) / f0

    def prio_vec(idx):
        """Priority of items idx (higher = upload first)."""
        A = items.a
        if len(idx) == 0:
            return np.zeros(0)
        p = m.prio
        kh = A["khat"][idx]
        if p in ("fifo", "aoi"):
            return -A["t_avail"][idx]
        if p == "same":                         # no information about the episode: oldest first at the robot
            return 1.0 - 1e-9 * A["t_avail"][idx]
        if p == "trigger":
            return A["what"][idx] - 1e-9 * A["t_avail"][idx]
        if p == "tccn_clip":
            return A["u"][idx]
        if p == "tccn_ep":
            return LOSS[A["out"][idx]]
        if p == "dual":
            return A["what"][idx] / (1 + n_own[A["robot"][idx], kh] / cfg.eta) ** cfg.alpha
        if p == "fleetal":
            return A["what"][idx] / (1 + n_hat[kh] / cfg.eta) ** cfg.alpha
        if p == "dual_pub":                     # DUAL as published: uncertainty x novelty vs own uploads
            return np.maximum(A["u"][idx], 0) / (1 + c_own[A["robot"][idx], kh] / cfg.eta) ** cfg.alpha
        if p == "fleetal_pub":                  # Fleet AL as published: uncertainty x novelty vs fleet uploads
            return np.maximum(A["u"][idx], 0) / (1 + c_hat[kh] / cfg.eta) ** cfg.alpha
        if p == "enei":
            return np.maximum(A["u"][idx], 0) * gain_hat_vec(kh, 1.0, n_hat[kh])
        if p == "ours":
            return gain_hat_vec(kh, A["what"][idx], n_hat[kh])
        if p == "ours_own":
            rr = A["robot"][idx]
            return gain_hat_vec(kh, A["what"][idx], n_own[rr, kh], robots=rr)
        if p == "ours_noout":
            return gain_hat_vec(kh, np.maximum(A["u"][idx], 0) * w_hat.max(), c_hat[kh])
        if p == "similar":                      # oldest first among situations not yet sent sim_max times
            held = (c_own[A["robot"][idx], kh] >= m.sim_max) & ~A["committed"][idx]
            return np.where(held, 0.0, 1.0 / (1.0 + A["t_avail"][idx]))
        if p == "balance_own":
            return 1.0 / (1 + c_own[A["robot"][idx], kh])
        if p == "coverage":
            return 1.0 / (1 + c_com[kh] - A["committed"][idx])
        if p == "coordinated":                  # one upload per situation and retraining interval, oldest first
            held = round_sent[kh] & ~A["committed"][idx]
            return np.where(held, 0.0, 1.0 / (1.0 + A["t_avail"][idx]))
        if p == "oracle":
            k = A["k"][idx]
            n0 = n_true[k] + cfg.transfer * n_true.sum()
            g = (world.ceil[k] - world.base[k]) * ((1 + n0 / cfg.eta) ** (-cfg.alpha) - (1 + (n0 + A["w"][idx]) / cfg.eta) ** (-cfg.alpha))
            return world.fleet_dist[k] * g
        raise ValueError(p)

    P = np.zeros(4096)

    def rescore(idx):
        nonlocal P
        if len(P) < items.n:
            P = np.concatenate([P, np.zeros(len(items.a["robot"]) - len(P))])
        if len(idx):
            P[idx] = prio_vec(np.asarray(idx))

    hold_zero = cfg.train_on_failures and m.prio in ("ours", "ours_own", "oracle")
    hold_zero = hold_zero or m.prio in ("similar", "coordinated")
    live = m.prio in ("similar", "coordinated")     # what others just sent must count at once

    def pick_head(r, t):
        q = queues[r]
        if not q:
            return -1, -np.inf
        idx = np.fromiter(q, dtype=int, count=len(q))
        ok = items.a["t_avail"][idx] <= t
        if not ok.any():
            return -1, -np.inf
        idx = idx[ok]
        if live:
            rescore(idx)
        if hold_zero:
            # the trainer uses everything it receives: hold back items judged worthless
            idx = idx[P[idx] > 0]
            if not len(idx):
                return -1, -np.inf
        j = int(np.argmax(P[idx]))
        return int(idx[j]), float(P[idx[j]])

    def deliver(i, t):
        nonlocal evicted_bits
        A = items.a
        A["status"][i] = 1
        r, k, kh, ep = A["robot"][i], A["k"][i], A["khat"][i], A["ep"][i]
        if m.unit == "clip":
            done = ep_clips_done.get(ep, 0) + 1
            ep_clips_done[ep] = done
            nclip = A["nclips"][i]
            share = A["w"][i] / nclip
            add = share * cfg.frag_penalty
            if done == nclip:                       # whole episode now complete: top up
                add += A["w"][i] - A["w"][i] * cfg.frag_penalty
                if A["out"][i] != SUCCESS:
                    delays.append(t - A["t_end"][i])
                if A["out"][i] == TAKEOVER:
                    tk_delays.append(t - A["t_end"][i])
            n_true[k] += add
            if A["out"][i] == FAILURE:
                f_true[k] += 1.0 / nclip
            else:
                g_true[k] += 1.0 / nclip
            n_hat[kh] += A["what"][i] / nclip
            n_own[r, kh] += A["what"][i] / nclip
            c_hat[kh] += 1.0 / nclip
            del_out[A["out"][i]] += 1.0 / nclip
            c_own[r, kh] += 1.0 / nclip
        else:
            n_true[k] += A["w"][i]
            if A["out"][i] == FAILURE:
                f_true[k] += 1.0
            else:
                g_true[k] += 1.0
            if not A["committed"][i]:
                n_hat[kh] += A["what"][i]
            n_own[r, kh] += A["what"][i]
            c_hat[kh] += 1.0
            del_out[A["out"][i]] += 1.0
            c_own[r, kh] += 1.0
            if A["out"][i] != SUCCESS:
                delays.append(t - A["t_end"][i])
            if A["out"][i] == TAKEOVER:
                tk_delays.append(t - A["t_end"][i])

    def add_episode(r, t):
        nonlocal ep_counter, generated_value, evicted_bits, evicted_value, summary_bits, wasted_bits
        k, out, u = cur_k[r], cur_out[r], cur_u[r]
        L = cur_end[r] - cur_start[r]
        size = cfg.r_data * L
        if m.compress:
            size *= cfg.comp_ratio
        kh = k if rng_run.random() < cfg.id_acc else rng_run.integers(K)
        out_r = out                              # the outcome as the robot sees it
        if cfg.out_err > 0 and out != TAKEOVER and rng_lab.random() < cfg.out_err:
            out_r = FAILURE if out == SUCCESS else SUCCESS
        wt, wh = unit_weight(out, m.unit, out_r)
        if m.compress:
            wt *= cfg.comp_value
            wh *= cfg.comp_value
        generated_value += w_true[out]
        gen_out[out] += 1
        ep = ep_counter
        ep_counter += 1
        # edge learns from the summary (all methods' worlds produce the same summaries;
        # only methods with summaries use it)
        seen[kh] += 1
        succ_obs[kh] = LAM * succ_obs[kh] + (out == SUCCESS)
        cnt_obs[kh] = LAM * cnt_obs[kh] + 1
        seen_r[r, kh] += 1
        succ_r[r, kh] = LAM * succ_r[r, kh] + (out == SUCCESS)
        cnt_r[r, kh] = LAM * cnt_r[r, kh] + 1
        if m.summaries:
            summary_bits += cfg.summary_mb
        if m.admit == "trigger" and out_r == SUCCESS:
            return
        if (m.admit == "nofail" and out_r == FAILURE) or (m.admit == "takeover" and out != TAKEOVER):
            return
        if m.admit == "worth" and w_hat[out_r] <= 0:
            return
        new = []
        if m.unit == "clip":
            nclip = max(1, int(round(L / cfg.clip_s)))
            for j in range(nclip):
                new.append(items.add(robot=r, ep=ep, k=k, khat=kh, out=out, w=wt, what=wh,
                                     size=size / nclip, left=size / nclip,
                                     t_avail=cur_start[r] + (j + 1) * cfg.clip_s, t_end=cur_end[r],
                                     u=u, status=0, nclips=nclip))
        else:
            if m.unit == "cut" and out == TAKEOVER:
                size *= cfg.seg_frac
                wt *= cfg.cut_value
            if m.unit == "aware" and cfg.recipe == "bc":
                if out_r == FAILURE:
                    return                          # nothing to learn from a failure under BC
                if out == TAKEOVER:
                    size *= cfg.seg_frac
                    wt *= cfg.cut_value
            new.append(items.add(robot=r, ep=ep, k=k, khat=kh, out=out, w=wt, what=wh,
                                 size=size, left=size, t_avail=cur_end[r], t_end=cur_end[r],
                                 u=u, status=0, nclips=1))
        rescore(new)
        for i in new:
            queues[r].append(i)
            stor[r] += items.a["size"][i]
        # evict when storage is full
        while stor[r] > stor_cap and queues[r]:
            q = queues[r]
            qi = np.fromiter(q, dtype=int, count=len(q))
            if cfg.protect_started:
                fresh = qi[items.a["left"][qi] >= items.a["size"][qi] - 1e-9]
                if len(fresh):
                    qi = fresh
            if m.evict == "oldest":
                j = int(qi[np.argmin(items.a["t_avail"][qi])])
            else:
                rescore(qi)
                j = int(qi[np.argmin(P[qi])])
            items.a["status"][j] = 2
            wasted_bits += items.a["size"][j] - items.a["left"][j]
            evicted_bits += items.a["left"][j]
            evicted_value += items.a["w"][j] / items.a["nclips"][j]
            stor[r] -= items.a["left"][j]
            q.remove(j)

    next_retrain = cfg.retrain_h * 3600
    ev_next = 0
    recover = np.full(len(world.ev_time), np.nan)
    ev24 = np.full(len(world.ev_time), np.nan)      # deployed skill on each new situation 24 h after it appears
    seen_decay = math.exp(-dt / (cfg.seen_tau_h * 3600))
    for step in range(T):
        t = step * dt
        while ev_next < len(world.ev_time) and t >= world.ev_time[ev_next]:
            world.apply_event(ev_next)
            ev_next += 1
        for j in range(ev_next):
            if np.isnan(recover[j]) and deployed[world.K0 + j] >= cfg.recover_thr:
                recover[j] = (t - world.ev_time[j]) / 3600
            if np.isnan(ev24[j]) and t >= world.ev_time[j] + 86400:
                ev24[j] = deployed[world.K0 + j]
        seen *= seen_decay
        seen_r *= seen_decay
        if not joined and t >= cfg.join_day * 86400:
            world.active[:] = True
            world.refresh()
            joined = True
        if t >= next_move:
            world.robot_group = (world.robot_group + rng_move.integers(1, cfg.n_groups)) % cfg.n_groups
            world.refresh()
            next_move += cfg.move_every_h * 3600
        work = working(t) & world.active
        q, snr = world.step_channel(rng_run)
        # episodes: start / finish
        for r in range(N):
            if cur_ep[r] >= 0 and t >= cur_end[r]:
                add_episode(r, t)
                cur_ep[r] = -1
            if work[r] and cur_ep[r] < 0:
                L = rng_run.uniform(cfg.ep_min, cfg.ep_max)
                L = max(dt, round(L / dt) * dt)
                k = rng_run.choice(K, p=world.robot_dist[r])
                p_succ = deployed[k]
                x = rng_run.random()
                out = SUCCESS if x < p_succ else (TAKEOVER if rng_run.random() < cfg.p_takeover else FAILURE)
                cur_start[r], cur_end[r], cur_k[r], cur_out[r] = t, t + L, k, out
                cur_u[r] = (1 - deployed[k]) + rng_run.normal(0, cfg.u_noise)
                cur_ep[r] = 1
        if work.any():
            exp_sum += float((world.robot_dist[work] @ deployed).sum())
            exp_cnt += int(work.sum())
            np.add.at(grp_sum, world.robot_group[work], world.robot_dist[work] @ deployed)
            np.add.at(grp_cnt, world.robot_group[work], 1)
        # inference first
        frac_inf = np.where(work, cfg.r_inf / (cfg.cap * q), 0.0)
        F = frac_inf.sum()
        inf_total += int(work.sum())
        if F > 1.0:
            inf_miss += int(work.sum())
        R = max(0.0, 1.0 - F)
        # summaries cost airtime (approximate with mean channel)
        if m.summaries and summary_bits > 0:
            need = summary_bits / (cfg.cap * q.mean() * dt)
            used = min(R, need)
            R -= used
            summary_bits -= used * cfg.cap * q.mean() * dt
        if step % 6 == 0 and m.prio not in ("fifo", "aoi", "trigger", "same", "tccn_clip", "tccn_ep"):
            pend = [i for qq in queues for i in qq]
            rescore(pend)
            if cfg.diag and step % 360 == 0 and len(pend) > 20:
                ix = np.asarray(pend); kh, w, rr = items.a["khat"][ix], items.a["what"][ix], items.a["robot"][ix]
                vf = gain_hat_vec(kh, w, n_hat[kh]); vo = gain_hat_vec(kh, w, n_own[rr, kh], robots=rr)
                rk = lambda v: np.argsort(np.argsort(v))
                agree_rho.append(np.corrcoef(rk(vf), rk(vo))[0, 1])
                top = max(1, len(ix) // 10)
                agree_top.append(len(set(np.argsort(-vf)[:top]) & set(np.argsort(-vo)[:top])) / top)
        # candidates: robots allowed to upload and with available items
        heads = np.full(N, -1)
        hprio = np.zeros(N)
        for r in range(N):
            if m.window == "idle" and work[r]:
                continue
            heads[r], hprio[r] = pick_head(r, t)
        cand = np.where(heads >= 0)[0]
        alloc = np.zeros(N)
        if len(cand) and R > 0:
            rbshare = R / cfg.rb
            if m.sched == "rr":
                alloc[cand] = R / len(cand)
            else:
                left_need = np.array([items.a["left"][heads[r]] if heads[r] >= 0 else 0 for r in range(N)])
                tmp_thr = avg_thr.copy()
                for _ in range(cfg.rb):
                    best, bm = -1, -np.inf
                    for r in cand:
                        if left_need[r] <= 0:
                            continue
                        if m.sched == "pf":
                            mt = q[r] / tmp_thr[r]
                        elif m.sched == "backlog":
                            mt = stor[r]
                        elif m.sched == "maxweight":
                            mt = q[r] * stor[r]
                        elif m.sched == "aoi":
                            mt = -items.a["t_avail"][heads[r]]
                        elif m.sched == "value":
                            mt = hprio[r] * q[r] / max(items.a["left"][heads[r]], 1e-9)
                        elif m.sched == "value_nochan":
                            mt = hprio[r] / max(items.a["left"][heads[r]], 1e-9)
                        elif m.sched == "tccn_add":
                            mt = hprio[r] - 1.0 / snr[r]
                        elif m.sched == "tccn_ep":
                            mt = math.sqrt(snr[r]) * hprio[r]
                        if mt > bm:
                            best, bm = r, mt
                    if best < 0:
                        break
                    alloc[best] += rbshare
                    bits = rbshare * cfg.cap * q[best] * dt
                    left_need[best] -= bits
                    tmp_thr[best] += bits / dt
        # transmit: each robot sends its head, then the next items in priority order
        thr = np.zeros(N)
        for r in np.where(alloc > 0)[0]:
            budget = alloc[r] * cfg.cap * q[r] * dt
            while budget > 1e-9:
                i = heads[r]
                if i < 0:
                    break
                A = items.a
                if not A["committed"][i] and m.unit != "clip":
                    A["committed"][i] = True
                    n_hat[A["khat"][i]] += A["what"][i]
                    c_com[A["khat"][i]] += 1
                    round_sent[A["khat"][i]] = True
                send = min(budget, A["left"][i])
                A["left"][i] -= send
                budget -= send
                stor[r] -= send
                delivered_bits[r] += send
                thr[r] += send / dt
                if A["left"][i] <= 1e-9:
                    deliver(i, t + dt)
                    queues[r].remove(i)
                    # next head on this robot
                    heads[r], _ = pick_head(r, t)
        avg_thr = 0.95 * avg_thr + 0.05 * np.maximum(thr, 1e-3)
        # retraining
        if t + dt >= next_retrain:
            if skill_first is None:
                skill_first = succ_obs / cnt_obs
            deployed = world.skill(n_true, f_true, g_true)
            next_retrain += cfg.retrain_h * 3600
            round_sent[:] = False
        if record_hourly and step % int(3600 / dt) == 0:
            hourly.append(float(world.fleet_dist @ world.skill(n_true, f_true, g_true)))

    final_skill = world.skill(n_true, f_true, g_true)
    final = float(world.fleet_dist @ final_skill)
    # rare situations: bottom half of the fleet mix by frequency, learnable only
    order = np.argsort(world.fleet_dist)
    rare = order[: K // 2]
    rare = rare[~world.unlearnable[rare]]
    gb = delivered_bits.sum() / 8000.0
    jain = delivered_bits.sum() ** 2 / (N * (delivered_bits ** 2).sum() + 1e-12)
    d = np.array(delays) if delays else np.array([np.nan])
    load = N * cfg.r_data / max(1e-9, cfg.cap - N * cfg.r_inf)
    return dict(
        group_gain=[float(x) for x in grp_sum / np.maximum(grp_cnt, 1) - init_group],
        method=method, experienced=exp_sum / max(exp_cnt, 1), final=final, init=init_success, gain=final - init_success,
        rare=float(final_skill[rare].mean()), rare_init=float(world.skill(np.zeros(K))[rare].mean()),
        gb=gb, gain_per_100gb=(final - init_success) / max(gb, 1e-9) * 100,
        evicted_gb=evicted_bits / 8000.0, evicted_value_share=evicted_value / max(generated_value, 1e-9),
        delay_med_min=float(np.nanmedian(d)) / 60, delay_p90_min=float(np.nanpercentile(d, 90)) / 60,
        n_delivered_fail=int(np.isfinite(d).sum()), jain=float(jain),
        inf_miss=inf_miss / max(inf_total, 1), load=load, hourly=hourly,
        recover_h=float(np.nanmean(np.where(np.isnan(recover), (T * dt - world.ev_time) / 3600, recover))) if len(recover) else np.nan,
        n_events=len(recover),
        wasted_share=float((wasted_bits + sum(items.a["size"][i] - items.a["left"][i] for qq in queues for i in qq))
                           / max(delivered_bits.sum(), 1e-9)),
        tk_delay_med_min=float(np.median(tk_delays)) / 60 if tk_delays else np.nan,
        tk_share=float(del_out[TAKEOVER] / max(gen_out[TAKEOVER], 1)),
        succ_share=float(del_out[SUCCESS] / max(gen_out[SUCCESS], 1)),
        fail_share=float(del_out[FAILURE] / max(gen_out[FAILURE], 1)),
        agree_rho=float(np.mean(agree_rho)) if agree_rho else np.nan,
        agree_top=float(np.mean(agree_top)) if agree_top else np.nan,
        ev_recovered=float(np.mean(~np.isnan(recover))) if len(recover) else np.nan,
        ev_skill24=float(np.nanmean(ev24)) if np.isfinite(ev24).any() else np.nan,
        ev_skill_end=float(final_skill[world.K0:].mean()) if len(recover) else np.nan,
    )


if __name__ == "__main__":
    import sys, time
    cfg = Config(days=float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
    for name in (sys.argv[2:] or ["all_pf", "trigger_pf", "ours", "oracle"]):
        t0 = time.time()
        r = run(cfg, name, record_hourly=False)
        print(f"{name:15s} exp={r['experienced']:.3f} final={r['final']:.3f} gain={r['gain']:+.3f} rare={r['rare']:.3f} "
              f"GB={r['gb']:.0f} evictGB={r['evicted_gb']:.0f} delay_med={r['delay_med_min']:.1f}m "
              f"jain={r['jain']:.2f} load={r['load']:.2f} ({time.time()-t0:.0f}s)")
