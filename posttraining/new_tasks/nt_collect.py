"""Collect LIBERO rollouts of a base policy, optionally with an expert taking over.

Runs lerobot-eval with recording on, but swaps in a policy that acts with the base
policy until step --switch_at and then hands control to the expert policy (a
simulated human takeover). Writes the recorded LeRobotDataset(s) plus
takeover_log.json: one entry per episode with the step where the expert took over.
"""
import json
import sys
from pathlib import Path

import torch

import lerobot.configs.video as V

# The ffmpeg on Fir has no AV1 encoder: record with H.264 instead.
def _h264(cls):
    init = cls.__init__
    def new_init(self, *a, **k):
        k.setdefault("vcodec", "h264")
        k.setdefault("crf", 18)   # same quality as the reference demonstrations
        k.setdefault("g", 10)
        init(self, *a, **k)
    cls.__init__ = new_init
for _c in (V.VideoEncoderConfig, V.RGBEncoderConfig):
    _h264(_c)

import lerobot.scripts.lerobot_eval as E
from lerobot.policies import make_policy as _make_policy
from lerobot.configs.policies import PreTrainedConfig

LOG = []
CUR = {}


def make_switch(base, expert, switch_at):
    """Patch the base policy in place: it acts until switch_at, then the expert acts."""
    st = {"t": 0}
    base_select, base_reset = base.select_action, base.reset

    def reset():
        if st["t"] > 0:
            LOG.append({"steps": st["t"], "switched_at": switch_at if st["t"] > switch_at else None})
        st["t"] = 0
        base_reset()
        if expert is not None:
            expert.reset()

    def select_action(obs, *a, **k):
        st["t"] += 1
        if expert is not None and st["t"] > switch_at:
            return expert.select_action(obs, *a, **k)
        return base_select(obs, *a, **k)

    base.reset, base.select_action = reset, select_action
    CUR["st"] = st
    CUR["switch_at"] = switch_at
    return base


def main():
    argv = sys.argv[1:]
    expert_path = None
    switch_at = 10**9
    rest = []
    for a in argv:
        if a.startswith("--expert_path="):
            expert_path = a.split("=", 1)[1]
        elif a.startswith("--switch_at="):
            switch_at = int(a.split("=", 1)[1])
        elif a == "--fixed_init":
            # every sub-env replays its own initial state (several robots repeating the same case)
            import lerobot.sim.integrations.libero as L
            _li = L.LiberoEnv.__init__
            def _fixed(self, *aa, **kk):
                _li(self, *aa, **kk)
                self._reset_stride = 0
            L.LiberoEnv.__init__ = _fixed
        elif a.startswith("--log_path="):
            log_path = a.split("=", 1)[1]
        else:
            rest.append(a)
    sys.argv = [sys.argv[0]] + rest

    def make_policy(cfg, env_cfg=None, rename_map=None, **kw):
        base = _make_policy(cfg=cfg, env_cfg=env_cfg, rename_map=rename_map, **kw)
        expert = None
        if expert_path:
            ecfg = PreTrainedConfig.from_pretrained(expert_path)
            ecfg.pretrained_path = expert_path
            ecfg.device = cfg.device
            expert = _make_policy(cfg=ecfg, env_cfg=env_cfg, rename_map=rename_map, **kw).eval()
        return make_switch(base, expert, switch_at)

    E.make_policy = make_policy

    # lerobot creates recordings/<task>/env_i once per batch, so a second batch collides:
    # give every batch of a task its own subfolder b<k>.
    _rollout, cnt = E.rollout, {}
    def rollout(*a, recording_dir=None, **k):
        if recording_dir is not None:
            n = cnt.get(str(recording_dir), 0)
            cnt[str(recording_dir)] = n + 1
            recording_dir = Path(recording_dir) / f"b{n}"
        return _rollout(*a, recording_dir=recording_dir, **k)
    E.rollout = rollout
    try:
        E.main()
    finally:
        st = CUR.get("st")
        if st is not None and st["t"] > 0:
            LOG.append({"steps": st["t"], "switched_at": CUR["switch_at"] if st["t"] > CUR["switch_at"] else None})
        Path(log_path).write_text(json.dumps(LOG))


if __name__ == "__main__":
    main()
