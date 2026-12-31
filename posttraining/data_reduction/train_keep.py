"""lerobot-train, but images come only from every KEEP-th frame of each episode (actions stay at full rate)."""
import os
import numpy as np
import lerobot.scripts.lerobot_train as T
K = int(os.environ["KEEP"]); Base = T.EpisodeAwareSampler


class EveryKth(Base):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        assert not kw.get("drop_n_first_frames") and not kw.get("drop_n_last_frames")
        n = np.diff(self._cum_lengths, prepend=0); kept = -(-n // K)          # frames 0, K, 2K, ... of each episode
        self._cum_lengths = np.cumsum(kept); self._num_frames = int(kept.sum())
        print(f"KEEP={K}: training images from {self._num_frames} of {int(n.sum())} frames", flush=True)

    def _frame_index(self, position):
        ep = int(np.searchsorted(self._cum_lengths, position, side="right"))
        first = int(self._cum_lengths[ep - 1]) if ep > 0 else 0
        i = int(self._starts[ep]) + (position - first) * K
        return i if self._absolute_to_relative is None else self._absolute_to_relative[i]


T.EpisodeAwareSampler = EveryKth
if __name__ == "__main__":
    T.main()
