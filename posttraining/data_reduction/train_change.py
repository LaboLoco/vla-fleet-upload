"""lerobot-train, but images come only from the kept frames listed in change_keep.json (actions stay at full rate)."""
import json
import numpy as np
import lerobot.scripts.lerobot_train as T
KEEP = {int(k): np.array(v) for k, v in json.load(open("/path/to/net27/data_comp/change_keep.json")).items()}
Base = T.EpisodeAwareSampler


class Listed(Base):
    def __init__(self, dataset_from_indices, dataset_to_indices, episode_indices_to_use=None, **kw):
        super().__init__(dataset_from_indices, dataset_to_indices, episode_indices_to_use=episode_indices_to_use, **kw)
        assert not kw.get("drop_n_first_frames") and not kw.get("drop_n_last_frames")
        n = np.diff(self._cum_lengths, prepend=0); starts = np.asarray(dataset_from_indices)
        # the sampler keeps episodes in dataset order, so each start identifies its episode
        eps = np.searchsorted(starts, self._starts); assert (starts[eps] == self._starts).all()
        if episode_indices_to_use is not None: assert sorted(episode_indices_to_use) == eps.tolist()
        self._kept = [KEEP[int(e)] for e in eps]
        assert all(k[0] == 0 and k[-1] < m and (np.diff(k) > 0).all() for k, m in zip(self._kept, n))
        self._cum_lengths = np.cumsum([len(k) for k in self._kept]); self._num_frames = int(self._cum_lengths[-1])
        print(f"CHANGE: training images from {self._num_frames} of {int(n.sum())} frames", flush=True)

    def _frame_index(self, position):
        ep = int(np.searchsorted(self._cum_lengths, position, side="right"))
        first = int(self._cum_lengths[ep - 1]) if ep > 0 else 0
        i = int(self._starts[ep]) + int(self._kept[ep][position - first])
        return i if self._absolute_to_relative is None else self._absolute_to_relative[i]


T.EpisodeAwareSampler = Listed
if __name__ == "__main__":
    T.main()
