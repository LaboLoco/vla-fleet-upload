"""lerobot-eval, but environment i of a task begins at starting position i + INIT_OFFSET."""
import os
from functools import partial
import lerobot.sim.integrations.libero as L
OFF = int(os.environ["INIT_OFFSET"])
_orig = L._make_env_fns


def shifted(*a, **k):
    # the index is bound here, in the main process, so it also reaches the worker processes
    fns = [partial(f.func, f.args[0] + OFF, *f.args[1:], **f.keywords) for f in _orig(*a, **k)]
    ids = [f().init_state_id for f in fns]
    n = len(fns)
    assert ids == list(range(OFF, OFF + n)), ids
    print("STARTS", k.get("suite_name"), k.get("task_id"), "first batch", ids, "then +", n, flush=True)
    return fns


L._make_env_fns = shifted
from lerobot.scripts.lerobot_eval import main
if __name__ == "__main__":
    main()
