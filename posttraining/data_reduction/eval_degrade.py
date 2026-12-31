"""lerobot-eval, but with DEGRADE=half every camera image is scaled down to 128x128 (area) and back up to 256x256
(bicubic) before the policy sees it, as in the training videos of resolution downsampling (without their x264 step)."""
import os
import numpy as np
from PIL import Image
import lerobot.sim.integrations.libero as L
if os.environ.get("DEGRADE") == "half":
    _orig = L.LiberoEnv._format_raw_obs

    def _half(im):
        x = Image.fromarray(np.ascontiguousarray(im)).resize((128, 128), Image.BOX).resize((im.shape[1], im.shape[0]), Image.BICUBIC)
        return np.asarray(x, dtype=im.dtype)

    def _format(self, raw_obs):
        obs = _orig(self, raw_obs)
        obs["pixels"] = {k: _half(v) for k, v in obs["pixels"].items()}
        return obs
    L.LiberoEnv._format_raw_obs = _format
    print("DEGRADE half: test images scaled to 128x128 and back", flush=True)
from lerobot.scripts.lerobot_eval import main
if __name__ == "__main__":
    main()
