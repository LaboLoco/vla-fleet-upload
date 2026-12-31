"""lerobot keeps smolvla_base's input sizes in the saved settings. Set them to LIBERO's (8-number state, two
cameras), as was done for the base policy on 15 Dec. Weights are not touched. Arg: pretrained_model directory."""
import json, sys
from pathlib import Path
D = Path(sys.argv[1])


def fix(f):
    f["observation.state"]["shape"] = [8]
    f.pop("observation.images.camera3", None)


c = json.load(open(D / "config.json")); fix(c["input_features"]); json.dump(c, open(D / "config.json", "w"), indent=4)
p = json.load(open(D / "policy_preprocessor.json")); n = 0
for s in p["steps"]:
    if s.get("registry_name") == "normalizer_processor":
        fix(s["config"]["features"]); n += 1
assert n == 1
json.dump(p, open(D / "policy_preprocessor.json", "w"), indent=2)
t = json.load(open(D / "train_config.json")); fix(t["policy"]["input_features"]); json.dump(t, open(D / "train_config.json", "w"), indent=4)
print("checkpoint settings fixed")
