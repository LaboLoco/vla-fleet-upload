# What does 4x compression cost in training? (written before any result, 18 Dec 2026)

Why: the fleet simulator assumes that an episode compressed 4x keeps 80% of its training value
(`comp_value`), and that the learning-curve scale is 30 episodes (`eta`). Neither was measured.

Why not add compressed data to the base policy: added good data did not raise success in the earlier
LIBERO runs, so a loss from compressing it could not be seen. Here all demonstrations are compressed.

Training: SmolVLA from smolvla_base, 10,000 steps, batch 32 (same as the base policy), on LIBERO
demonstrations from 20 tasks (libero_object, libero_spatial), n per task.
Evaluation: 20 episodes per task (400), clean camera images, evaluation seed 5000.

Videos: every version is H.264, one keyframe per second, re-encoded from lerobot/libero.
- ref: CRF 18 (near lossless)
- q4:  full resolution, CRF chosen so total size is 1/4 of ref
- q16: full resolution, 1/16 of ref
- h4:  half resolution (128x128), 1/4 of ref, scaled back up after decoding
States and actions are not compressed (they are a negligible share of the data).

Runs (29): ref/q4/q16/h4 at n=6 per task (120 demos) with 5 seeds each; ref at n=3, 12, 24
(60, 240, 480 demos) with 3 seeds each. A seed sets both the training seed and which demos are
drawn; the same seed uses the same demos in every version, so versions are compared in pairs.

Analysis fixed in advance:
1. Paired difference in success, version minus ref at 120 demos, with a 95% t interval over 5 seeds.
2. Value kept = the number of ref demos that gives the same success, read from the ref size curve
   (interpolated linearly in log2 demos), divided by 120. Interval by bootstrap over seeds.
3. If success does not rise with the number of ref demos, value kept is not identified, and we say so.
All runs are reported. No seeds are added after looking at the results.

# Addition: dropping frames, and sending features (written 18 Dec 2026, before any training result)

When this was written, no run above had started, so nothing here was chosen after seeing a result.

## Dropping frames (5 runs, `drop`)
The robot sends every k-th camera frame of each episode and all states and actions. The trainer then
draws its images only from the kept frames, and each image still has its full-rate sequence of future
actions. Kept frames have the reference quality (CRF 18); they are read from the ref videos.
Same demos (n=6 per task), seeds 0-4, steps, batch and evaluation as ref, so it is paired with ref.

Choice of k, by size only: re-encode the kept frames at CRF 18 for k = 2, 3, 4, 5, 6, 8, 10, 12, 15
with a keyframe every 10 kept frames (the ref has one every 10 frames). Take the smallest k whose
total size is at most 1/4 of ref. If none reaches 1/4, take k = 15 and report its real size. Sizes with
a keyframe every second are reported as well, since that choice changes how much is saved.

Analysis: the same as 1-3 above. The comparison of interest is drop against q4 and h4, which have
about the same size; we report these paired differences with their intervals.

## Sending features (no training)
The vision encoder of SmolVLA is frozen in all our runs, so a feature of sufficient precision carries
the same information to the trainer as the image. Only the size is measured: the encoder output for
real LIBERO frames, as 16-bit and 8-bit numbers, raw and after lossless compression (also of the change
from the previous frame), against the ref video of the same frames. This does not measure training
value at 8 bits, and it holds for this encoder and for 256x256 cameras.

Result of the size step (18 Dec, before any training): every 6th frame is 4.5 times smaller than ref
with a keyframe every 10 kept frames, and 3.2 times smaller with a keyframe every second. So k = 6.

# Addition: keeping the frames that change most, and lossless video (written 19 Dec 2026, before any of these results)

At this point 31 of the 34 runs above were done and had been looked at (ref, q4, q16, h4; every-6th-frame
seeds 0-2). Nothing below had been run.

## Frames that change most (5 runs, `change`)
Question: at the same size, is choosing frames by visual change better than keeping every 6th frame?
Rule: keep the first frame of an episode, then keep a frame when it differs from the last kept frame by more
than a threshold. Difference = mean absolute difference of 64x64 gray images, averaged over both cameras.
One threshold for all episodes, so episodes with more motion keep more frames. This is the simple form of
change-based filtering (as in on-camera frame filtering); it does not look at actions or robot state.
Choice of threshold, by size only: thresholds that keep 1/5 to 1/16 of the frames are encoded like `drop`
(CRF 18, keyframe every 10 kept frames, all episodes) and the one whose size is closest to that of every 6th
frame (4.49 times smaller than ref) is used. The real size is reported.
Training: same demos (n=6 per task), seeds 0-4, steps, batch and evaluation as ref and drop.
Analysis: paired differences change - drop6 (the comparison of interest) and change - ref, with 95% t
intervals over the 5 seeds. All runs are reported and no seeds are added later.

## Lossless video (no training)
Training value is unchanged by definition, so only size is measured: the decoded frames as lossless H.264
(RGB, keyframe every 10 frames) and FFV1, against raw RGB and against ref. The LIBERO videos had been
compressed before we got them, so their frames are smoother than camera output, and real cameras would
probably save less.

# Addition: how the fleet results depend on the value a compressed episode keeps (written 20 Dec 2026)

Written when 38 of 39 training runs had been seen or were about to finish, and before any simulation below.
Rule 3 above says that if success does not rise with the number of demos, the value kept is not identified. In
that case the assumed 80% cannot be replaced by a measured number, so we vary it: 20, 40, 60, 80 and 100%,
at 4x compression, on the two networks (300 Mbps with 8-hour shifts; tight), for both trainers, seeds 0-2.
We report, for each strategy that compresses, the value kept at which it does as well as the same strategy without
compression (linear interpolation between tested values), and all results.

Repeat run: ref_n6_s0, finished on Fir with 60.0%, was trained again on Nibi to compare the clusters: 60.25%.
It is not used in the analysis. ref_n12_s2, drop6 seeds 3-4 and all change runs were trained on Nibi.
