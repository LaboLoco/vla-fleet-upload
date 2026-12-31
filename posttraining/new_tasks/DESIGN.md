# Does selected upload help in real training when robots meet new tasks?
Written 19 Dec 2026, before any run of this experiment. Revised once after an independent review
(changes listed at the end). Approved 19 Dec; the first check was then submitted.

## Why
Our real training so far shows that failures harm the policy (58.0% to 44.4%), but not that good
uploaded data helps. The simulator assumes that it does. In those runs the base policy had already seen
every task, so there may have been little left to gain. Here it has never seen half of the tasks, and
we train it on the data that each strategy would deliver.

## Setup
One block is one complete repetition, from task split to evaluation. There are 6 blocks, fixed now.
1. Split the 20 LIBERO tasks at random into 10 old and 10 new, with 5 from each suite in both halves.
2. Train a base policy from smolvla_base on 12 demonstrations of each old task (120, 10,000 steps).
3. Run it from starts 0-19 of each task (400 episodes), and again from the same starts with the expert
   policy taking over at step 80.
4. Build one day of fleet data. An episode that succeeds is a success. An episode that fails becomes a
   takeover with probability 0.5 (the simulator's value) and is replaced by the recording with the
   expert from the same start. If the expert also fails, it counts as a failure. The 400 episodes are
   assigned at random to 20 robots, 20 each.
5. Each robot gets an uplink rate from the simulator's channel model. All strategies share the same
   total airtime: the time needed to send 5% of the data at the average rate. In the strategies without
   an edge scheduler, the robot with the least airtime so far always sends next. Uploading stops when
   the total is spent, and the last upload is completed. Actual airtime is reported.
6. Each strategy picks from the same 400 episodes, using their real video sizes.
7. Fine-tune the base policy for 3,000 steps on its 120 demonstrations plus the delivered data. All
   arms in a block share the base policy, training seed and number of steps.
8. Evaluate from starts 20-49, which are never used to record data: 30 episodes per new task and 15 per
   old task (450 in total).

## Trained arms (7 per block, 42 runs)
| Arm | What is delivered | Trainer |
|---|---|---|
| none | nothing | - |
| demos | 5 expert demonstrations per new task; positive control, not limited by the uplink | uses all |
| random-all | random order | uses all |
| random-drop | the same data as random-all | drops failures |
| uncertainty | each robot ranks by model uncertainty x novelty (inspired by DUAL) | drops failures |
| outcome | each robot ranks by outcome x novelty, whole episodes | drops failures |
| ours | the edge ranks by outcome, need of the task and channel; only the corrected part of takeovers | drops failures |

Parameters are those of the reported simulations: outcome weights .15 / 0 / 1 for success / failure /
takeover, eta = 30, alpha = .5, and the rule that cuts the value of a task after 8 uploads without
improvement (it cannot act here, since the policy is not retrained during the upload).
Uncertainty is measured on the real base policy as the spread of 8 sampled action sequences, at every
10th frame of the first 80 frames of each episode, so it never sees frames of the expert.
The edge knows the task of each episode from its instruction text.

## Compared without training
The delivery table gives, for every strategy, the corrections, successes and failures it sends for new
and old tasks, and how many new tasks it covers. It also includes:
- uploading failures and takeovers (takeovers first). With this little airtime it sends almost no
  failures, so it would train on nearly the same data as `outcome`;
- uncertainty after failures are removed on the robot.
We also report how well uncertainty separates successful from unsuccessful episodes. We do not report
it for failures against corrections, because step 4 decides between them mostly by chance.

## Analysis
Primary measure: success on the 10 new tasks. Success on the old tasks and on all 20 is always shown
next to it, because our score favors tasks with low success.
Differences are taken within a block, with a 95% t interval over the 6 blocks.
Main comparisons, with Holm's correction over the three:
1. outcome - none: does selected upload help?
2. outcome - random-drop: is it better than ignoring data value? (same units, airtime rule, trainer)
3. outcome - uncertainty: does uncertainty without the outcome label waste airtime?
`outcome` is used here because it differs from the other arms in the ranking only.
Reported with intervals but without a claim of significance:
- ours - outcome, ours - none. This is the full system against a robot-only one, and it mixes cutting,
  the choice between robots and the channel. The clips of `ours` start at step 70, so they never show
  how a new task begins, and it may do worse for this reason.
- random-all - random-drop (harm from failures).
A difference that is not significant is reported as not resolved, with its interval.

Precision: paired differences between seeds in our earlier runs had a standard deviation of 5 to 8
points. With 6 blocks, the strictest of the three tests has 80% power for a difference of about 9
points (SD 5) or 13 (SD 7). Smaller differences will not be resolved.

## Order of work and stop rule
1. Block 1: base policy, recording, and the delivery table. Check the success of the base policy on new
   tasks and how often the expert rescues an episode, and report both.
2. Block 1: `none` and `demos` only. On new tasks, if demos is 10 points or more above none, continue.
   If it is less than 5, stop and report that this setup cannot show a benefit. In between, run the same
   two arms of block 2 and continue if the average is at least 7.5.
3. All remaining runs. Their results are analyzed together, when all are complete.
The stop rule uses no comparison between strategies. It makes `none` in block 1 look slightly low, by
1 to 2 points when the true gain is 10 to 15, and we will say so.

## Expected deliveries (calculated before recording, averages of 300 simulated blocks)
Assumes 5% success on new tasks, 62% on old tasks, and that the expert rescues 56% of takeovers.
Pool: 400 episodes with 52 corrections on new tasks, 21 on old tasks, 135 successes, 191 failures.

| Strategy | Corrections new / old | Successes | Failures | Frames the trainer uses |
|---|---|---|---|---|
| random (drop) | 2 / 1 | 5 | 7 | 1,100 |
| uncertainty | 4 / 0 | 1 | 10 | 600 |
| uncertainty, failures removed | 19 / 1 | 5 | 0 | 3,500 |
| failures and takeovers | 16 / 6 | 0 | 1 | 3,200 |
| outcome | 16 / 7 | 1 | 0 | 3,400 |
| ours | 45 / 11 | 0 | 0 | 4,100 |

That `outcome` and `ours` deliver more corrections is expected from how they rank. What the training
tests is whether 16 to 45 corrections are enough to improve the policy on new tasks.

## Rules
All runs are reported, including null and negative results. No blocks, arms or steps are added after
seeing results. A run that crashes is repeated unchanged. If time runs out, complete blocks are
reported and the missing ones are named.

## Cost
42 fine-tuning runs of about 1.6 hours, 6 base policies of about 1.1 hours and 12 recordings of about
1.4 hours, so roughly 90 GPU hours, plus queueing.

## What it will not show
One model, one simulated benchmark, one upload round and one level of airtime. An expert policy takes
the place of a person and always takes over at step 80. The published method is our simplified version.
The edge knows the task exactly. We do not know which starts the expert policy was trained on.

## Changed after the review
- Cut the two failure-triggered arms, which nearly duplicated others, and a second stage at 25% airtime.
- Replaced equal airtime per robot by a shared total. The first rule gave some strategies up to 1.9
  times the planned airtime and `ours` 1.0.
- Compared `outcome` instead of `ours` with the baselines, so that only the ranking differs.
- Dropped a measure that would have made uncertainty look like a coin flip by construction.
- Raised the blocks from 5 to 6, softened the stop rule, and stated all parameters.

## Notes on the build (19 Dec, before any result)
- The simulator and the dataset number the tasks differently (18 of 20 differ). Tasks are matched by
  their sentence (`env_to_dataset.json`). Splits are drawn in dataset numbers and translated.
- All video, including the recordings, uses the near-lossless setting of the compression experiment
  (H.264, CRF 18), since we found that video quality affects training.
- In block 1, recording runs at the same time as `none` and `demos`, to save time. The stop rule is
  unchanged.

## Result of the first check (block 1, 20 Dec 2026, run on Nibi)
- Base policy, starts 0-19: 6.0% on new tasks (12 of 200, all on one task), 61.0% on old tasks.
- The expert rescues 55 of 188 failed episodes on new tasks (29%) and 39 of 78 on old tasks (50%). The plan
  assumed 56%. On three new spatial tasks it rescues none, so those tasks can receive no corrections.
- New tasks, starts 20-49: none 4.3%, demos 43.0% (300 episodes each). Old tasks: 66.7% and 64.0% (150 each).
- demos - none = +38.7 points on new tasks, above the 10 of the stop rule, so the rule says to continue.

## Fixed before the full test (21 Dec, before computing what any strategy delivers)
The full test was approved on 21 Dec. At this point only the block 1 numbers above are known.
- **`outcome` and `ours` follow the simple rule**, which became the proposed design on 19 Dec: corrections first,
  then successes, never failures, oldest first among equals. The need of the task is no longer part of the score.
  In `ours` the edge gives the airtime to the robot with the largest outcome value x rate / size, as in the simulator,
  and only frames 70 to the end of a correction are sent. `outcome` is the same rule on the robot alone, with whole
  episodes and no channel. The earlier versions (outcome x novelty; need of the task) are in the delivery table only.
- `uncertainty` keeps its novelty term, so against `outcome` it differs in the ranking as a whole.
- The airtime stays at 5% although fewer failures were rescued than planned (35% instead of 56%). There will be fewer
  corrections than in the table above, and three new tasks of block 1 can receive none.
- A correction is an episode in which the expert took over and succeeded. If the policy happens to finish before
  step 80 in the second recording, the episode keeps its first outcome.
- Each robot has one rate during the upload round, drawn from the simulator's channel model. Size means the bytes of
  both camera videos; a cut correction counts the bytes from
  the last start of a video group up to frame 70 (corrected 21 Dec: the encoder does not always start one at frame 70,
  which stopped the first delivery job before it computed any delivery).
- Uncertainty is the standard deviation over 8 sampled action sequences, averaged over the 50 steps, the 7 action
  values (normalized) and the frames 0, 10, ..., 70.
- The base demonstrations in all arms are the same video files. Delivered episodes are decoded and stored again at
  high quality (CRF 10), so they lose almost nothing after the recording.
- Blocks 2 to 6 run `none` and `demos` as in block 1. Random draws are fixed by the block number.

## Runs that had to be repeated
- Block 1, random_all (job 30892884): stopped by a time limit that was lowered to 1:50 on 21 Dec to shorten the queue. Repeated unchanged with 2:45.
- Block 2, uncertainty (job 30891281_2): marked TIMEOUT, but kept. The log ends with "NTFT DONE", and all four result files contain the full number of episodes (150, 150, 75, 75). The limit was reached while the job cleaned up.

## Comparison with the fleet simulation (written 21 Dec 2026, before the results of the trained arms were analyzed)
Purpose: check whether the learning model of the fleet simulation (Eq. 1 in the paper) ranks the upload strategies in the
same order as real training. Nothing below changes the analysis above.
- For each block and arm, predict the success on each new task with Eq. 1: b = success of the base policy on that task
  (starts 0-19, from the recording), c = 0.95, eta = 30, alpha = 0.5, and n = corrections + 0.15 x successes delivered for
  that task, plus 1% of all delivered trajectories. Expert demonstrations count as 1, like corrections. Failures are dropped
  as the trainer drops them; in random_all they lower the prediction as in the simulator (fail_harm 0.28, pseudo-count 2).
- The prediction for an arm is the mean over the 10 new tasks, averaged over the blocks.
- LIBERO tasks and simulated situations differ in scale, so only ranks and signs are compared, not values:
  (1) Spearman rank correlation between predicted and measured success on new tasks over the 7 arms;
  (2) whether the predicted and measured signs of outcome - none, outcome - random_drop and outcome - uncertainty agree.
- The paper reports the result in one sentence, whether the two agree or not.

## Six more blocks (added 23 Dec 2026, AFTER the results of blocks 1-6 were known)
This breaks the rule above that no blocks are added after seeing results, and must be reported as such.
After blocks 1-6, outcome - none on new tasks was +9.0 [1.0, 17.0] with Holm p = 0.095, and ours - outcome
was not resolved. We decided on 23 Dec to run blocks 7-12 to narrow the intervals. The number is fixed
now at 12 in total and will not be changed again, whatever blocks 7-12 show. Everything else is unchanged:
same code, arms, airtime, steps and evaluation; splits for blocks 7-12 come from make_splits.py with the
same seeding rule (7000 + b), and blocks 1-6 regenerate identically. Report three things: blocks 1-6 as
planned, blocks 7-12 alone (an independent replication), and all 12, with the note that the extension
was decided after seeing the first six.
Jobs on Nibi: base 31080912, recordings 31080913-16, deliveries 31080917, fine-tuning 31080918-25.

## One more arm, `ours_whole` (added 23 Dec 2026, AFTER the results of blocks 1-6 were known)
Also added after seeing results, and to be reported as such. After blocks 1-6, `ours` was not better than `outcome`
on new tasks (+7.9 against +9.0 over none) although it delivered about twice as many corrections of new tasks. The
paper now gives a possible reason: the corrected parts start at frame 70 and never show how a task begins. `ours_whole`
tests this. It is `ours` with whole takeovers instead of corrected parts: same ranking, same edge scheduler by outcome
value x rate / size, same airtime. Because whole takeovers are larger, it delivers fewer of them (blocks 1-6: 26-28
uploads against 32-46 for `ours`), so it changes both the content and the number of takeovers; report it that way.
Blocks 1-6: add_arm.py replays each block's random draws, checks that the saved `ours` is reproduced exactly (it is,
in all six), adds `ours_whole` to deliver/b*.json (old files kept as b*.before_ours_whole.json), and the training sets
are rebuilt (build.sbatch). Blocks 7-12 compute it in nt_deliver.py. Analysis: ours_whole - ours and
ours_whole - outcome on new tasks, with 95% t intervals over the blocks, no significance claim.
