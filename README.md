# Uploading robot training data over a shared wireless uplink: fleet simulation and post-training experiments

This repository holds the code and results of the article "Toward Self-Improving VLA Robot Fleets: Sharing the
Wireless Uplink Between Collaborative Inference and Post-Training". It has two parts:

- **Fleet simulation** (the files in this folder). It simulates 20 robots that share the uplink of one cell and
  estimates how the task success rate of the robots' model changes with the trajectories that reach the edge, for
  each upload method and network setting (Figs. 3 to 5).
- **Post-training experiments** (`posttraining/`). They post-train the SmolVLA model on the LIBERO benchmark to
  measure what uploaded data is worth to a real vision-language-action (VLA) model (Fig. 2).

## Requirements

The fleet simulation and all figure scripts need Python 3.10 or later with NumPy, SciPy and Matplotlib
(`pip install -r requirements.txt`). We used Python 3.12, NumPy 2.5 and Matplotlib 3.11. The post-training
experiments also need a GPU, LeRobot 0.7.1 and LIBERO, as described below.

## Reproducing the results

The `results/` and `posttraining/` folders hold the raw results used in the article. To redraw the figures from them:

```bash
python fig_training.py   # Fig. 2, writes figures/training.pdf and prints every value
python fig_fleet.py      # Figs. 3 and 4, writes figures/fleet_larger.pdf and figures/fleet_tight.pdf and prints every value
python fig_inference.py  # Fig. 5, writes figures/inference.pdf and prints every value, including those the text quotes
```

The article shows representative existing methods. `python fig_fleet.py --all` draws every simulated method.

To run the simulations again, run the scripts below. Each writes one file in `results/`. One run (one method,
one setting, one seed) takes about 15 to 30 seconds on one CPU core, and each script runs up to 8 in
parallel. Run `inference_rate.py` after `taxonomy.py` and `same_sched.py`, since it reuses their 4 Mbps results.

| Script | What it runs | Used for |
|---|---|---|
| `calib.py` | All methods, larger uplink (300 Mbps) and a 150 Mbps cell | Fig. 3 |
| `tight.py` | All methods, tight uplink | Fig. 4 |
| `taxonomy.py` | More methods, including outcome-and-channel upload, in both uplinks and with new situations | Figs. 3 and 4 |
| `same_sched.py` | Data selection methods with proportional fair scheduling | Figs. 3 and 4 |
| `outcome_robot.py` | Outcome-based selection | Figs. 3 and 4 |
| `rule.py` | Outcome-and-channel upload with compression and other variants | Figs. 3 and 4 |
| `nolabel.py` | Outcome-and-channel upload without a success check | `--all` only |
| `robust.py` | Capacity sweep, a takeover worth only a success, wrong outcome labels | Sections III-B, III-C and IV (text) |
| `inference_rate.py` | Inference rates from 1 to 12 Mbps per robot | Fig. 5, Section III-C |
| `ablation.py` | Corrected parts and the scheduler of Eq. (1) added one at a time; similar SNRs within each group, with shared situations | Section III-B (text) |
| `half_value_and_snr.py` | A corrected part worth 70%, 50% or 30% of the whole takeover; similar SNRs within each group, with shared situations | Section III-B (text) |
| `breakeven.py` | A corrected part worth 45%, 40% or 35% of the whole takeover, tight uplink | Section III-B (text) |
| `review_checks.py` | No transfer between situations; each group with its own situations and similar SNRs, with and without transfer; corrected parts with proportional fair scheduling instead of Eq. (1) | Sections III-B and III-C (text) |
| `robot_filter.py` | Lossy compression and learning-aware scheduling with failures filtered on the robots | not reported in the article |
| `events.py` | New situations that appear during deployment | not reported in the article |
| `sweep.py` | One-factor sweeps (number of robots, data rate, overlap) | not reported in the article |

`fleetsim.py` is the simulator. `python fleetsim.py` runs a short demonstration. The method names in the code
map to the labels of Figs. 3 and 4 in `fig_fleet.py`. The code also contains an earlier situation-aware design
(`ours`, `ours_*`, `oracle`) that the article mentions but does not show, since it did not perform better.

## Post-training experiments

The folder `posttraining/` holds the code and the result files of the three tests in Fig. 2. The runs used
SmolVLA with LeRobot 0.7.1 on Slurm clusters with one GPU each. The job scripts (`*.sbatch`) keep the layout of
our clusters: replace `/path/to/net27` with your working folder and `YOUR_ACCOUNT` with your Slurm account.
The trained models and the recorded videos are not included.

| Folder | Test in Fig. 2 | Contents |
|---|---|---|
| `posttraining/data_reduction/` | Data reduction | Scripts that compress, downsample or select frames of the LIBERO videos, train SmolVLA on each version and evaluate it; `results/` holds the evaluation of every run, and `DESIGN.md` the plan |
| `posttraining/trajectory_type/` | Trajectory type | The success rates of the runs that add takeovers, successes, demonstrations, a random mix or failures (`b1_replicate.json`); results only |
| `posttraining/new_tasks/` | New tasks | Scripts that train a base model on ten tasks, record its attempts with and without the operator, compute what each upload method delivers (`nt_deliver.py`), fine-tune and evaluate; `splits.json` holds the task splits, `deliver/` what each method uploaded, `results/` every evaluation, and `DESIGN.md` the plan, fixed before the runs, with every later change noted |

## Settings of the fleet simulation

**Fleet.** 20 robots in four groups of five. Each trajectory lasts 60 to 180 seconds and belongs to one of 500
situations. Half of the situations occur in all groups and half in only one group, and within each half the
situations follow a Zipf distribution with exponent 1.1. Each robot stores up to 64 GB. A simulation lasts
five days, and the edge updates the model every four hours. When the model fails, an operator takes over in
half of the cases.

**Learning model.** The model succeeds in situation *k* with probability
s_k = c_k − (c_k − b_k)(1 + n_k/η)^(−α), with η = 30 and α = 0.5.

- The initial success rate is b_k = 0.4 + 0.5 (1 − r_k)², where r_k is the popularity rank of the situation
  from 0 (most common) to 1 (rarest), so it ranges from 0.9 to 0.4.
- The highest success rate is c_k = 0.95, except in 10% of the situations, where c_k = b_k and the model
  cannot improve.
- n_k counts the trajectories of situation *k* used for training, where a takeover or its corrected part
  counts as 1, a success as 0.15 and a failure as 0, plus 1% of all trajectories used, for the transfer
  between situations.
- The corrected part of a takeover is 35% of the trajectory.
- If the edge trains on failures, s_k is multiplied by 1 − 0.28 f_k/(f_k + g_k + 2), where f_k is the number
  of failures and g_k the number of other trajectories of situation *k* used. We fit 0.28 to our
  post-training of SmolVLA on LIBERO.
- The fleet success rate is the average success rate of all robots over the five days, reported as the change
  from 78.6%, its value without any update of the model.

**Network.** The cell has 20 resource blocks per 10-second step. Inference takes 4 Mbps per working robot
and is served first. The data rate of a robot is proportional to log2(1 + SNR), and the cell throughput is
given for an SNR of 15 dB for all robots.

- The average SNR of each robot is between 7 and 19 dB, drawn uniformly per robot from its position and not
  from its group.
- Shadowing has a standard deviation of 5.5 dB. It changes within about ten seconds for the 30% of robots
  that move (1 m/s over a 10 m correlation distance) and within about ten minutes for the others.
- Larger uplink: 300 Mbps, 8-hour shifts, 70 Mbps of recorded data per working robot. The robots continue
  to upload after the shift.
- Tight uplink: 150 Mbps, robots working around the clock with one hour of charging every eight hours,
  200 Mbps of recorded data per working robot.

**Methods.**

- Lossy compression makes the whole trajectory four times smaller, and a compressed trajectory helps the model 80% as
  much as the original.
- Uncertainty is one minus the current success rate in the situation of the trajectory, plus Gaussian noise
  with a standard deviation of 0.15.
- Information gain is the uncertainty times the increase in success rate that the edge expects from one more
  trajectory of this situation.
- Training loss is 1.0 for a takeover, 0.8 for a failure and 0.1 for a success.
- "Failures labeled" means that the edge drops failures before training; "failures not labeled" means that
  it trains on everything it receives.
- Outcome-and-channel upload without a success check sends only takeovers. In the simulation every takeover
  corrects the robot, so a robot that knows when an operator took over also knows which trajectories are
  takeovers.
- When inference alone needs more airtime than the cell has, no training data is sent in that step, and the
  robots are assumed to keep working.
- Each result is the average of three runs (seeds 0, 1 and 2). The random draw of a takeover happens only
  after a failure and uses the same random stream as the channels, situations and trajectory lengths, so runs of
  different methods with the same seed can see different later channels and situations. Differences between methods are
  therefore not paired.

## License

MIT, see `LICENSE`.
