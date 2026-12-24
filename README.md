# Fleet simulation: robots uploading training data over a shared wireless uplink

This repository holds the fleet simulation of the IEEE Network article on uploading robot data for
post-training vision-language-action (VLA) models at the wireless edge. It simulates 20 robots that share
the uplink of one cell. It estimates how the task success rate of the robots' model changes with the
trajectories that reach the edge, for each upload method and network setting.

## Requirements

Python 3.10 or later with NumPy and Matplotlib (`pip install -r requirements.txt`). We used Python 3.12,
NumPy 2.5 and Matplotlib 3.11.

## Reproducing the results

The `results/` folder holds the raw results used in the article. To redraw the figures from them:

```bash
python fig_fleet.py      # Fig. 1, writes figures/fleet.pdf and prints every value
python fig_network.py    # Fig. 3, writes figures/network.pdf and prints every value
```

To run the simulations again, run the scripts below. Each writes one file in `results/`. One run (one method,
one setting, one seed) takes about 15 to 30 seconds on one CPU core, and each script runs up to 8 in
parallel. Run `inference_rate.py` after `taxonomy.py` and `same_sched.py`, since it reuses their 4 Mbps results.

| Script | What it runs | Used for |
|---|---|---|
| `calib.py` | All methods, larger uplink (300 Mbps) and a 150 Mbps cell | Fig. 1a |
| `tight.py` | All methods, tight uplink | Fig. 1b, 1c |
| `taxonomy.py` | More methods, including outcome-and-channel upload, in both uplinks and with new situations | Fig. 1, new situations |
| `same_sched.py` | Data selection methods with proportional fair scheduling | Fig. 1 |
| `outcome_robot.py` | Outcome-based selection | Fig. 1 |
| `rule.py` | Outcome-and-channel upload with compression and other variants | Fig. 1 |
| `robust.py` | Capacity sweep, a takeover worth only a success, wrong outcome labels | Fig. 3a, 3b, Section IV-E |
| `inference_rate.py` | Inference rates from 1 to 12 Mbps per robot | Fig. 3c, 3d, Section IV-F |
| `ablation.py` | Corrected parts and the scheduler of Eq. (1) added one at a time; similar SNRs within each group | Section IV-E |
| `robot_filter.py` | Lossy compression and learning-aware scheduling with failures filtered on the robots | Section IV-E |
| `half_value_and_snr.py` | A corrected part worth half of the whole takeover; similar SNRs within each group | Section IV-E |
| `events.py` | New situations that appear during deployment | Section IV-C |
| `sweep.py` | One-factor sweeps (number of robots, data rate, overlap); not reported in the article | |

`fleetsim.py` is the simulator. `python fleetsim.py` runs a short demonstration. The method names in the code
map to the labels of Fig. 1 in `fig_fleet.py`. The code also contains an earlier situation-aware design
(`ours`, `ours_*`, `oracle`) that the article mentions but does not show, since it did not perform better.

## Settings used in the article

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

- Lossy compression makes the video four times smaller, and a compressed trajectory helps the model 80% as
  much as the original.
- Uncertainty is one minus the current success rate in the situation of the trajectory, plus Gaussian noise
  with a standard deviation of 0.15.
- Information gain is the uncertainty times the increase in success rate that the edge expects from one more
  trajectory of this situation.
- Training loss is 1.0 for a takeover, 0.8 for a failure and 0.1 for a success.
- "Failures labeled" means that the edge drops failures before training; "failures not labeled" means that
  it trains on everything it receives.
- Each result is the average of three runs (seeds 0, 1 and 2).

## License

MIT, see `LICENSE`.
