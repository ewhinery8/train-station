# SAC

## Purpose

Learn continuous thrust commands with soft actor-critic (SAC, Haarnoja et al., 2018). Like TD3
it trains an actor against twin critics from a replay buffer. The difference is that the policy
is stochastic and is rewarded for staying random: the objective is the return plus `alpha` times
the policy's entropy (a measure of how spread out its choices are). A policy that keeps options
open explores without added noise and avoids committing to a sharp peak of the critic. `alpha` is
not tuned by hand: it is learned so that the entropy settles at a target. About 13 minutes with
the program open.

PyTorch version: [`pytorch/reinforcement_learning/sac.py`](../../../crates/train-station-examples/pytorch/reinforcement_learning/sac.py)

## Prerequisites

[Environments](environments.md), [DQN](dqn.md) (replay, the Bellman target, Polyak averaging) and
[TD3](td3.md) (twin critics, the actor loss through frozen critics).

## Tensor shapes

32 lanes, 4 steps per iteration, batch 256, `small` preset (14 features, 2 thrust axes).

| Name | Shape | dtype | Meaning |
|---|---|---|---|
| actor output | `[B, 4]` | F32 | mean and raw log standard deviation, 2 each |
| noise | `[B, 2]` | F32 | standard normal draw for the reparameterization |
| action | `[B, 2]` | F32 | `tanh` of the draw, in `(-1, 1)` |
| `log_prob` | `[B, 1]` | F32 | exact log density of that action |
| `alpha` | `[1]` | F32 | `exp(log_alpha)`, a learned scalar |
| replay tables | `[100000, ...]` | F32, Bool | as in [TD3](td3.md) |

## Steps

1. **The task.** Continuous actions on `small` (default). The program prints the optimum (a loose
   bound 1.784) and the random policy against it.
2. **Networks.** The actor `[14, 256, 256, 4]` (ReLU) outputs a mean and a raw log standard
   deviation per axis. The log standard deviation is mapped into `[-5, 2]` by
   `min + 0.5 (max - min) (tanh(raw) + 1)`; a hard clamp has zero gradient outside its range and
   would trap the output there, this form keeps a small gradient everywhere (`soft_log_std`).
   Two critics `[16, 256, 256, 1]` have target copies; there is no target actor. The
   temperature starts at `alpha = 0.2` and its target entropy is `-2`, minus the number of axes.
3. **Warm-up.** 5,120 uniformly random thrusts fill the replay, then the actor collects with
   draws from its own distribution; its randomness is its exploration.
4. **The soft target.** `y = r + gamma (1 - terminated) (min(Q1', Q2')(s', a') - alpha log pi(a'|s'))`
   with `a'` drawn from the current actor. The value of the next state is lowered by `alpha` times
   the log probability of the draw, which pays for randomness (`soft_target` in `rl/soft.rs`).
   A delivery bootstraps nothing, entropy included; a time limit keeps both.
5. **The actor and the temperature.** The action is `tanh(mean + exp(log_std) noise)`, so
   gradients flow from the critics through the action to the actor (the reparameterization
   trick). Its density is the Gaussian density minus `sum ln(1 - tanh(u)^2)`, the correction for
   the squash (`squashed_log_prob` in `rl/heads.rs`, computed in a form that stays finite for
   large `|u|`). The actor loss is `mean(alpha log pi - min(Q1, Q2))` through frozen critic
   views, so only the actor's six tensors get gradients. The temperature loss is
   `-log_alpha (log pi + target_entropy)`: when the entropy is above the target `alpha` falls,
   below it `alpha` rises. Step 5 prints the first actor loss and entropy, -0.381 against the
   target -2.
6. **Training.** 600 iterations, each collecting 128 rows (32 lanes x 4 steps) and making 128
   updates. An update runs, in order: the critics (AdamW 3e-4, batch 256), the actor, the
   temperature (the same log probabilities as the actor step) and the Polyak averaging of the
   target critics (`tau = 0.005`). Ten times the program evaluates the actor's `tanh(mean)` on the
   held-out episodes and prints a curve row, then the critic loss, the mean Q, `alpha`, the
   entropy and the training delivery rate.
7. **Held-out evaluation and the check.** `ensure_near_optimum` fails the run unless the ratio
   reaches 0.75 of the bound, exceeds the random and untrained ratios by 0.3 and delivers more
   often than both.

## Run

```sh
cargo run --release -p train-station-examples --bin sac
```

There is one configuration. Options: `--preset small|volume|tiny` (default `small`) and
`--output DIRECTORY`. The program is deterministic for its committed seed.

## Expected output

```text
step 2: actor [14, 256, 256, 4]
70660 actor parameters, two critics of 70401 parameters each
alpha 0.2, target entropy -2
step 4: y = r + gamma (1 - terminated) (min Q'(s', a') - alpha log pi(a'|s'))
mean Q1 -0.0326, y -0.1583, critic loss 0.32967
step 5: actor loss 0.1551
6 actor tensors get gradients, no critic; entropy -0.381 against target -2
    step   return  optimal  ratio delivery  steps
    7680    0.184    1.784  0.082    0.016   99.2
         critic loss 0.0040, mean Q 2.765, alpha 0.0201, entropy 1.307, training delivery 0.070
   23040    0.572    1.784  0.315    0.406   79.6
         critic loss 0.0013, mean Q 1.390, alpha 0.0009, entropy -1.437, training delivery 0.378
   30720    1.332    1.784  0.749    0.945   40.3
         critic loss 0.0014, mean Q 1.155, alpha 0.0013, entropy -2.026, training delivery 0.837
   76800    1.528    1.784  0.859    1.000   27.6
         critic loss 0.0008, mean Q 1.295, alpha 0.0012, entropy -1.999, training delivery 1.000
trained   policy 1.528 +- 0.020 | optimum 1.784 (bound) | ratio 0.859 +- 0.005 | delivery 1.000 vs 1.000 | reference 1.532
learned: ratio 0.859 of the optimum
host: elapsed 8m1s, profile release
```

(Rows trimmed.)

Artifacts: `summary.txt` and `metrics.csv` (the curve series plus `critic_loss`, `mean_q`, `alpha`
and `entropy`). The `step` column counts updates. The 8m1s above was measured on a loaded
host; the program owners measured 4m3s while other programs ran. Treat both as upper bounds.

## How to read it

The curve columns are defined in [Environments](environments.md). SAC's health: the `entropy`
should settle at the target -2 and `alpha` should settle by itself (here at about 0.001 after
step 23,000); the critic loss falls from 0.004 to 0.0008; the mean Q is high early (2.8 at step
7,680, while `alpha` is still large and the entropy bonus inflates the targets) and levels at
about 1.3. The held-out ratio starts slowly (0.082 at 7,680), rises quickly as the entropy approaches its
target (0.749 at 30,720) and climbs to 0.859.

## Results

Three seeds reached 0.859, 0.863 and 0.864 of the bound 1.784 (program owners' measurement, not
repeated here), 99.7 to 100.4% of the reference policy's 1.532, with delivery 1.000. The floor
is 0.75 of the bound. The reference policy is 0.859 of the bound, so the learned policies are at
its level, below a bound that no policy reaches.

## Deviations from a reference setup

The library has no orthogonal initializer: weights are normal, and the actor's output layer is
scaled by 0.1 / sqrt(fan_in). `gamma` is the world's discount (0.99). The temperature starts at
0.2 and uses the usual target entropy of minus the number of axes. The ratio is against the loose
bound.

## What to try next

Replace the learned temperature by a constant `alpha` (skip `temperature.step`) and watch the
`entropy` column, or change `INITIAL_ALPHA` and see how long the entropy takes to reach -2.

## Next

Back to the [track overview](README.md).
