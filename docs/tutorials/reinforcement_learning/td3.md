# TD3

## Purpose

Learn continuous thrust commands from the delivery reward with twin delayed deep deterministic
policy gradient (TD3, Fujimoto et al., 2018). Two networks cooperate: an actor maps a state to a
thrust per axis, and a critic `Q(s, a)` scores that thrust. The actor is trained to output the
thrust the critic scores highest, by following the critic's gradient with respect to the
action. A critic that trusts its own errors overestimates, and the actor then exploits the
overestimate; TD3 adds three guards, listed in steps 4 and 6. About 13 minutes with the program
open.

PyTorch version: [`pytorch/reinforcement_learning/td3.py`](../../../crates/train-station-examples/pytorch/reinforcement_learning/td3.py)

## Prerequisites

[Environments](environments.md), [DQN](dqn.md) (replay, the Bellman target, Polyak averaging)
and [PPO](ppo.md) (continuous actions and the curve columns).

## Tensor shapes

16 lanes, 8 steps per iteration, batch 256, `small` preset (14 features, 2 thrust axes).

| Name | Shape | dtype | Meaning |
|---|---|---|---|
| observation | `[B, 14]` | F32 | |
| action | `[B, 2]` | F32 | thrust per axis, in `[-1, 1]` |
| critic input | `[B, 16]` | F32 | observation and action joined |
| `Q1`, `Q2`, `y` | `[B, 1]` | F32 | two critic values and the shared target |
| replay tables | `[200000, ...]` | F32, Bool | observation, action, reward, final observation, `terminated` |

## Steps

1. **The task.** Continuous actions on `small` (the default preset). The program builds the
   optimum, a loose bound 1.784, and the reference policy 1.532, and measures the random policy.
2. **Networks.** The actor `[14, 256, 256, 2]` ends in `tanh`, so the thrust stays in range; its
   last layer starts small so the first thrusts are near zero and `tanh` is not saturated. Two
   critics `[16, 256, 256, 1]` start from different seeds. Each of the three has a slowly moving
   target copy.
3. **Warm-up.** 5,120 rows of uniformly random thrusts fill the replay before any update, so the
   first critic sees varied actions. Afterwards the actor collects with Gaussian noise of
   standard deviation 0.1 added to its thrust, clamped to `[-1, 1]`.
4. **The critics' target.** `y = r + gamma (1 - terminated) min(Q1', Q2')(s', a')` where `a'` is
   the target actor's thrust plus clipped noise (standard deviation 0.2, clipped to 0.5). Two
   guards: *clipped double-Q* takes the smaller of the two target critics, which cancels the
   overestimate that maximizing over one critic's errors causes; *target-policy smoothing* makes
   the target insensitive to a sharp peak in the critic. `y` is a constant (`rl/critic.rs`,
   `TwinCritic`). Both critics regress to it with mean squared error.
5. **The actor's loss.** `-mean Q1(s, actor(s))`. The critic is read through a frozen view: its
   values are constants but the path from the action through the critic's layers to the actor
   stays differentiable, so only the actor's six parameter tensors get gradients and no critic
   does. The program checks this before training.
6. **Training.** 600 iterations. Each collects 128 rows (16 lanes x 8 steps) and makes 128
   updates, one per row. Every update steps both critics (AdamW 3e-4, batch 256). The third guard,
   the *policy delay*, updates the actor and moves all three targets only on every second update,
   because a critic that is still changing gives a poor slope. A target moves 0.5% of the way to
   its online network (Polyak, `tau = 0.005`). Ten times the program evaluates the deterministic
   actor on the held-out episodes and prints a curve row, then the critic loss, the mean Q of a
   replay batch and the mean actor loss.
7. **Held-out evaluation and the check.** `ensure_near_optimum` fails the run unless the ratio
   reaches 0.8 and exceeds the random and untrained ratios by 0.3, with a higher delivery rate
   than both. A passing run prints `learned: ratio ... of the optimum`.

## Run

```sh
cargo run --release -p train-station-examples --bin td3
```

There is one configuration. Options: `--preset tiny|small|volume` (default `small`) and
`--output DIRECTORY`. The program is deterministic for its committed seed. It is documented for
`small` only; see "Results".

## Expected output

```text
step 2: actor [14, 256, 256, 2], 70146 parameters
two critics, 70401 parameters each
step 3: 5120 random rows in the replay
step 4: y = r + gamma min Q'(s', a')
mean Q1 -0.0338, Q2 0.2683, y -0.0922
critic loss 0.22596
step 5: actor loss -mean Q1(s, pi(s)) 0.0476
6 actor tensors get gradients, no critic
    step   return  optimal  ratio delivery  steps
    7680    0.963    1.784  0.538    0.680   58.6
         critic loss 0.0041, mean Q 0.294, actor loss -0.145
   30720    1.407    1.784  0.791    0.961   35.4
         critic loss 0.0039, mean Q 1.090, actor loss -1.048
   76800    1.517    1.784  0.853    0.977   27.7
         critic loss 0.0011, mean Q 1.310, actor loss -1.315
trained   policy 1.517 +- 0.028 | optimum 1.784 (bound) | ratio 0.853 +- 0.012 | delivery 0.977 vs 1.000 | reference 1.532
learned: ratio 0.853 of the optimum
host: elapsed 2m24s, profile release
```

(Rows trimmed.) Artifacts: `summary.txt` and `metrics.csv`. The `step` column counts critic
updates. Times are host-dependent upper bounds: the program owners measured 2m12s and 5m49s with
the host loaded.

## How to read it

The curve columns are defined in [Environments](environments.md). TD3's health lines: the critic
loss falls from 0.004 to 0.001 as the critics fit the targets; the mean Q rises with the return
and levels at about 1.3 (a divergence would be a Q that keeps growing past the returns the
world can pay); the actor loss `-Q` mirrors it. The ratio rises from 0.538 to 0.853.

## Results

Three seeds reached 0.853, 0.873 and 0.870 of the bound 1.784 (program owners' measurement, not
repeated here), that is 99 to 101% of the reference policy's 1.532 (0.859 of the bound), with
delivery 0.977 to 1.000. The floor is 0.8. The bound is loose and the sensor noise limits the
learner and not the oracle, so 0.86 of the bound is the level of the reference policy. The critic loss is mean squared error; the owners found Huber made no difference. The
configuration was validated on `small`. On `tiny` with continuous actions the ratio was 1.003;
on `volume` it was 0.55 and still rising at the end of the budget, so `volume` needs a longer
budget than this program has.

## Deviations from a reference setup

The library has no orthogonal initializer. The critics use the library's default initialization
and the actor's last layer starts at 0.1 times the ordinary scale (`OUTPUT_SCALE` in
`rl/critic.rs`). `gamma` is the world's discount (0.99 on `small`).
The ratio is against a bound that no policy reaches.

## What to try next

Set `POLICY_DELAY` to 1 or `TARGET_NOISE` to 0 in `td3.rs` and compare the mean Q column.

## Next

[SAC](sac.md).
