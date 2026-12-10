# DQN

## Purpose

Learn to pick up and deliver from the reward alone with a deep Q network (Mnih et al., 2015) in
its stable modern form, and measure it against the best possible score. A Q value `Q(s, a)` is
the discounted return the agent expects if it takes command `a` in state `s` and acts greedily
afterwards. One network scores every command in a state and the agent takes the best, one
`argmax`. That is why DQN suits discrete actions; a continuous command has no such `argmax`
(see [TD3](td3.md)). About 12 minutes with the program open.

PyTorch version: [`pytorch/reinforcement_learning/dqn.py`](../../../crates/train-station-examples/pytorch/reinforcement_learning/dqn.py)

## Prerequisites

[Environments](environments.md), which defines the world, the optimum and the curve columns,
and [Losses and optimizers](../models_and_training/losses_and_optimizers.md).

## Tensor shapes

32 lanes, a batch of 128 transitions, `tiny` preset (12 features, 5 commands).

| Name | Shape | dtype | Meaning |
|---|---|---|---|
| observation | `[32, 12]` | F32 | one row per lane |
| Q scores | `[B, 5]` | F32 | one value per command |
| action | `[B, 1]` | I64 | index of the command taken |
| replay tables | `[100000, ...]` | F32, I64, Bool | observation, action, reward, final observation, `terminated` |

## Steps

1. **The task.** DQN needs discrete actions, so the program sets `ActionMode::Discrete`, builds
   the optimum once (`Target::new`) and measures the random policy against it.
2. **The Q network.** An MLP `[12, 128, 128, 5]` with ReLU. The target network is a frozen copy
   updated slowly (step 5). The untrained greedy policy is the second reference.
3. **Replay warm-up.** Each iteration collects 4 steps from 32 lanes and pushes the 128
   transitions into a buffer of 100,000 rows (`rl/replay.rs`). Training samples random rows
   from it, which mixes old and new experience and breaks the correlation between consecutive
   steps. A Tensor push rewrites a whole table, so the program pushes one chunk per iteration.
   Training starts after 2,048 random transitions.
4. **The Double DQN target.** For a transition `(s, a, r, s')`:
   `y = r + gamma (1 - terminated) Q_target(s', argmax_a' Q_online(s', a'))`. The online
   network chooses the next command and the frozen one values it (`double_dqn_value` and
   `bellman_target` in `rl/critic.rs`). Taking the maximum of one network's own scores picks the
   command whose value is most overestimated; choosing and valuing with different networks
   removes that bias (van Hasselt et al., 2016). Only `terminated` removes the bootstrap; a
   time-limit `truncated` does not (see [Environments](environments.md)). `gather` picks the
   taken command's output, so only that output gets gradient, and `y` is a constant. The
   program prints the loss, the mean best Q and the mean target on one batch.
5. **Training.** 30,000 iterations, each: collect 4 steps with an epsilon-greedy policy (a
   random command with probability epsilon, else the greedy one), then 4 updates. Epsilon falls
   linearly from 1.0 to 0.05 over the first 20% of the iterations. An update samples 128 rows,
   takes the Huber loss (quadratic for small errors, linear beyond 1, so a rare large error
   cannot dominate), clips the global gradient norm to 10 and steps AdamW at 3e-4. After each
   update the target moves 0.5% of the way to the online weights (Polyak averaging,
   `tau = 0.005`), so `y` changes smoothly instead of chasing the network it trains. Every
   3,000 iterations the program evaluates the greedy policy on the 128 held-out episodes.
6. **Held-out comparison and the check.** Random, untrained and trained policies on the same
   episodes. `ensure_near_optimum` fails the run unless the trained ratio is at least 0.85 and
   exceeds the random and untrained ratios by 0.3, with a higher delivery rate than both.

## Run

```sh
cargo run --release -p train-station-examples --bin dqn
```

There is one configuration. Options: `--preset tiny|small|volume` (default `tiny`) and
`--output DIRECTORY`. The program is deterministic for its committed seed.

## Expected output

```text
step 1: the task, preset tiny
optimum 0.674 (exact) | delivery 0.981 | steps 14.1
step 2: Q network [12, 128, 128, 5], 18821 parameters
step 4: y = r + gamma (1 - terminated) Q_target(s', argmax Q_online(s'))
Huber loss 0.12375, mean max Q 0.2880, mean target 0.2713
    step   return  optimal  ratio delivery  steps
    3000    0.500    0.674  0.723    0.766   19.1 | epsilon 0.52 loss 0.0015 max Q 0.602
    6000    0.584    0.674  0.854    0.891   17.1 | epsilon 0.05 loss 0.0006 max Q 0.732
   12000    0.651    0.674  0.961    0.953   14.8 | epsilon 0.05 loss 0.0005 max Q 0.783
   30000    0.658    0.674  0.971    0.953   14.4 | epsilon 0.05 loss 0.0005 max Q 0.787
step 6: held-out comparison with the optimum
random    policy 0.016 +- 0.010 | optimum 0.674 (exact) | ratio 0.020 +- 0.012 | delivery 0.023 vs 0.981
untrained policy 0.011 +- 0.008 | optimum 0.674 (exact) | ratio 0.013 +- 0.010 | delivery 0.016 vs 0.981
trained   policy 0.658 +- 0.016 | optimum 0.674 (exact) | ratio 0.971 +- 0.022 | delivery 0.953 vs 0.981
learned: 0.971 of the optimal return
host: elapsed 2m12s, profile release
```

(Rows for the other log points are trimmed.) Artifacts: `summary.txt` and `metrics.csv`, with
the curve series (held-out return, discounted return, optimal return, ratio, regret, delivery).

## How to read it

The curve columns are defined in [Environments](environments.md); the text after `|` is DQN's
health: `epsilon`, the mean Huber `loss` and the mean best Q over the updates since the last
row. Training is healthy when the ratio rises to a plateau, the loss is small and flat, and
the max Q levels off (here at about 0.787) instead of growing without bound; unbounded growth
is the overestimation that the Double DQN target and the slow target network prevent.

The trained policy reaches 0.971 +- 0.022 of the exact optimum, against 0.860 for the scripted
controller. Seeds 1, 2 and 3 gave 0.971, 0.955 and 0.968 (program owners' measurement, not
repeated here), which is why the floor is 0.85. A ratio of 1.0 is not reachable on `tiny`: the
optimum is an oracle that sees the true position, while the learner sees a position with
sensor noise of 0.7 cells, and `slip` randomizes 30% of commands. On `tiny` the ratio is against
the exact optimum; on glide presets it is against a loose bound (see
[Environments](environments.md)). The elapsed time is for the development host; treat it as an
upper bound, because other work may share the machine.

## Deviations from a reference setup

The library has no orthogonal initializer. Weights are normal with standard deviation
`gain / sqrt(fan_in)`, gain sqrt(2) for hidden layers and 1 for the output (`rl/network.rs`),
the scale an orthogonal initialization has. `gamma` is the world's discount (0.97 on `tiny`),
the same number the reward shaping uses, so the learner optimizes the objective the optimum is
computed for. Dueling heads, n-step returns and prioritized replay are not used.

## What to try next

`--preset small` runs DQN with discrete thrust commands in a glide world. The floor was measured
on `tiny` only, so this guide makes no claim for it. On `tiny`, set `TARGET_TAU` to 1.0 (a hard copy every update) or
replace `double_dqn_value` by a plain maximum and compare the max Q column.

## Next

[PPO](ppo.md).
