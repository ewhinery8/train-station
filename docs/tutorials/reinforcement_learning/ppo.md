# PPO

## Purpose

Learn to deliver from recent experience only, with proximal policy optimization (PPO, Schulman
et al., 2017) and generalized advantage estimation (GAE, Schulman et al., 2016). PPO collects a
rollout from many lanes at once, estimates how much better each action was than a critic
expected (its advantage), improves the policy with several clipped passes over the rollout and
throws the rollout away. It needs no replay buffer and handles both action types: a categorical
policy over discrete commands or a Gaussian policy over continuous ones. About 13 minutes with
the program open.

PyTorch version: [`pytorch/reinforcement_learning/ppo.py`](../../../crates/train-station-examples/pytorch/reinforcement_learning/ppo.py)

## Prerequisites

[Environments](environments.md) (the world, the optimum, the curve columns) and
[DQN](dqn.md) (Q values, the Bellman target, the shared kit).

## Tensor shapes

128 lanes, 128 steps per rollout, so 16,384 samples; `tiny` discrete shown, `small` continuous
in brackets.

| Name | Shape | dtype | Meaning |
|---|---|---|---|
| `rollout.observations` | `[16384, 12]` (`[16384, 14]`) | F32 | step-major: row `t * 128 + lane` |
| `rollout.actions` | `[16384, 1]` (`[16384, 2]`) | I64 (F32) | command index (unclamped thrust draw) |
| `log_probs`, `values`, rewards | `[16384, 1]` | F32 | from the policy that collected them |
| advantages, returns | `[16384, 1]` | F32 | detached targets |
| minibatch | 2048 rows | | 8 per pass |

## Steps

1. **The task.** `--actions discrete|continuous` picks the control. Without `--preset`, discrete
   runs on `tiny` and continuous on `small`. The program builds the optimum and measures the
   random policy against it.
2. **An actor and a critic.** Two MLPs of 2x128 `tanh` units: the actor outputs logits (discrete)
   or the mean of the thrust (continuous), the critic one value `V(s)`, the expected return from
   `s`. The Gaussian's log standard deviation is one trainable number per axis, starting at 0
   and clamped to `[-2, 0.5]`. Weights are scaled normals (hidden gain sqrt(2), policy head 0.01,
   value head 1, see "Deviations"). The untrained policy is the second reference.
3. **Collect.** `collect_rollout` steps 128 lanes for 128 steps under `no_grad`, storing for
   every step the observation, the action, the reward, the action's log probability, the
   critic's value and the pre-reset final observation's value. A categorical action is sampled
   by adding Gumbel noise to the logits and taking the `argmax`. A Gaussian action is the mean
   plus noise and stays unclamped: the environment clamps it to `[-1, 1]` and the stored
   density stays that of the draw (standard practice).
4. **GAE.** `delta_t = r_t + gamma (1 - terminated_t) V(s'_t) - V(s_t)` is how much one step beat
   the critic's estimate. `A_t = delta_t + gamma lambda (1 - ended_t) A_(t+1)` adds the later
   surprises, discounted by `gamma lambda`; `gamma` is the world's discount and `lambda = 0.95`.
   `lambda = 0` is the one-step advantage (biased by the critic); `lambda = 1` is the
   Monte-Carlo return minus the value (noisy). A delivery bootstraps nothing; a time limit
   bootstraps the value of the final observation; both end the sum. `A + V` are the critic's targets.
5. **The clipped update.** With the ratio `rho = pi_new(a|s) / pi_old(a|s)` the loss is
   `-mean(min(rho A, clip(rho, 0.8, 1.2) A))`: no reward for moving a probability more than 20%
   from the policy that collected the data, which is what makes several passes over one rollout
   safe. Advantages are normalized per minibatch. Total loss: policy loss + 0.5 value loss
   (MSE) - entropy bonus (0.01 discrete, 0 continuous). One global gradient-norm clip at 0.5
   covers both networks, then one Adam step each (eps 1e-5). Up to 8 passes over 8 shuffled
   minibatches each; the passes stop early once the mean approximate KL exceeds 0.02 (`target_kl`).
   Step 5 prints the health numbers of this first update.
6. **Updates.** 150 (discrete) or 300 (continuous) iterations of collect, GAE, update. The
   learning rate 3e-4 falls linearly to 0. Ten times the program evaluates the greedy policy
   (the most likely command or the mean) and prints a curve row plus the health columns.
7. **Held-out evaluation and the check.** `ensure_near_optimum` fails the run unless the ratio
   reaches 0.9 (discrete) or 0.8 (continuous), exceeds the random and untrained ratios by 0.3 and
   delivers more often than both.

## Run

```sh
cargo run --release -p train-station-examples --bin ppo
cargo run --release -p train-station-examples --bin ppo -- --actions continuous
```

One configuration per action mode. Options: `--actions discrete|continuous`,
`--preset tiny|small|volume`, `--lambda 0..1` (default 0.95) and `--output DIRECTORY`.
Deterministic for the committed seed.

## Expected output

Discrete on `tiny` (rows trimmed):

```text
step 4: GAE, lambda 0.95
gamma 0.97, advantages -1.569 to 1.536
step 5: the first clipped update
policy -0.0117 value 0.0732 entropy 1.601 KL 0.0090 clip 0.132 EV -0.544
    step   return  optimal  ratio delivery  steps
      15    0.550    0.674  0.805    0.828   17.6 | policy -0.0170 value 0.0201 entropy 1.078 KL 0.0109 clip 0.141 EV 0.747
     150    0.652    0.674  0.959    0.945   14.6 | policy -0.0001 value 0.0044 entropy 0.067 KL -0.0000 clip 0.000 EV 0.744
trained   policy 0.652 +- 0.017 | optimum 0.674 (exact) | ratio 0.959 +- 0.023 | delivery 0.945 vs 0.981
host: elapsed 1m3s, profile release
learned: ratio 0.959 of the optimum
```

Continuous on `small` (rows trimmed):

```text
optimum 1.784 (bound) | delivery 1.000 | steps 11.6
reference policy 1.532 +- 0.019 (reference) | delivery 1.000 | steps 27.2
     300    1.576    1.784  0.886    1.000   24.4 | policy -0.0001 value 0.0019 entropy 0.666 KL 0.0000 clip 0.000 EV 0.958
trained   policy 1.576 +- 0.020 | optimum 1.784 (bound) | ratio 0.886 +- 0.005 | delivery 1.000 vs 1.000 | reference 1.532
host: elapsed 1m40s, profile release
learned: ratio 0.886 of the optimum
```

Artifacts: `summary.txt` and `metrics.csv`. Times are for the development host: 1 and 1.7 minutes
here, up to 7 minutes while the host was loaded, so treat them as upper bounds.

## How to read it

After `|` are PPO's health numbers, averaged over one update: the policy and value losses;
`entropy` (how random the policy still is: it falls as the policy commits); `KL` (how far the
policy moved; the passes stop at 0.02); `clip` (the share of samples whose ratio
left `[0.8, 1.2]`); `EV`, the explained variance of the critic (1 is a perfect critic, 0 no
better than the mean return, negative worse: the first update shows -0.544 because the critic
is untrained). `KL` and `clip` reach 0 at the end because the rate has been annealed to 0.

Discrete on `tiny` reaches 0.959 to 0.967 of the exact optimum on three seeds (program owners'
measurement; the scripted controller reaches 0.860). Continuous on `small` reaches 0.886 to
0.890 of the bound 1.784: a return of 1.576 against 1.532 for the reference policy and 1.483
for the scripted controller, delivery 1.000. The bound is loose; the reference policy is 0.859
of it. Neither run reaches 1.0: the optimum sees the true position and the learner a noisy one.

## The lambda ablation

`--lambda 0|0.95|1` runs the same program with another smoothing. Committed seed, final ratio on
the held-out episodes, `tiny` discrete and `small` continuous:

| `lambda` | `tiny`: first log point with ratio > 0.5 | `tiny`: mean of the 10 curve ratios | `tiny` final | `small` final |
|---|---|---|---|---|
| 0 (one-step TD) | update 60 | 0.710 | 0.961 | 0.874 |
| 0.95 (default) | update 15 | 0.949 | 0.959 | 0.886 |
| 1 (Monte Carlo) | update 15 | 0.962 | 0.965 | 0.881 |

The program owners' three-seed runs agree: `lambda = 0` is slower (the first ratio above 0.5
at update 45 to 60 against 15; mean curve ratio 0.77 against 0.96; `small` final 0.874 against
0.889), and `lambda = 1` is about equal to 0.95 (`tiny` 0.964 against 0.966, `small` 0.882
against 0.889). The `tiny` finals differ by less than their standard error (0.022). So GAE
clearly beats the one-step advantage. It shows no clear win over Monte-Carlo returns here,
which is expected where episodes are short (30 to 100 steps) and rewards are bounded: the
variance that `lambda < 1` removes is small. 
## Deviations from a reference setup

The library has no orthogonal initializer; weights are normal with standard deviation
`gain / sqrt(fan_in)`, the scale an orthogonal initialization has (`rl/network.rs`). `gamma` is
the world's discount (0.97 on `tiny`, 0.99 on `small`). Observations and returns are not
normalized.

## What to try next

Change `CLIP` or `EPOCHS` in `ppo.rs` and watch `KL` and `clip`.

## Next

[TD3](td3.md).
