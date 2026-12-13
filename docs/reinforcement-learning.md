# <img src="assets/icons/yard.png" height="44" align="absmiddle" alt=""> Reinforcement learning

Five example programs train agents in one find-and-deliver world written entirely in Tensor
operations. Each teaches one algorithm and ends by checking, on held-out episodes, that the trained
policy comes close to the best possible score.

## At a glance

| Program | Teaches | Actions, preset | Held-out ratio (three seeds) |
|---|---|---|---|
| [`environments`](#environments) | the world, reward modes, episode ends, baselines, the optimum | both | scripted 0.860 |
| [`dqn`](#dqn) | Q values, replay, a Double DQN target | discrete, `tiny` | 0.955 to 0.971 |
| [`ppo`](#ppo) | clipped policy gradient with GAE | discrete, `tiny` | 0.959 to 0.967 |
| `ppo --actions continuous` | the same, Gaussian policy | continuous, `small` | 0.886 to 0.890 |
| [`td3`](#td3) | twin critics, a deterministic actor | continuous, `small` | 0.853 to 0.873 |
| [`sac`](#sac) | a stochastic actor with a learned entropy bonus | continuous, `small` | 0.859 to 0.864 |

- **Run:** `cargo run --release -p train-station-examples --bin <name>` from the workspace root.
  Each takes a few minutes in the release profile.
- **Ratio:** held-out return over the best possible return; 1.0 is optimal. On `tiny` the optimum
  is exact; on `small` it is a loose bound that the reference policy reaches 0.859 of. On `small`,
  PPO, TD3 and SAC reach 0.99 to 1.03 of the reference policy's return.
- **Order:** `environments`, `dqn`, `ppo`, `td3`, then `sac`.
- **Shared options:** `--preset tiny|small|volume` and `--output DIRECTORY`. Every program uses a
  fixed seed and is deterministic; it writes `summary.txt` and `metrics.csv`.
- **Shared kit:** the world, replay, rollouts, heads and evaluation live in
  [`src/rl/`](../crates/train-station-examples/src/rl/); parameter stores, `AdamW`,
  `clip_global_norm` and `huber_loss` in the
  [examples library](../crates/train-station-examples/src/). The PyTorch twins share
  [`world.py`](../crates/train-station-examples/pytorch/reinforcement_learning/world.py), a
  bit-exact port of the world, so maps, held-out episodes and the optimum match.

## Environments

A batch of independent lanes, each an agent that finds a pickup point and carries the load to a
depot across open ground, mud and walls, through slips, gusts and a noisy position sensor.

| Preset | Grid, motion | Default actions, reward | Episode limit |
|---|---|---|---|
| `tiny` | 5x5, `Motion::Cell` (one cell per step) | discrete, sparse | 30 |
| `small` | 10x10, `Motion::Glide` (position and velocity) | continuous, dense | 100 |
| `volume` | 6x6x4, `Motion::Glide` | continuous, dense | 150 |

- **Episode ends:** `terminated` is a delivery, `truncated` the episode limit. Learners stop
  bootstrapping on `terminated` only. A finished lane resets inside `step`; `final_observation`
  holds the state before the reset.
- **Reward:** sparse pays 1 on delivery; dense adds potential-based progress (which telescopes and
  changes no preference), a step cost and terrain effort.
- **Best possible score:** `Target::new` computes it once at startup for the 128 held-out episodes
  (a seed training never uses). `tiny` gets an exact dynamic-programming optimum; glide presets
  get a bound no policy can beat plus a reachable reference policy.
- **Result:** on `tiny`, random reaches 0.020 of the exact optimum 0.674 and the scripted
  controller 0.860.

| Preset | Random | Scripted | Reference | Optimum (kind) |
|---|---|---|---|---|
| `tiny`, return (delivery) | 0.016 (0.023) | 0.587 (0.891) | | 0.674 (0.981), exact |
| `small` | 0.036 (0.023) | 1.483 (1.000) | 1.532 (1.000) | 1.784 (1.000), bound |
| `volume` | -1.037 (0.016) | 1.223 (1.000) | 1.582 (1.000) | 2.003 (1.000), bound |

- **Run:** `cargo run --release -p train-station-examples --bin environments -- --preset tiny`
- **Key APIs:** `Environment::step` on batched `[N, O]` observations, `Tensor::stack`, Bool
  tensors for episode ends, the counter-based random stream, `Target::new` and `evaluate_against`.
- **Source:**
  [`environments.rs`](../crates/train-station-examples/src/bin/reinforcement_learning/environments.rs),
  world in [`rl/world.rs`](../crates/train-station-examples/src/rl/world.rs), optimum in
  [`rl/optimum.rs`](../crates/train-station-examples/src/rl/optimum.rs). PyTorch twin:
  [`environments.py`](../crates/train-station-examples/pytorch/reinforcement_learning/environments.py).

## DQN

A deep Q network (Mnih et al., 2015) scores every discrete command in a state and acts greedily.
The stable modern form: a Double DQN target, Huber loss, a 100,000-row replay buffer, a
Polyak-averaged target network (`tau = 0.005`) and epsilon decaying from 1.0 to 0.05.

- **Run:** `cargo run --release -p train-station-examples --bin dqn`
- **Result:** 0.971 +- 0.022 of the exact optimum on `tiny` (delivery 0.953 against 0.981), in
  about 2 minutes. The run fails below 0.85.
- **Key APIs:** `Tensor::argmax` and `gather` for the taken command's Q value, `detach` for the
  constant target `y`, `no_grad` for collection, `backward` with `clip_global_norm` and `AdamW`;
  `Parameters::frozen_copy` and `soft_update_from` for the target network; `double_dqn_value` and
  `bellman_target` in [`rl/critic.rs`](../crates/train-station-examples/src/rl/critic.rs).
- **Source:** [`dqn.rs`](../crates/train-station-examples/src/bin/reinforcement_learning/dqn.rs).
  PyTorch twin:
  [`dqn.py`](../crates/train-station-examples/pytorch/reinforcement_learning/dqn.py).

## PPO

Proximal policy optimization (Schulman et al., 2017) collects a rollout from 128 lanes, estimates
advantages with GAE (`lambda = 0.95`), takes several clipped passes (`clip 0.2`, early stop at KL
0.02) and discards the rollout. No replay; categorical or Gaussian policy.

- **Run:** `cargo run --release -p train-station-examples --bin ppo` (add
  `-- --actions continuous` for the Gaussian policy on `small`; `--lambda 0..1` sets GAE).
- **Result:** discrete 0.959 +- 0.023 of the exact optimum on `tiny`; continuous 0.886 +- 0.005 of
  the bound on `small`, a return of 1.576 against the reference policy's 1.532.
- **Lambda ablation (committed seed):** `lambda = 0` first passes ratio 0.5 at update 60 against
  15 for 0.95 and 1, so GAE clearly beats the one-step advantage; 0.95 and 1 end within noise.
- **Key APIs:** `no_grad` rollouts, `log_softmax` and Gumbel-`argmax` sampling in
  [`rl/heads.rs`](../crates/train-station-examples/src/rl/heads.rs), `exp` for the probability
  ratio, one `backward` through actor and critic, `AdamW` with a linearly annealed rate;
  `collect_rollout` and `generalized_advantage` in
  [`rl/rollout.rs`](../crates/train-station-examples/src/rl/rollout.rs).
- **Source:** [`ppo.rs`](../crates/train-station-examples/src/bin/reinforcement_learning/ppo.rs).
  PyTorch twin:
  [`ppo.py`](../crates/train-station-examples/pytorch/reinforcement_learning/ppo.py).

## TD3

Twin delayed DDPG (Fujimoto et al., 2018): a deterministic actor outputs a thrust per axis and two
critics score it from a 200,000-row replay buffer. Three guards against overestimation: the smaller
of two target critics, target-policy smoothing noise and an actor update on every second step.

- **Run:** `cargo run --release -p train-station-examples --bin td3`
- **Result:** 0.853 +- 0.012 of the bound on `small` (return 1.517 against the reference policy's
  1.532), delivery 0.977. The run fails below 0.8. Validated on `small` only.
- **Key APIs:** the actor loss reads the critics through `TwinCritic::frozen_online` (detached
  views, so only the actor's six tensors get gradients), `Tensor::gradients` with
  `GradientOptions`, `no_grad` target computation, `mse_loss`, `AdamW`, and `soft_update` for the
  three target networks; `TwinCritic` and `smoothed_action` in
  [`rl/critic.rs`](../crates/train-station-examples/src/rl/critic.rs).
- **Source:** [`td3.rs`](../crates/train-station-examples/src/bin/reinforcement_learning/td3.rs).
  PyTorch twin:
  [`td3.py`](../crates/train-station-examples/pytorch/reinforcement_learning/td3.py).

## SAC

Soft actor-critic (Haarnoja et al., 2018): a stochastic `tanh`-squashed Gaussian actor maximizes
return plus `alpha` times entropy against twin critics. `alpha` is learned so the entropy settles at
the target of minus the number of axes (-2).

- **Run:** `cargo run --release -p train-station-examples --bin sac`
- **Result:** 0.859 +- 0.005 of the bound on `small` (return 1.528 against the reference policy's
  1.532), delivery 1.000. The run fails below 0.75.
- **Key APIs:** reparameterized sampling (`exp`, `tanh`), a squash-corrected log density that stays
  finite for large inputs (`squashed_log_prob`) and a smooth log-std range (`soft_log_std`) in
  [`rl/heads.rs`](../crates/train-station-examples/src/rl/heads.rs); `soft_target`, `SoftActor`
  and `Temperature` in [`rl/soft.rs`](../crates/train-station-examples/src/rl/soft.rs);
  `Tensor::gradients` through frozen critic views; `AdamW`.
- **Source:** [`sac.rs`](../crates/train-station-examples/src/bin/reinforcement_learning/sac.rs).
  PyTorch twin:
  [`sac.py`](../crates/train-station-examples/pytorch/reinforcement_learning/sac.py).

## Reading a run

Every program prints a learning curve with the columns `step, return, optimal, ratio, delivery,
steps`, followed by its own health numbers after `|`, and a final `learned:` line.

| Column | Meaning |
|---|---|
| `return`, `optimal` | mean discounted return of the policy and of the optimum on the 128 held-out episodes |
| `ratio` | mean per-episode return over the optimal return, with `+- se` the standard error; differences under two standard errors are noise |
| `delivery`, `steps` | delivery rate and mean episode length |

`ensure_near_optimum` fails the run unless the ratio clears the program's floor, beats the random
and untrained policies by 0.3 and delivers more often than both. No learner reaches 1.0: the
optimum sees the true position, the learner a noisy one.

The weights use scaled normal initialization (`gain / sqrt(fan_in)`, the scale of an orthogonal
initializer, which the library does not provide); see
[`rl/network.rs`](../crates/train-station-examples/src/rl/network.rs). Timings against the PyTorch
twins are in [Performance](performance.md#timing-comparison).
