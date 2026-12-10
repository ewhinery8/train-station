# Environments

## Purpose

The find-and-deliver world that every reinforcement-learning program in this track plays in,
written entirely in Tensor operations. An agent starts somewhere on a map, finds a pickup point
and carries the load to the depot, through slips, gusts and a noisy position sensor. The program
draws the map, drives it with a hand-written controller, compares the two reward modes, shows how
episodes end, checks determinism and prints the random and scripted baselines next to the best
possible score, so a learner's number has a scale. About 9 minutes with the program open.

PyTorch version: [`pytorch/reinforcement_learning/environments.py`](../../../crates/train-station-examples/pytorch/reinforcement_learning/environments.py)

## Prerequisites

[Tensors](../basics/tensors.md). No reinforcement-learning background is assumed.

## Tensor shapes

`N` is the number of lanes, independent copies of the world stepped together; `D` is 2 or 3.

| Name | Shape | dtype | Meaning |
|---|---|---|---|
| observation | `[N, O]` | F32 | `O` is 12 (tiny), 14 (small) or 20 (volume) |
| action, discrete | `[N, 1]` | I64 | index of one of `2D + 1` commands (+x, -x, +y, -y, ..., stay) |
| action, continuous | `[N, D]` | F32 | one command per axis, clamped to `[-1, 1]` |
| reward | `[N, 1]` | F32 | |
| `terminated`, `truncated` | `[N, 1]` | Bool | the two ways an episode ends |

## Steps

1. **The configuration.** A `Config` holds the grid (2D plane or 3D volume), the motion, the
   control mode, the reward mode, wall and rough-terrain density, wind strength, the episode
   limit, the discount factor `discount` (gamma) and four disturbances. `Motion::Cell` moves one
   grid cell per step; `Motion::Glide` keeps a continuous position and a velocity, so the agent
   has inertia. Control is independent of motion: `Discrete` picks one command, `Continuous`
   gives a thrust per axis. The disturbances: `slip` (the chance a command is replaced by a random one),
   `gust` (random wind noise, glide), `sensor` (noise in cells on the observed position, not on
   the state) and `quadratic_drag` (a drag that grows with speed, glide). Presets: `tiny` (5x5,
   Cell, discrete, sparse, limit 30, slip 0.3, sensor 0.7, mud on 40% of the map), `small`
   (10x10, Glide, continuous, dense, limit 100, slip 0.1, gust 0.04, sensor 0.3, quadratic drag
   0.3) and `volume` (6x6x4, Glide, dense, limit 150, slip 0.1, gust 0.03, sensor 0.2, drag 0.4,
   mud). `Config::calm` switches every disturbance off.
2. **The world.** `World::generate(config, 7)` makes the map once. Walls sit on a lattice of
   cells whose coordinates are all odd, so the free cells are always connected. A smooth sine
   field sets the wind and the rough bands (mud: more drag, half the grip, a small effort cost).
   A Glide step sets `v' = tanh(v (1 - drag) - q v |v| + 0.25 command grip + wind + gust)`
   (`tanh` is a smooth speed limit of 1 cell per step) and moves by `v'`, checking walls per
   axis so an agent slides along a wall. `Cell` motion rounds the same push stochastically, so
   grip 0.5 means a 50% chance to move. Start and pickup are redrawn each episode; the depot is
   fixed.
3. **A scripted controller.** It steps along the unblocked axis direction that most reduces the
   distance to the target. It reads only observation features. The trail is drawn with `*`.
4. **Sparse versus dense reward.** Sparse pays 1 on delivery. Dense adds a progress term
   `gamma Phi(s') - Phi(s)`, where `Phi` is minus the remaining distance over the longest axis,
   which adds no preference between policies (the program checks that it telescopes), minus a
   step cost (0.01) and the terrain effort. Those two are not shaping: they change the objective.
5. **Terminated, truncated, auto-reset.** `terminated` is a delivery, `truncated` is the episode
   limit. Learners stop bootstrapping on `terminated` only. A lane that ends is reset inside
   the same `step`: `final_observation` is the state before the reset, `next_observation` the
   new episode.
6. **A seed fixes everything.** Slips, gusts and sensor noise come from the same counter-based
   stream, so the same seed gives bit-identical observations; another seed does not.
7. **Baselines.** Random and scripted policies on 128 held-out episodes: the first episode of
   each of 128 lanes drawn from a seed that training never uses. 128 puts the standard error of
   a delivery rate near 0.9 at 0.027.
8. **The best possible score.** `Target::new` computes the optimum of those same 128 episodes,
   and `target.compare` pairs a policy with it episode by episode.

## Run

```sh
cargo run --release -p train-station-examples --bin environments -- --preset tiny
```

`--preset tiny|small|volume` (default `tiny`) and `--output DIRECTORY`. The program is
deterministic; every number below was produced in the release profile.

## Expected output (tiny; the trails and `Config` lines are trimmed)

```text
step 4: sparse versus dense reward
Sparse reward: return 0.413
Dense reward: return 0.967
summed shaping 1.26491, Phi change 1.26491
step 7: reference numbers on 128 held-out episodes
random   Evaluation { mean_return: 0.023, delivery_rate: 0.023, mean_steps: 29.641 }
scripted Evaluation { mean_return: 0.891, delivery_rate: 0.891, mean_steps: 16.883 }
step 8: the best possible score on the same episodes
optimum 0.674 (exact) | delivery 0.981 | steps 14.1
random   policy 0.016 +- 0.010 | optimum 0.674 (exact) | ratio 0.020 +- 0.012 | delivery 0.023 vs 0.981
scripted policy 0.587 +- 0.021 | optimum 0.674 (exact) | ratio 0.860 +- 0.029 | delivery 0.891 vs 0.981
```

## What "optimal" means

The optimum is for an oracle that sees the true state, not the noisy sensor, with the
environment's own dynamics, reward, discount and episode limit. Its kind depends on the motion.

* **Exact** (`tiny`). Cell motion with discrete actions is a finite chain: the state is the cell
  and the carry flag. The grip, wind, walls and slip are enumerated by calling the environment's
  own terrain lookup and wall sliding on every cell and command, and a backward dynamic program
  over the age gives the highest expected discounted return of any policy. It is an expectation:
  a lucky episode can beat it, the mean over episodes cannot.
* **Bound and reference** (`small`, `volume`). Glide has a continuous state, so no exact optimum
  is computed. The **bound** cannot be beaten by any policy in any realization: it grants the
  strongest clipped gust, the best drag and grip of any cell and the fewest steps the walls,
  the speed limit and the capture radius allow. It ignores mud, turning and re-acceleration, so
  it is loose. The **reference** is a policy (steering along shortest paths) run in the real
  noisy environment, so its return is achievable. The best possible score lies between them.
  The sensor noise limits every learner but not the oracle, so no learner reaches the optimum.

An episode that cannot be delivered within the limit even optimally counts as delivery 0.

| Preset | Random | Scripted | Reference | Bound or exact | Kind |
|---|---|---|---|---|---|
| tiny, return (delivery) | 0.016 (0.023) | 0.587 (0.891) | | 0.674 (0.981) | exact |
| small | 0.036 (0.023) | 1.483 (1.000) | 1.532 (1.000) | 1.784 (1.000) | bound |
| volume | -1.037 (0.016) | 1.223 (1.000) | 1.582 (1.000) | 2.003 (1.000) | bound |

Returns are discounted, over the 128 held-out episodes. The bound exceeds the reference by 16%
on `small` and 27% on `volume`; the reference takes 27 and 20 steps against 12 and 7 for the
bound. `Target::new` takes 1 ms on `tiny`, 45 ms on `small` and 80 ms on `volume` in the release
profile, including the reference policy's 128 episodes, so a program builds it once at startup.

## Using the optimum in an algorithm program

A program builds the target once, then evaluates against it at every log point:

```rust
let target = Target::new(&world)?;                       // once, at startup
let comparison = evaluate_against(&world, &target, |observation| act(observation))?;
say!(report, "{comparison}");                            // one comparison line
say!(report, "{}", curve_row(step, &comparison));        // one learning-curve row
record_comparison(&mut report, (step, &comparison))?;   // the same numbers as metric series
```

The held-out population is always the same 128 episodes (`EVALUATION_SEED`, never used in
training), so every point of a curve and every algorithm sees identical starts, pickups and
noise. The curve columns are `step, return, optimal, ratio, delivery, steps`: the mean discounted
return, the mean optimal return, the optimality ratio, the delivery rate and the mean episode
length. The ratio is the mean over solvable episodes of the policy's return over the optimal
return, so 1.0 is optimal and 0 is a policy that never scores. A ratio of 0.95 means the policy
earns on average 95% of the best possible return per episode; `+- se` is its standard error over
the episodes, so differences below about two standard errors are noise. Against a bound the ratio
cannot exceed 1 and a perfect learner stays below it; against `exact` it can only reach 1 on average.
The regret is the optimal return minus the policy's: what the policy leaves on the table.

## What to try next

Run `--preset small` and `--preset volume` and read the maps. Switch a disturbance off with
`Config::calm` and watch the scripted return and the optimum move.

## Next

[DQN](dqn.md).
