# Reinforcement learning

Five programs share one find-and-deliver world: an agent finds a pickup point and carries the
load to a depot across open ground, rough terrain and walls, through slips, gusts and a noisy
position sensor. The world is a batch of independent lanes written entirely in Tensor operations.
Each program teaches one algorithm, has one guide in this directory and ends by checking, on
held-out episodes, that the trained policy comes close to the best possible score. Run them from
the workspace root.

| Guide | Teaches | Run |
|---|---|---|
| [Environments](environments.md) | the world, its reward modes, episode ends, baselines, the optimum | `cargo run --release -p train-station-examples --bin environments` |
| [DQN](dqn.md) | discrete actions: Q values, replay, a Double DQN target | `cargo run --release -p train-station-examples --bin dqn` |
| [PPO](ppo.md) | policy gradient with a clipped objective and GAE, discrete or continuous | `cargo run --release -p train-station-examples --bin ppo` |
| [TD3](td3.md) | continuous actions: twin critics, a deterministic actor | `cargo run --release -p train-station-examples --bin td3` |
| [SAC](sac.md) | continuous actions: a stochastic actor with a learned entropy bonus | `cargo run --release -p train-station-examples --bin sac` |

`ppo --actions continuous` runs PPO on the continuous world.

## Recommended order

1. `environments`, because every other program uses its world, observation and baselines.
2. `dqn`, which introduces the value-based vocabulary (Bellman target, replay, target network).
3. `ppo`, a policy-gradient method that needs no replay and handles both action types.
4. `td3`, then `sac`, which learn from replay with continuous actions and build on the `dqn`
   vocabulary; `sac` builds on `td3`.

## Algorithms side by side

Discrete actions run on `tiny`, continuous actions on `small`. The ratio is the held-out
return over the best possible return (1.0 is optimal); see [Environments](environments.md).
On `tiny` the optimum is exact; on `small` it is a loose bound that no policy reaches, and the
reference policy (path steering on the same noisy observation) scores 0.859 of it.

| Program | Actions | Preset | Held-out ratio (three seeds) |
|---|---|---|---|
| `dqn` | discrete | `tiny` | 0.955 to 0.971 |
| `ppo` | discrete | `tiny` | 0.959 to 0.967 |
| `ppo --actions continuous` | continuous | `small` | 0.886 to 0.890 |
| `td3` | continuous | `small` | 0.853 to 0.873 |
| `sac` | continuous | `small` | 0.859 to 0.864 |

On `small`, PPO, TD3 and SAC reach 0.99 to 1.03 of the reference policy's return. The seed
ranges are the program owners' measurements; each guide quotes the committed-seed run it shows.
Every program uses a fixed seed and is deterministic. Run times are on the development host in
the release profile, a few minutes each, and depend on the host. Each guide lists the options its
program accepts. See the [tutorial index](../README.md).
