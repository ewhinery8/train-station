# Support ledger

Generated from [`support-ledger.json`](support-ledger.json) (schema [`support-ledger.schema.json`](support-ledger.schema.json), version 1.0.0) by `train-station-validate ledger`. Do not edit by hand: a test fails when this file or the JSON differs from the generator's output.

Regenerate with `cargo run --release -p train-station-validation --bin train-station-validate -- ledger`; add `--check` to compare without writing, and `--require-complete` for the coverage gate (non-zero exit for missing seed witnesses, composition or parity findings, or unclassified entries).

## Ledger coverage verdict: COMPLETE

0 composition and parity blocking findings and 0 unclassified operations. Required composition cells and every in-scope CPU dtype/forward/VJP cell are checked. Parity blockers are listed under Limitations. Hardware-deferred evidence is never a pass.

This verdict classifies obligations; it does not execute them or certify delivered parity. Native compatibility, independent accuracy, configuration invariance and mutation/failure results require their own validation reports.

No required composition path is missing from the ledger.

## Required tier on the CPU

Operations are the registered catalog operations that have ledger rows.

| Dtype | Declared or validated | Forward supported | VJP supported |
|---|---|---|---|
| f32 | 128 | 128 | 101 |
| bool | 103 | 93 | 0 |
| i64 | 114 | 109 | 0 |

## Composition rows

An independently written specification of the 17 rows of the step 98 matrix (not derived from the generated rows) names each row's primitives, the cells it needs and the recipes and tests that exercise it. Each primitive is checked against the catalog and the ledger. `satisfied` checks declarations and file presence, not executed composition acceptance or all-dtype parity. An alternative is an optional route (for example a stateless fused operation); only required primitives block.

| Row | Capability | Steps | Status | Required primitives | Blocking |
|---|---|---|---|---|---|
| 1 | Dense/MLP, residual projections | 19/28/29/89 | satisfied | 12 | 0 |
| 2 | Conv1d/Conv2d and a small residual CNN | 91 | satisfied | 6 | 0 |
| 3 | Max/average/global pooling; constant padding | 30/33/34 | satisfied | 7 | 0 |
| 4 | Embedding and one-hot labels | 31/35/36/39 | satisfied | 5 | 0 |
| 5 | BatchNorm, LayerNorm, GroupNorm, RMSNorm | 27/30/32 | satisfied | 10 | 0 |
| 6 | Vanilla RNN, GRU and LSTM cells | 28/29/33/34/89 | satisfied | 9 | 0 |
| 7 | Multi-head self/cross attention and transformer block | 28/29/32/39/89 | satisfied | 17 | 0 |
| 8 | Dropout and initialization | 25/28/42 | satisfied | 8 | 0 |
| 9 | MSE, MAE, Huber/smooth-L1, L1/L2 penalties, cosine loss | 27/28/30/32 | satisfied | 12 | 0 |
| 10 | BCE with logits / softplus | 97 | satisfied | 6 | 0 |
| 11 | NLL / cross-entropy and KL-style loss | 28/30/32/35 | satisfied | 15 | 0 |
| 12 | SGD, Adam/AdamW, RMSProp/Adagrad, AMSGrad | 20/21/27/95/97 | satisfied | 10 | 0 |
| 13 | Training loop and batching | 21/31/32/35/42/97 | satisfied | 15 | 0 |
| 14 | Tensor persistence and user-owned checkpoints | 99/100/101 | satisfied | 3 | 0 |
| 15 | PPO with a Tensor simulator | 42/104 | satisfied | 13 | 0 |
| 16 | DQN with a Tensor simulator | 35/42/105 | satisfied | 13 | 0 |
| 17 | TD3 with a Tensor simulator | 42/106 | satisfied | 11 | 0 |

### Row 1: Dense/MLP, residual projections

Recipes: `docs/tutorials/models_and_training/training_loop.md`, `docs/tutorials/models_and_training/models.md`. Tests: `crates/train-station-examples/tests/blocks.rs`, `crates/train-station-examples/tests/composition/main.rs`, `crates/train-station-examples/tests/norm_statistics.rs`, `crates/train-station-examples/tests/pooling_and_composition.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `matmul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `linear` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `bmm` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `add` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `relu` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `tanh` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sigmoid` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `gelu` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `silu` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `reshape` | api |  | satisfied | batched prefixes; evidence `crates/train-station-examples/tests/blocks.rs`, `crates/train-station-examples/tests/attention_embedding.rs` |
| `detach and requires_grad` | api |  | satisfied | frozen inputs; evidence `crates/train-station-examples/tests/gradtrack.rs`, `crates/train-station-examples/tests/training.rs` |

### Row 2: Conv1d/Conv2d and a small residual CNN

Recipes: `docs/tutorials/models_and_training/models.md`. Tests: `crates/train-station-examples/tests/convolution.rs`, `crates/train-station-examples/tests/blocks.rs`, `crates/train-station-examples/tests/norm_statistics.rs`, `crates/train-station-examples/tests/network_faults.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `conv1d` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `conv2d` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `add` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sum_dims` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `relu` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `reshape and permute` | api |  | satisfied | layout changes around convolution; evidence `crates/train-station-examples/tests/blocks.rs`, `crates/train-station-examples/tests/attention_embedding.rs` |

### Row 3: Max/average/global pooling; constant padding

Recipes: `docs/tutorials/models_and_training/models.md`. Tests: `crates/train-station-examples/tests/composition/main.rs`, `crates/train-station-examples/tests/pooling_and_composition.rs`, `crates/train-station-examples/tests/max_pooling_options.rs`, `crates/train-station-examples/tests/average_pooling_options.rs`, `crates/train-station-examples/tests/average_divisor_override.rs`, `crates/train-station-examples/tests/network_faults.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `unfold` | ledger_only | f32 forward S; f32 vjp S | satisfied | view recorded only in the ledger |
| `max` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mean` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sum_dims` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `div` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `fill` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `set_index` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `concatenate` | operation | f32 forward S; f32 vjp S | alternative-satisfied | alternative to functional indexed replacement for constant padding |

### Row 4: Embedding and one-hot labels

Recipes: `docs/tutorials/models_and_training/models.md`, `docs/tutorials/basics/tensors.md`. Tests: `crates/train-station-examples/tests/attention_embedding.rs`, `crates/train-station-examples/tests/norm_recurrent_edges/embedding.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `index_select` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `gather` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `scatter` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `fill` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `reshape` | api |  | satisfied | flattening token indices; evidence `crates/train-station-examples/tests/blocks.rs`, `crates/train-station-examples/tests/attention_embedding.rs` |

### Row 5: BatchNorm, LayerNorm, GroupNorm, RMSNorm

Recipes: `docs/tutorials/models_and_training/models.md`, `docs/tutorials/runtime_and_performance/ease_vs_speed.md`. Tests: `crates/train-station-examples/tests/blocks.rs`, `crates/train-station-examples/tests/norm_statistics.rs`, `crates/train-station-examples/tests/fused_execution.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `mean` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `var` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `square` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sqrt` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `rsqrt` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `add` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sub` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `div` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `layer_norm` | operation | f32 forward S; f32 vjp S | alternative-satisfied | stateless fused operation, step 90 |
| `rms_norm` | operation | f32 forward S; f32 vjp S | alternative-satisfied | stateless fused operation, step 90 |
| `no_grad` | api |  | satisfied | user-owned running statistics; evidence `crates/train-station-examples/tests/gradtrack.rs`, `crates/train-station-examples/tests/training.rs` |

### Row 6: Vanilla RNN, GRU and LSTM cells

Recipes: `docs/tutorials/models_and_training/models.md`, `docs/tutorials/models_and_training/training_loop.md`. Tests: `crates/train-station-examples/tests/recurrent_sequence.rs`, `crates/train-station-examples/tests/dropout_recurrent.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `matmul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sigmoid` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `tanh` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `add` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `select` | ledger_only | f32 forward S; f32 vjp S | satisfied | view recorded only in the ledger |
| `index` | ledger_only | f32 forward S; f32 vjp S | satisfied | view recorded only in the ledger |
| `concatenate` | operation | f32 forward S; f32 vjp S | satisfied | F32 and typed join source includes exact output/VJP oracles, transpose tails and ISA/team invariance (compose_matrix, cases/join_typed, oracle/invariance/copy_tiles); implementation is lint-checked, runtime acceptance and published ledger generation are deferred; tests/compose_views.rs is additional LibTorch evidence; evidence `crates/train-station-validation/tests/compose_views.rs` |
| `detach` | api |  | satisfied | truncated BPTT; evidence `crates/train-station-examples/tests/gradtrack.rs`, `crates/train-station-examples/tests/training.rs` |

### Row 7: Multi-head self/cross attention and transformer block

Recipes: `docs/tutorials/models_and_training/models.md`. Tests: `crates/train-station-examples/tests/attention_embedding.rs`, `crates/train-station-examples/tests/transformer_block.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `matmul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `bmm` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `softmax` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `masked_fill` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `where_cond` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `add` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `gelu` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mean` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `var` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `gather` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `arange` | operation | i64 forward S | satisfied |  |
| `le` | operation | f32 forward S; i64 forward S | satisfied |  |
| `gt` | operation | f32 forward S; i64 forward S | satisfied |  |
| `logical_and` | operation | bool forward S | satisfied |  |
| `logical_not` | operation | bool forward S | satisfied |  |
| `scaled_dot_product_attention` | operation | f32 forward S; f32 vjp S | alternative-satisfied | stateless fused operation, step 90 |
| `reshape and transpose` | api |  | satisfied | head split and merge; evidence `crates/train-station-examples/tests/blocks.rs`, `crates/train-station-examples/tests/attention_embedding.rs` |

### Row 8: Dropout and initialization

Recipes: `docs/tutorials/models_and_training/models.md`. Tests: `crates/train-station-examples/tests/dropout_recurrent.rs`, `crates/train-station-examples/tests/transformer_block.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `uniform` | operation | f32 forward S | satisfied |  |
| `normal` | operation | f32 forward S | satisfied |  |
| `ge` | operation | f32 forward S; i64 forward S | satisfied |  |
| `cast` | operation | bool forward S | satisfied |  |
| `where_cond` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `div` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `fill` | operation | f32 forward S; f32 vjp S | satisfied |  |

### Row 9: MSE, MAE, Huber/smooth-L1, L1/L2 penalties, cosine loss

Recipes: `docs/tutorials/models_and_training/losses_and_optimizers.md`. Tests: `crates/train-station-examples/tests/loss_policies.rs`, `crates/train-station-examples/tests/loss_stability.rs`, `crates/train-station-examples/tests/losses.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `sub` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `abs` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `square` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mean` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sum` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `where_cond` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `norm` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `clamp` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sqrt` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `div` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `gt` | operation | f32 forward S; i64 forward S | satisfied |  |

### Row 10: BCE with logits / softplus

Recipes: `docs/tutorials/models_and_training/losses_and_optimizers.md`. Tests: `crates/train-station-examples/tests/loss_stability.rs`, `crates/train-station-examples/tests/losses.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `logaddexp` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `neg` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sub` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `add` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mean` | operation | f32 forward S; f32 vjp S | satisfied |  |

### Row 11: NLL / cross-entropy and KL-style loss

Recipes: `docs/tutorials/models_and_training/losses_and_optimizers.md`. Tests: `crates/train-station/src/ops/cross_entropy/tests/weight_tests/mod.rs`, `crates/train-station/src/ops/cross_entropy/tests/row_tests.rs`, `crates/train-station/src/ops/cross_entropy/tests/dtype_tests.rs`, `crates/train-station/tests/cross_entropy/main.rs`, `crates/train-station-validation/src/correctness/oracle/invariance/cross_entropy/tests/mod.rs`, `crates/train-station-examples/tests/class_loss_checks.rs`, `crates/train-station-examples/tests/loss_policies.rs`, `crates/train-station-examples/tests/class_losses.rs`, `crates/train-station-examples/tests/loss_stability.rs`, `crates/train-station-examples/tests/losses.rs`, `crates/train-station-examples/tests/fused_execution.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `log_softmax` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `logsumexp` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `gather` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `where_cond` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sum` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mean` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `log` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `exp` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sub` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `div` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `eq` | operation | f32 forward S; i64 forward S | satisfied |  |
| `ne` | operation | f32 forward S; i64 forward S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `cast` | operation | i64 forward S | satisfied |  |
| `cross_entropy` | operation | f32 forward S; f32 vjp S | alternative-satisfied | stateless fused operation, step 90; S17.52 canonical F32 SIMD rows, S17.51 F64/F16/BF16 forward/requested VJPs, and S17.53 class weight, Byte and probability targets (runtime acceptance deferred) |

### Row 12: SGD, Adam/AdamW, RMSProp/Adagrad, AMSGrad

Recipes: `docs/tutorials/models_and_training/losses_and_optimizers.md`. Tests: `crates/train-station-examples/tests/optimizers/main.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `add` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sub` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `div` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sqrt` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `square` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `maximum` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `copy_f32` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `fill` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `no_grad and detach` | api |  | satisfied | state updates outside the graph; evidence `crates/train-station-examples/tests/gradtrack.rs`, `crates/train-station-examples/tests/training.rs` |

### Row 13: Training loop and batching

Recipes: `docs/tutorials/models_and_training/training_loop.md`, `docs/tutorials/models_and_training/losses_and_optimizers.md`. Tests: `crates/train-station-examples/tests/training.rs`, `crates/train-station-examples/tests/artifact_and_data.rs`, `crates/train-station-examples/tests/loop_policies.rs`, `crates/train-station-examples/tests/optimizers/main.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `randperm` | operation | i64 forward S | satisfied |  |
| `randint` | operation | i64 forward S | satisfied |  |
| `index_select` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `isfinite` | operation | f32 forward S | satisfied |  |
| `all` | operation | bool forward S | satisfied |  |
| `logical_and` | operation | bool forward S | satisfied |  |
| `norm` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sum` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mean` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `div` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sqrt` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `where_cond` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `minimum` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `backward and zero_grad` | api |  | satisfied | accumulation and clearing; evidence `crates/train-station-examples/tests/gradtrack.rs`, `crates/train-station-examples/tests/training.rs` |

### Row 14: Tensor persistence and user-owned checkpoints

Recipes: `docs/tutorials/basics/save_and_load_tensors.md`, `docs/tutorials/models_and_training/save_and_load_models.md`. Tests: `crates/train-station-examples/tests/persistence.rs`, `crates/train-station-examples/tests/checkpoint.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `typed streaming bridge` | api |  | satisfied | F32, Bool and I64 exact round trips; evidence `crates/train-station/tests/bridge.rs` |
| `standard JSON` | api |  | satisfied | exact dtype and value round trips; evidence `crates/train-station/tests/json_io.rs` |
| `indexed binary archives` | api |  | satisfied | selectable metadata and mandatory reload fields; evidence `crates/train-station/tests/binary_io.rs`, `crates/train-station/tests/binary_io_faults.rs`, `crates/train-station/tests/binary_io_limits.rs`, `crates/train-station/tests/binary_io_files.rs` |

### Row 15: PPO with a Tensor simulator

Recipes: `docs/tutorials/reinforcement_learning/ppo.md`. Tests: `crates/train-station-examples/tests/rl_world.rs`, `crates/train-station-examples/tests/rl_dynamics.rs`, `crates/train-station-examples/tests/rl_optimum.rs`, `crates/train-station-examples/tests/rl_policy.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `normal` | operation | f32 forward S | satisfied |  |
| `uniform` | operation | f32 forward S | satisfied |  |
| `exp` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `log` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `minimum` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `clamp` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `tanh` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `matmul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mean` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `square` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sub` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `detach` | api |  | satisfied | frozen rollout data; evidence `crates/train-station-examples/tests/gradtrack.rs`, `crates/train-station-examples/tests/training.rs` |

### Row 16: DQN with a Tensor simulator

Recipes: `docs/tutorials/reinforcement_learning/dqn.md`. Tests: `crates/train-station-examples/tests/rl_data.rs`, `crates/train-station-examples/tests/rl_critic.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `randint` | operation | i64 forward S | satisfied |  |
| `argmax` | operation | f32 forward S | satisfied |  |
| `gather` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `max` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `maximum` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `abs` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `where_cond` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `index_select` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `set_index` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `sub` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `add` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `detach` | api |  | satisfied | independent target network; evidence `crates/train-station-examples/tests/gradtrack.rs`, `crates/train-station-examples/tests/training.rs` |

### Row 17: TD3 with a Tensor simulator

Recipes: `docs/tutorials/reinforcement_learning/td3.md`, `docs/tutorials/reinforcement_learning/sac.md`. Tests: `crates/train-station-examples/tests/rl_data.rs`, `crates/train-station-examples/tests/rl_critic.rs`, `crates/train-station-examples/tests/rl_sac.rs`.

| Primitive | Kind | Needs | Status | Detail |
|---|---|---|---|---|
| `tanh` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `minimum` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `clamp` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `matmul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `add` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `mul` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `normal` | operation | f32 forward S | satisfied |  |
| `mean` | operation | f32 forward S; f32 vjp S | satisfied |  |
| `index_select` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `set_index` | operation | f32 forward S; f32 vjp S; i64 forward S | satisfied |  |
| `detach and selective gradients` | api |  | satisfied | frozen critic parameters; evidence `crates/train-station-examples/tests/gradtrack.rs`, `crates/train-station-examples/tests/training.rs` |

## Optional tiers and devices

- **f64** (steps 38): D1 requires the PyTorch 2.14 CPU F64 set per shipped operation, including defined VJPs. The coverage lists below come from the grid; a supported cell is an obligation, not an executed pass or a complete training claim.
  - `f64` forward: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, all, any, arange, argmax, argmin, asin, asinh, atan, atan2, atanh, bmm, cast, cast_f64_to_f32, clamp, compact, concatenate, conv1d, conv2d, copy_f64, copy_host, cos, cosh, cross_entropy, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gelu, gt, index_select, isfinite, isinf, isnan, layer_norm, le, leaky_relu, lerp, linear, linspace, log, log10, log1p, log2, log_softmax, logaddexp, logical_and, logical_not, logical_or, logsumexp, lt, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, mean, min, min_all, min_dim, minimum, mul, mul_scalar, ne, neg, norm, normal, pow, pow_scalar, product, randint, randperm, reciprocal, relu, remainder, remainder_scalar, rms_norm, rsqrt, scaled_dot_product_attention, scatter, scatter_add, set_index, sigmoid, sign, silu, sin, sinh, softmax, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, uniform, var, where_cond; VJP: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, asin, asinh, atan, atan2, atanh, bmm, cast, cast_f64_to_f32, clamp, compact, concatenate, conv1d, conv2d, copy_f64, copy_host, cos, cosh, cross_entropy, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, gelu, index_select, layer_norm, leaky_relu, lerp, linear, log, log10, log1p, log2, log_softmax, logaddexp, logsumexp, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, mean, min, min_all, min_dim, minimum, mul, mul_scalar, neg, norm, pow, pow_scalar, product, reciprocal, relu, remainder, remainder_scalar, rms_norm, rsqrt, scaled_dot_product_attention, scatter, scatter_add, set_index, sigmoid, sign, silu, sin, sinh, softmax, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, var, where_cond
- **half** (steps 40): D1 requires the PyTorch 2.14 CPU F16/BF16 set per shipped operation, including defined VJPs. The coverage lists below come from the grid. Mixed precision uses explicit casts and dtype options; no autocast or gradient scaler exists. A supported cell is an obligation, not an executed pass.
  - `f16` forward: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, all, any, arange, argmax, argmin, asin, asinh, atan, atan2, atanh, bmm, cast, clamp, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cross_entropy, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gelu, gt, index_select, isfinite, isinf, isnan, layer_norm, le, leaky_relu, lerp, linear, linspace, log, log10, log1p, log2, log_softmax, logaddexp, logical_and, logical_not, logical_or, logsumexp, lt, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, mean, min, min_all, min_dim, minimum, mul, mul_scalar, ne, neg, norm, normal, pow, pow_scalar, product, randint, randperm, reciprocal, relu, remainder, remainder_scalar, rms_norm, rsqrt, scaled_dot_product_attention, scatter, scatter_add, set_index, sigmoid, sign, silu, sin, sinh, softmax, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, uniform, var, where_cond; VJP: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, asin, asinh, atan, atan2, atanh, bmm, cast, clamp, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cross_entropy, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, gelu, index_select, layer_norm, leaky_relu, lerp, linear, log, log10, log1p, log2, log_softmax, logaddexp, logsumexp, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, mean, min, min_all, min_dim, minimum, mul, mul_scalar, neg, norm, pow, pow_scalar, product, reciprocal, relu, remainder, remainder_scalar, rms_norm, rsqrt, scaled_dot_product_attention, scatter, scatter_add, set_index, sigmoid, sign, silu, sin, sinh, softmax, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, var, where_cond
  - `bf16` forward: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, all, any, arange, argmax, argmin, asin, asinh, atan, atan2, atanh, bmm, cast, clamp, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cross_entropy, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gelu, gt, index_select, isfinite, isinf, isnan, layer_norm, le, leaky_relu, lerp, linear, linspace, log, log10, log1p, log2, log_softmax, logaddexp, logical_and, logical_not, logical_or, logsumexp, lt, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, mean, min, min_all, min_dim, minimum, mul, mul_scalar, ne, neg, norm, normal, pow, pow_scalar, product, randint, randperm, reciprocal, relu, remainder, remainder_scalar, rms_norm, rsqrt, scaled_dot_product_attention, scatter, scatter_add, set_index, sigmoid, sign, silu, sin, sinh, softmax, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, uniform, var, where_cond; VJP: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, asin, asinh, atan, atan2, atanh, bmm, cast, clamp, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cross_entropy, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, gelu, index_select, layer_norm, leaky_relu, lerp, linear, log, log10, log1p, log2, log_softmax, logaddexp, logsumexp, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, mean, min, min_all, min_dim, minimum, mul, mul_scalar, neg, norm, pow, pow_scalar, product, reciprocal, relu, remainder, remainder_scalar, rms_norm, rsqrt, scaled_dot_product_attention, scatter, scatter_add, set_index, sigmoid, sign, silu, sin, sinh, softmax, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, var, where_cond
- **complex** (steps 41): D1 requires the PyTorch 2.14 CPU C64/C128 set per shipped operation, including defined VJPs. The coverage lists below come from the grid; a supported cell is an obligation, not an executed pass or a complete training claim.
  - `c64` forward: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, all, any, asin, asinh, atan, atanh, bmm, cast, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cumprod, cumsum, div, div_scalar, eq, exp, exp2, expm1, fill, gather, index_select, isfinite, isinf, isnan, lerp, linear, linspace, log, log10, log1p, log2, logaddexp, logical_and, logical_not, logical_or, logsumexp, masked_fill, masked_scatter, masked_select, matmul, mean, mul, mul_scalar, ne, neg, norm, normal, pow, pow_scalar, product, reciprocal, rms_norm, rsqrt, scatter, scatter_add, set_index, sigmoid, silu, sin, sinh, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, uniform, var, where_cond; VJP: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, asin, asinh, atan, atanh, bmm, cast, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cumprod, cumsum, div, div_scalar, exp, exp2, expm1, fill, gather, index_select, lerp, linear, log, log10, log1p, log2, logaddexp, logsumexp, masked_fill, masked_scatter, masked_select, matmul, mean, mul, mul_scalar, neg, norm, pow, pow_scalar, product, reciprocal, rms_norm, rsqrt, scatter, scatter_add, set_index, sigmoid, sin, sinh, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, var, where_cond
  - `c128` forward: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, all, any, asin, asinh, atan, atanh, bmm, cast, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cumprod, cumsum, div, div_scalar, eq, exp, exp2, expm1, fill, gather, index_select, isfinite, isinf, isnan, lerp, linear, linspace, log, log10, log1p, log2, logaddexp, logical_and, logical_not, logical_or, logsumexp, masked_fill, masked_scatter, masked_select, matmul, mean, mul, mul_scalar, ne, neg, norm, normal, pow, pow_scalar, product, reciprocal, rms_norm, rsqrt, scatter, scatter_add, set_index, sigmoid, silu, sin, sinh, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, uniform, var, where_cond; VJP: abs, acos, acosh, add, add_scalar, addcdiv, addcmul, asin, asinh, atan, atanh, bmm, cast, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cumprod, cumsum, div, div_scalar, exp, exp2, expm1, fill, gather, index_select, lerp, linear, log, log10, log1p, log2, logaddexp, logsumexp, masked_fill, masked_scatter, masked_select, matmul, mean, mul, mul_scalar, neg, norm, pow, pow_scalar, product, reciprocal, rms_norm, rsqrt, scatter, scatter_add, set_index, sigmoid, sin, sinh, sqrt, square, stack, std, sub, sub_scalar, sum, sum_dims, tan, tanh, var, where_cond
- **wide_integers** (steps 39): D1 requires the PyTorch 2.14 CPU integer set per shipped operation; wider workspace integers remain supersets. Coverage comes from the grid, not a fixed step-39 subset; integers carry no VJP. A supported cell is an obligation, not an executed pass.
  - `i8` forward: abs, acos, acosh, add, add_scalar, addcmul, all, any, arange, argmax, argmin, asin, asinh, atan, atan2, atanh, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, bmm, cast, clamp, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gt, index_select, isfinite, isinf, isnan, le, linear, linspace, log, log10, log1p, log2, logical_and, logical_not, logical_or, logsumexp, lt, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, min, min_all, min_dim, minimum, mul, mul_scalar, ne, neg, pow, pow_scalar, product, randint, randperm, reciprocal, relu, remainder, remainder_scalar, rsqrt, scatter, scatter_add, set_index, shift_left, shift_right, sigmoid, sign, sin, sinh, sqrt, square, stack, sub, sub_scalar, sum, sum_dims, tan, tanh, where_cond; VJP: none
  - `u8` forward: abs, acos, acosh, add, add_scalar, addcmul, all, any, arange, argmax, argmin, asin, asinh, atan, atan2, atanh, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, bmm, cast, clamp, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gt, index_select, isfinite, isinf, isnan, le, linear, linspace, log, log10, log1p, log2, logical_and, logical_not, logical_or, logsumexp, lt, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, min, min_all, min_dim, minimum, mul, mul_scalar, ne, neg, pow, pow_scalar, product, randint, randperm, reciprocal, relu, remainder, remainder_scalar, rsqrt, scatter, scatter_add, set_index, shift_left, shift_right, sigmoid, sign, sin, sinh, sqrt, square, stack, sub, sub_scalar, sum, sum_dims, tan, tanh, where_cond; VJP: none
  - `i16` forward: abs, acos, acosh, add, add_scalar, addcmul, all, any, arange, argmax, argmin, asin, asinh, atan, atan2, atanh, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, bmm, cast, clamp, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gt, index_select, isfinite, isinf, isnan, le, linear, linspace, log, log10, log1p, log2, logical_and, logical_not, logical_or, logsumexp, lt, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, min, min_all, min_dim, minimum, mul, mul_scalar, ne, neg, pow, pow_scalar, product, randint, randperm, reciprocal, relu, remainder, remainder_scalar, rsqrt, scatter, scatter_add, set_index, shift_left, shift_right, sigmoid, sign, sin, sinh, sqrt, square, stack, sub, sub_scalar, sum, sum_dims, tan, tanh, where_cond; VJP: none
  - `u16` forward: acos, acosh, add, add_scalar, all, any, asin, asinh, atan, atan2, atanh, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, cast, compact, concatenate, copy_host, cos, cosh, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gt, index_select, isfinite, isinf, isnan, le, log, log10, log1p, log2, logical_and, logical_not, logical_or, logsumexp, lt, masked_scatter, masked_select, maximum, minimum, mul, mul_scalar, ne, pow_scalar, product, randint, reciprocal, remainder, remainder_scalar, rsqrt, scatter, scatter_add, set_index, shift_left, shift_right, sigmoid, sin, sinh, sqrt, stack, sub, sub_scalar, sum, sum_dims, tan, tanh, where_cond; VJP: none
  - `i32` forward: abs, acos, acosh, add, add_scalar, addcmul, all, any, arange, argmax, argmin, asin, asinh, atan, atan2, atanh, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, bmm, cast, clamp, compact, concatenate, conv1d, conv2d, copy_host, cos, cosh, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gt, index_select, isfinite, isinf, isnan, le, linear, linspace, log, log10, log1p, log2, logical_and, logical_not, logical_or, logsumexp, lt, masked_fill, masked_scatter, masked_select, matmul, max, max_all, max_dim, maximum, min, min_all, min_dim, minimum, mul, mul_scalar, ne, neg, pow, pow_scalar, product, randint, randperm, reciprocal, relu, remainder, remainder_scalar, rsqrt, scatter, scatter_add, set_index, shift_left, shift_right, sigmoid, sign, sin, sinh, sqrt, square, stack, sub, sub_scalar, sum, sum_dims, tan, tanh, where_cond; VJP: none
  - `u32` forward: acos, acosh, add, add_scalar, all, any, asin, asinh, atan, atan2, atanh, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, cast, compact, concatenate, copy_host, cos, cosh, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gt, index_select, isfinite, isinf, isnan, le, log, log10, log1p, log2, logical_and, logical_not, logical_or, logsumexp, lt, masked_scatter, masked_select, maximum, minimum, mul, mul_scalar, ne, pow_scalar, product, randint, reciprocal, remainder, remainder_scalar, rsqrt, scatter, scatter_add, set_index, shift_left, shift_right, sigmoid, sin, sinh, sqrt, stack, sub, sub_scalar, sum, sum_dims, tan, tanh, where_cond; VJP: none
  - `u64` forward: acos, acosh, add, add_scalar, all, any, asin, asinh, atan, atan2, atanh, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, cast, compact, concatenate, copy_host, cos, cosh, cumprod, cumsum, div, div_floor, div_scalar, div_trunc, eq, erf, erfc, exp, exp2, expm1, fill, fmod, fmod_scalar, gather, ge, gt, index_select, isfinite, isinf, isnan, le, log, log10, log1p, log2, logical_and, logical_not, logical_or, logsumexp, lt, masked_scatter, masked_select, maximum, minimum, mul, mul_scalar, ne, pow_scalar, product, randint, reciprocal, remainder, remainder_scalar, rsqrt, scatter, scatter_add, set_index, shift_left, shift_right, sigmoid, sin, sinh, sqrt, stack, sub, sub_scalar, sum, sum_dims, tan, tanh, where_cond; VJP: none
  - `i128` forward: add, all, any, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, cast, compact, concatenate, copy_host, div, div_floor, div_trunc, eq, fmod, gather, ge, gt, index_select, isfinite, isinf, isnan, le, logical_and, logical_not, logical_or, lt, masked_scatter, masked_select, maximum, minimum, mul, ne, product, remainder, scatter, set_index, shift_left, shift_right, stack, sub, sum, sum_dims; VJP: none
  - `u128` forward: add, all, any, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, cast, compact, concatenate, copy_host, div, div_floor, div_trunc, eq, fmod, gather, ge, gt, index_select, isfinite, isinf, isnan, le, logical_and, logical_not, logical_or, lt, masked_scatter, masked_select, maximum, minimum, mul, ne, product, remainder, scatter, set_index, shift_left, shift_right, stack, sub, sum, sum_dims; VJP: none

- **cpu** (required; in the core catalog: true; supported cells: 2404; hardware-deferred cells: 0): Host execution; the validated release tier.
- **cuda** (optional; in the core catalog: false; supported cells: 0; hardware-deferred cells: 6): Optional core cuda feature (steps 58/74): F32 equal-shape contiguous add/mul and live-strided rank-2 matmul, with their supported seeded VJPs; historical runtime evidence is scoped to one Linux x86-64/WSL2 RTX 5080 Laptop GPU, not every target or current build. All six ledger cells remain hardware-deferred. Optional generation/graph replay accepts only nonempty strict linear add/mul chains of one to eight nodes over at most four equal-shape contiguous F32 operands of one context; tracked calls use the ordinary composition. Broadcast add/mul, batched/vector matmul, other operations and non-F32 kernels are unsupported; no silent CPU fallback. Multi-GPU peer evidence is hardware-deferred (hardware-validation backlog item HW-13: peer copies, device loss and machine code; CUDA convolution and non-F32 dtypes are future domains). This is not complete GPU training support and no cell here is a pass.

## Operation matrix

Each cell is `forward/VJP` on the CPU. `S` supported, `W` workspace divergence, `R` reference gap, `G` future gap, `H` hardware-deferred, `D` declared by the registry with no ledger row, `-` unsupported. `ints` is the nine wide integers i8 to u128 (`mixed` when they differ). `cuda f32` is the optional provider.

| Operation | f32 | bool | i64 | f64 | f16 | bf16 | c64 | c128 | ints | cuda f32 |
|---|---|---|---|---|---|---|---|---|---|---|
| `abs` | S/S | -/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `acos` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `acosh` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `add` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | H/H |
| `add_scalar` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `addcdiv` | S/S | R/- | R/- | S/S | S/S | S/S | S/S | S/S | R/- | -/- |
| `addcmul` | S/S | R/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `all` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `any` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `arange` | S/- | -/- | S/- | S/- | S/- | S/- | -/- | -/- | mixed | -/- |
| `argmax` | S/- | R/- | S/- | S/- | S/- | S/- | -/- | -/- | mixed | -/- |
| `argmin` | S/- | R/- | S/- | S/- | S/- | S/- | -/- | -/- | mixed | -/- |
| `asin` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `asinh` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `atan` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `atan2` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `atanh` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `bitwise_and` | S/- | S/- | S/- | -/- | -/- | -/- | -/- | -/- | S/- | -/- |
| `bitwise_not` | -/- | S/- | S/- | -/- | -/- | -/- | -/- | -/- | S/- | -/- |
| `bitwise_or` | S/- | S/- | S/- | -/- | -/- | -/- | -/- | -/- | S/- | -/- |
| `bitwise_xor` | S/- | S/- | S/- | -/- | -/- | -/- | -/- | -/- | S/- | -/- |
| `bmm` | S/S | -/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `cast` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `cast_f32_to_f64` | S/S | -/- | -/- | -/- | -/- | -/- | -/- | -/- | -/- | -/- |
| `cast_f64_to_f32` | -/- | -/- | -/- | S/S | -/- | -/- | -/- | -/- | -/- | -/- |
| `clamp` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `compact` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `concatenate` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `conv1d` | S/S | -/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `conv2d` | S/S | -/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `copy_f32` | S/S | -/- | -/- | -/- | -/- | -/- | -/- | -/- | -/- | -/- |
| `copy_f64` | -/- | -/- | -/- | S/S | -/- | -/- | -/- | -/- | -/- | -/- |
| `copy_host` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `cos` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `cosh` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `cross_entropy` | S/S | -/- | -/- | S/S | S/S | S/S | -/- | -/- | -/- | -/- |
| `cumprod` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `cumsum` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `div` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `div_floor` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | S/- | -/- |
| `div_scalar` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `div_trunc` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | S/- | -/- |
| `eq` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `erf` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `erfc` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `exp` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `exp2` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `expm1` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `fill` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `fmod` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | S/- | -/- |
| `fmod_scalar` | S/S | S/- | S/- | S/S | S/S | S/S | R/- | R/- | mixed | -/- |
| `gather` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `ge` | S/- | S/- | S/- | S/- | S/- | S/- | -/- | -/- | S/- | -/- |
| `gelu` | S/S | -/- | -/- | S/S | S/S | S/S | -/- | -/- | -/- | -/- |
| `gt` | S/- | S/- | S/- | S/- | S/- | S/- | -/- | -/- | S/- | -/- |
| `index_select` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `isfinite` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `isinf` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `isnan` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `layer_norm` | S/S | -/- | -/- | S/S | S/S | S/S | -/- | -/- | -/- | -/- |
| `le` | S/- | S/- | S/- | S/- | S/- | S/- | -/- | -/- | S/- | -/- |
| `leaky_relu` | S/S | -/- | -/- | S/S | S/S | S/S | -/- | -/- | -/- | -/- |
| `lerp` | S/S | R/- | R/- | S/S | S/S | S/S | S/S | S/S | R/- | -/- |
| `linear` | S/S | -/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `linspace` | S/- | -/- | S/- | S/- | S/- | S/- | S/- | S/- | mixed | -/- |
| `log` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `log10` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `log1p` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `log2` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `log_softmax` | S/S | -/- | -/- | S/S | S/S | S/S | -/- | -/- | -/- | -/- |
| `logaddexp` | S/S | R/- | R/- | S/S | S/S | S/S | S/S | S/S | R/- | -/- |
| `logical_and` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `logical_not` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `logical_or` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `logsumexp` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `lt` | S/- | S/- | S/- | S/- | S/- | S/- | -/- | -/- | S/- | -/- |
| `masked_fill` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `masked_scatter` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `masked_select` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `matmul` | S/S | -/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | H/H |
| `max` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `max_all` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `max_dim` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `maximum` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | S/- | -/- |
| `mean` | S/S | R/- | R/- | S/S | S/S | S/S | S/S | S/S | R/- | -/- |
| `min` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `min_all` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `min_dim` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `minimum` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | S/- | -/- |
| `mul` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | H/H |
| `mul_scalar` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `ne` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `neg` | S/S | -/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `norm` | S/S | D/- | D/- | S/S | S/S | S/S | S/S | S/S | D/- | -/- |
| `normal` | S/- | -/- | -/- | S/- | S/- | S/- | S/- | S/- | -/- | -/- |
| `pow` | S/S | D/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `pow_scalar` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `product` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `randint` | S/- | S/- | S/- | S/- | S/- | S/- | -/- | -/- | mixed | -/- |
| `randperm` | S/- | -/- | S/- | S/- | S/- | S/- | -/- | -/- | mixed | -/- |
| `reciprocal` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `relu` | S/S | -/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `remainder` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | S/- | -/- |
| `remainder_scalar` | S/S | S/- | S/- | S/S | S/S | S/S | R/- | R/- | mixed | -/- |
| `rms_norm` | S/S | -/- | -/- | S/S | S/S | S/S | S/S | S/S | -/- | -/- |
| `rsqrt` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `scaled_dot_product_attention` | S/S | -/- | -/- | S/S | S/S | S/S | -/- | -/- | -/- | -/- |
| `scatter` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `scatter_add` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `set_index` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `shift_left` | S/- | S/- | S/- | -/- | -/- | -/- | -/- | -/- | S/- | -/- |
| `shift_right` | S/- | S/- | S/- | -/- | -/- | -/- | -/- | -/- | S/- | -/- |
| `sigmoid` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `sign` | S/S | S/- | S/- | S/S | S/S | S/S | -/- | -/- | mixed | -/- |
| `silu` | S/S | -/- | -/- | S/S | S/S | S/S | S/- | S/- | -/- | -/- |
| `sin` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `sinh` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `softmax` | S/S | -/- | -/- | S/S | S/S | S/S | -/- | -/- | -/- | -/- |
| `sqrt` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `square` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `stack` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `std` | S/S | -/- | -/- | S/S | S/S | S/S | S/S | S/S | -/- | -/- |
| `sub` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `sub_scalar` | S/S | R/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `sum` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `sum_dims` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | S/- | -/- |
| `tan` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `tanh` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |
| `uniform` | S/- | -/- | -/- | S/- | S/- | S/- | S/- | S/- | -/- | -/- |
| `var` | S/S | -/- | -/- | S/S | S/S | S/S | S/S | S/S | -/- | -/- |
| `where_cond` | S/S | S/- | S/- | S/S | S/S | S/S | S/S | S/S | mixed | -/- |

## Ledger-only paths

Views, composites and recorded gaps with ledger rows and no registered operation of their own.

| Name | Cells (dtype mode status) |
|---|---|
| `causal_mask_int` | i64 forward S |
| `contiguous_host` | bool forward S; i128 forward S; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward S; u16 forward S; u32 forward S; u64 forward S; u8 forward S |
| `cumprod_with_dtype` | f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `cumsum_with_dtype` | f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `dtype_complex_gap` | c128 forward R; c64 forward R |
| `dtype_half_gap` | bf16 forward R; f16 forward R |
| `dtype_int_gap` | bool forward R; i128 forward R; i16 forward R; i32 forward R; i64 forward R; i8 forward R; u128 forward R; u16 forward R; u32 forward R; u64 forward R; u8 forward R |
| `empty` | bf16 forward S; bool forward S; c128 forward S; c64 forward S; f16 forward S; f32 forward S; f64 forward S; i128 forward R; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward R; u16 forward S; u32 forward S; u64 forward S; u8 forward S |
| `empty_like` | bf16 forward S; bool forward S; c128 forward S; c64 forward S; f16 forward S; f32 forward S; f64 forward S; i128 forward R; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward R; u16 forward S; u32 forward S; u64 forward S; u8 forward S |
| `full` | bf16 forward S; bool forward S; c128 forward S; c64 forward S; f16 forward S; f32 forward S; f64 forward S; i128 forward R; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward R; u16 forward S; u32 forward S; u64 forward S; u8 forward S |
| `full_like` | bf16 forward S; bool forward S; c128 forward S; c64 forward S; f16 forward S; f32 forward S; f64 forward S; i128 forward R; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward R; u16 forward S; u32 forward S; u64 forward S; u8 forward S |
| `higher_order` | f32 higher_order S |
| `index` | bf16 forward S; bf16 vjp S; bool forward S; c128 forward S; c128 vjp S; c64 forward S; c64 vjp S; f16 forward S; f16 vjp S; f32 forward S; f32 vjp S; f64 forward S; f64 vjp S; i128 forward R; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward R; u16 forward S; u32 forward S; u64 forward S; u8 forward S |
| `iter_axis` | bf16 forward S; bf16 vjp S; c128 forward S; c128 vjp S; c64 forward S; c64 vjp S; f16 forward S; f16 vjp S; f64 forward S; f64 vjp S |
| `log_softmax_with_dtype` | f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `mean_with_dtype` | f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `norm_with_dtype` | c128 forward S; c128 vjp S; c64 forward S; c64 vjp S; f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `ones` | bf16 forward S; bool forward S; c128 forward S; c64 forward S; f16 forward S; f32 forward S; f64 forward S; i128 forward R; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward R; u16 forward S; u32 forward S; u64 forward S; u8 forward S |
| `ones_like` | bf16 forward S; bool forward S; c128 forward S; c64 forward S; f16 forward S; f32 forward S; f64 forward S; i128 forward R; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward R; u16 forward S; u32 forward S; u64 forward S; u8 forward S |
| `product_with_dtype` | f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `promote_int` | bool forward S; f32 forward S; i128 forward S; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward S; u16 forward S; u32 forward S; u64 forward S; u8 forward S |
| `select` | bf16 forward S; bf16 vjp S; c128 forward S; c128 vjp S; c64 forward S; c64 vjp S; f16 forward S; f16 vjp S; f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `softmax_with_dtype` | f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `sum_dims_with_dtype` | f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `unfold` | bf16 forward S; bf16 vjp S; c128 forward S; c128 vjp S; c64 forward S; c64 vjp S; f16 forward S; f16 vjp S; f32 forward S; f32 vjp S; f64 forward S; f64 vjp S |
| `zeros_like` | bf16 forward S; bool forward S; c128 forward S; c64 forward S; f16 forward S; f32 forward S; f64 forward S; i128 forward R; i16 forward S; i32 forward S; i64 forward S; i8 forward S; u128 forward R; u16 forward S; u32 forward S; u64 forward S; u8 forward S |

## Internal operations

Registered support operations covered by another operation's rows.

| Operation | Covered by |
|---|---|
| `attention_mask_scores` | `scaled_dot_product_attention` |
| `attention_safe_softmax` | `scaled_dot_product_attention` |
| `attention_value_product` | `scaled_dot_product_attention` |
| `complex_adjoint` | `mul` |
| `conv1d_adjoint` | `conv1d` |
| `conv2d_adjoint` | `conv2d` |
| `cumprod_dtype` | `cumprod` |
| `cumsum_dtype` | `cumsum` |
| `fmod_cotangent` | `fmod` |
| `log_softmax_dtype` | `log_softmax` |
| `log_softmax_statistics` | `log_softmax` |
| `mean_dtype` | `mean` |
| `norm_dtype` | `norm` |
| `pow_complex_adjoint` | `pow` |
| `pow_tangents` | `pow` |
| `product_dtype` | `product` |
| `scaled_dot_product_attention_empty` | `scaled_dot_product_attention` |
| `softmax_dtype` | `softmax` |
| `sum_dtype` | `sum_dims` |

## Unclassified operations

Registered operations with no ledger family and no internal-cover entry; never counted as supported: none.

Catalog dtypes outside the tier table: none.

## Counts

- ledger_rows: 66214
- ledger_rows_supported_domain: 57327
- ledger_rows_workspace_divergence: 4798
- ledger_rows_reference_gap: 4088
- ledger_rows_future_gap: 1
- registered_operations: 150
- registered_kernels: 959
- operation_entries: 131
- internal_entries: 19
- ledger_only_entries: 26
- unclassified_entries: 0
- operation_grid_cells: 8908

Operation grid cells by status (operation x catalog dtype x device x forward/VJP):

- supported: 2183
- workspace-divergence: 7
- reference-gap: 205
- future-gap: 0
- hardware-deferred: 6
- declared-unvalidated: 12
- unsupported: 6495

## Limitations

- B3g corrects F64 Linear weight-gradient zero signs when every input batch-prefix extent is one (including a vector input): zero entries take the sign of the primitive input-times-cotangent product. Existing nonzero and NaN payload bits retain the canonical contraction and prefix reduction. F32, empty or multiple-row batches, half/complex paths and standalone Matmul are unchanged. Native frozen batch-one evidence and scalar/SIMD, worker, layout and demand controls are recorded with the B3g verification handoff; this is a compatibility correction, not adoption of the deferred S17.85 reduction order.
- The JSON release.verdict is the ledger coverage verdict: composition requirements, catalog classification and the per-operation CPU parity rule. release.blocking_findings counts composition and parity findings; blocking lists composition findings, and parity findings are listed here. It does not certify release readiness or an executed validation run. ledger --require-complete also checks generated seed witnesses without executing them.
- Join each cell's ledger_families and dtype/device/mode to the obligation IDs in correctness::shipping_ledger, then to the validation report's case and check IDs. Keep native forward/seeded-VJP comparison, AccuracyOracle/GradientOracle and CanonicalInvariance results separate. Missing, failed, skipped, inconclusive or over-bound results cannot be inferred to pass from a supported cell. The evidence writer is [correctness/report/results.rs](../../crates/train-station-validation/src/correctness/report/results.rs); executed acceptance and artifact verification belong to [correctness/run.rs](../../crates/train-station-validation/src/correctness/run.rs).
- Composition satisfied means required primitive cells and referenced recipe/test paths are present. It does not execute a model, certify every dtype or validate mutation failure ordering. For updates, join ExpectedError, Alias and GradientState checks and the owning composition tests to prove pre-effect rejection, published outputs and preservation of prior parameters/gradients. Executed composition acceptance remains separate.
- Same-process Transfer and GradientWork handoff do not implement distributed collectives. The R11 record in Git history is a future distributed capability contract; multi-rank execution is outside 0.4 and has no supported ledger cells.
- DIV-strict-view-api: reshape and flatten refuse non-compact row-major sources; reshape and expand take unsigned extents, with no -1 inference; slice bounds are strict and never clamp, while index slice bounds clamp. narrow(dim, start, length) uses the PyTorch signature.
- DIV-strict-join-policy: concatenate refuses a 1-D [0] piece beside higher-rank pieces instead of skipping it as PyTorch does.
- A supported cell means the shipped ledger holds supported-domain obligations for it; the pass or fail of those obligations belongs to a validate run, not to this document.
- derivative_rule_registered reports a descriptor derivative registration (core accessor OperationDescriptor::is_differentiable); derivative_edges_recorded reports whether that rule can record an edge to an input (OperationDescriptor::has_derivative_edges). Comparisons, classifications, all, any, argmin and argmax register a rule with no edges that only declares them detached, so they have no VJP cell: a registered rule is not an active derivative.
- Ledger rows carry the device cpu except the recorded add_cuda gap; the CUDA provider is outside the core catalog and its F32 add, mul and matmul forward and VJP cells are hardware-deferred, never a pass.
- Ledger families are mapped to registered operations by name, the suffixes _int, _host, _f64, _f16 and _bf16, and one alias; other families are listed as ledger_only.
- Registry-declared dtypes without a ledger row are declared-unvalidated; declaration is not support.
- The spec's NO_VJP_CELLS lists the pairs whose autograd-recording call is refused as in LibTorch 2.14 (complex silu on C64 and C128: no automatic differentiation for a complex output); their forward cells carry the rows and the VJP cell is shown as unsupported.
- S17.66 adds F64/F16/BF16 uniform, normal and linspace seed/ledger obligations and independent oracle, statistical, fault and team-invariance tests. C4 widens Distribution parameters and linspace_with endpoints to F64 while retaining F32 default output. Native exact linspace fixtures cover only the compatible dyadic subset of the retained F64 interpolation contract.
- S17.55 implements attention dropout_p and enable_gqa on the composed path. dropout_p 0 and grouped query off keep the packed F32 kernel and its operation key. Positive dropout replays the repository uniform recipe and is compared by mask statistics, because that stream is not LibTorch's generator. Grouped ratios with a singleton or equal key/value head are in the F32 attention cases; a proper non-unit divisor is covered by the independent scalar oracle. Executed scope and remaining deferrals belong to refinement-2 final verification (commit `019af6ee`) and the final-tree T1/T2 gates.
- A constructor takes no tensor input, so its registry dtype domain Any is not an output claim: OUTPUT_DOMAINS lists the output dtypes it produces. arange produces real floats and integers. linspace produces F32/F64/F16/BF16, I8/U8/I16/I32/I64 and C64/C128; integer endpoints convert before interpolation and complex endpoints have zero imaginary parts. uniform and normal produce the four real floats and C64/C128. Their scalar parameters use F64 precision and the default output is F32. Complex sampler components use independent substreams; exact scalar-mean native normal applies the same mean to both components with scale/sqrt(2). randint produces Bool, every integer and the four real floats when both I64 endpoints are exact in the output dtype, retaining the default I64 stream. randperm produces I8/U8/I16/I32/I64 and the four real floats, retaining its default I64 stream. Other output dtypes are unsupported; native probes distinguish genuine refusals from candidate gaps.
- The six scalar arithmetic families carry their own typed forward, seeded VJP and configuration obligations. An F64 wrapped scalar preserves a floating or complex tensor dtype and promotes integer and Bool operands to F32. Native sub.Scalar rejects Bool before promotion, so the candidate's Bool result is an independently checked reference-gap superset. Complex fmod/remainder are refused, and I128/U128 lack native scalar types. These overloads are not classified as internal aliases of tensor/tensor arithmetic.
- cross_entropy is heterogeneous: F32/F64/F16/BF16 logits produce same-dtype losses and VJPs, while I64 and U8 are class-index targets only and remain unsupported as primary outputs. OUTPUT_DOMAINS lists the four real floating result dtypes. Unweighted half class-index paths retain the verified half log-softmax, cotangent and NLL publication boundaries with a fixed loss cascade; other half paths retain F32 statistics and arithmetic, and F64 statistics remain F64. The reduction probe refusals of u8 and i64 are primary-logit refusals. A probability target shares the logits shape and dtype; a different shape or a different float dtype is Dtype. Class weight is an optional logits-dtype vector. Probability targets and their class weights receive gradients; class-index weights requiring gradients are refused while gradient recording is enabled. The named limitation is same-dtype-only float targets and weights (PyTorch promotes). S17.51 typed fixtures and S17.53 weight, Byte and probability fixtures in `crates/train-station/src/ops/cross_entropy/tests/weight_tests/mod.rs`, oracles and native recipe source are wired. Executed scope and remaining deferrals belong to refinement-2 final verification (commit `019af6ee`) and the final-tree T1/T2 gates.
- scaled_dot_product_attention is heterogeneous in the same way: its registry dtype set F32, Bool names the packed operands (F32 query, key and value; a Bool or F32 mask). OUTPUT_DOMAINS lists f32, f64, f16 and bf16. Half intermediates and saved probabilities remain F32, and F64 intermediates remain F64. The Bool mask operand is not a primary-output claim and is shown as unsupported; the Bool mask is exercised by the F32 forward rows and by core tests, and a call with Bool or I64 query, key or value, or an I64 mask, is refused with a dtype error.
- DIV-S17.54-bf16-forward-midpoint applies only to frozen BF16 half_bf16_negative_scale attention forward and its supported forced copies. Identical public native inputs return whole words [3f05,3e09,3f02,3e1d] on math and [3f05,3e09,3f02,3e1c] on flash. The exact candidate lower form and either whole observed native form are required; raw parity is recorded separately. The original independent F32-opmath accuracy enclosure, configuration invariance and all VJP obligations remain unchanged.
- DIV-S17.45-f64-projection-vjp applies only to the frozen linear_f64-large_team-1 weight and bias VJP and bmm_f64-large_team-1 VJP. Pinned native linear layouts and BMM full versus projected contractions disagree beyond the unchanged fixed comparison bounds for matching logical contractions, and the native bias column sum rounds in a different order than the candidate's fixed tree (neither is closer to the exact sum). Train Station retains its independently checked canonical reduction tree and ascending-K FMA chain, configuration invariance and fault sensitivity. The exact native failures remain raw failures with scoped acceptance receipts; native parity is not claimed.
- DIV-half-layer-norm-native-paths-20261128 is limited to the frozen BF16 large-constant forward, BF16 tail weight-gradient residuals, BF16 subnormal weight-gradient CPU/composite forms and F16 multiple-axis parameter VJP. Canonical forward accuracy and the independent staged VJP enclosure remain required; complete observed native forms are checked separately and raw parity is retained. Half layer_norm VJPs use the verified stored-half mean and reciprocal standard deviation, F32 input-gradient coefficient chain and half row contributions reduced by the canonical F32 tree. Native parameter buffers vary with thread partitioning; the invariant F32 accumulation retains the original large-row expectations. Half rms_norm VJPs retain F32 statistics and the verified direct plus rsqrt/pow reverse chain with one final half store.
- half-cross-entropy-spatial-normalizer-staging applies only to the frozen F16 spatial forward and seeded VJP fixtures and their supported forced copies. Equivalent native last-axis and spatial class-axis paths disagree at half normalizer publication. The candidate must satisfy its independent staged-half enclosure and the native result its exact source-bound spatial target; raw native parity is recorded separately. Other unweighted half class-index cases retain direct native comparison.
- Overlapping half unfold adjoints round each ascending-window addition to the storage dtype, matching the verified stable native scalar_t recurrence. Nonoverlapping wide copies and the existing F32, F64 and complex adjoints retain their contracts.
- masked_fill, masked_select and masked_scatter preserve all 17 value dtypes with a Bool mask; masked_fill converts its typed scalar directly into the target dtype. Functional masked_fill broadcasts self and mask; masked_fill_ keeps the target shape. where_cond selects all 17 value dtypes with a Bool condition and promotes mixed value operands independently of the condition; its six floating and complex dtypes have requested seeded VJPs, while integer and Bool values remain nondifferentiable. I128/U128 are independently checked reference gaps. Executed scope and remaining deferrals belong to refinement-2 final verification (commit `019af6ee`) and the final-tree T1/T2 gates.
- The ledger --require-complete command also checks CPU operand tuples against generated seeds. Mixed F16/BF16 layer_norm with F32 weight, with or without F32 bias, and mixed rms_norm with F32 weight require forward and VJP witnesses. Mixed layer_norm with F32 bias alone requires a forward witness. LibTorch 2.14 CPU backward refuses that bias-only tuple for input-only, bias-only and joint gradient demand. Scatter and scatter_add require I32 index witnesses across the 15 native value dtypes, including VJP witnesses for the six floating and complex dtypes.
- scatter keeps all 17 value dtypes and scatter_add all 17 including Bool (integers wrap, half accumulates in F32 and rounds once, Bool adds as a logical OR as in the pinned ATen kernel), each with I32 or I64 indices; both are homogeneous, so neither has an OUTPUT_DOMAINS entry. Their six floating and complex dtypes have requested seeded VJPs, the last-writer divergence of duplicate scatter indices is unchanged, and a mismatched source dtype or an index dtype outside I32/I64 is refused with a dtype error. I128/U128 are independently checked reference gaps. S17.60 typed fixtures, independent oracles and native probe source are wired. Executed scope and remaining deferrals belong to refinement-2 final verification (commit `019af6ee`) and the final-tree T1/T2 gates.
- index keeps all 17 dtypes as an aliasing view and set_index_ assigns all 17 (a dtype mismatch between target and value is refused with a dtype error and leaves the target unchanged). Bool and integer index views have forward byte-exact obligations only; their I128/U128 rows are independently checked reference gaps. F64, F16, BF16, C64 and C128 set_index_ rows carry forward and requested seeded VJP obligations for both the destination and the value, including a transposed destination, a broadcast value, leading-one values, empty and singleton regions, and signed-zero, subnormal, infinity and NaN-payload bytes; an empty region still returns a typed zero value gradient. S17.63 typed fixtures and independent marker-map oracles are wired. Executed scope and remaining deferrals belong to refinement-2 final verification (commit `019af6ee`) and the final-tree T1/T2 gates.
- S17.67 typed randint and randperm fixtures, exact stream oracles, fault tests and native probe source are wired; the I128 and U128 randint cells have no LibTorch analogue and rest on the independent oracle. Executed scope and remaining deferrals belong to refinement-2 final verification (commit `019af6ee`) and the final-tree T1/T2 gates.
- The C64 and C128 product overflow forward fixtures use the independent canonical result (NaN, +Inf). Pinned LibTorch produces that result in DEFAULT mode and (-Inf, +Inf) in AVX2 mode. The seeded VJP continues to require native parity.
- DIV-S17.76-complex-lerp-imag-zero keeps the scalar symmetric formula's (-0,-0) for equal complex (-0,-0) endpoints at weight 0.5. Pinned LibTorch DEFAULT, singleton and scalar-tail paths return that value; its AVX2 vector coefficient form returns (-0,+0). Only the exact C64/C128 typed special fixtures use the independently checked whole native expectations; candidate accuracy and configuration invariance stay strict, and native raw bitwise parity is reported separately. Complex scalar division adopts the verified c10 zero-component signs/classes for finite nonzero real divisors without changing nonzero-component accuracy; real versus complex scalar classes remain distinct in conjugated VJPs and mul/div semantic keys.
- DIV-S17.36-full-extrema-zero-sign retains the first-winner sign for full floating min()/max(), whose native zero sign can change with thread partitioning. The eight frozen alternating-zero forward fixtures require exact candidate -0 and independently observed native +0; each sign is checked separately and raw parity remains explicit. Half extrema VJPs use the recorded F64 real wire seeds, rounded to the output precision by the workers.
- Only the BF16 scatter and scatter_add edge forward fixtures have a NaN recopy divergence. Pinned LibTorch writes 0x7fc0 in DEFAULT mode and 0xffff in AVX2 mode. The candidate and all non-NaN native output words are checked exactly.
- Thirty-six named F16/BF16 convolution VJP fixtures have source-bound native publication expectations: LibTorch stores channel-dot partials before folding taps. Thirty-three have demonstrated finite native input-gradient layout conflicts. Three coalesced input expectations and two batch-weight slots correct stable native publication expectations without a path-conflict claim. Train Station retains canonical F32 accumulation, one output rounding and every original DD bound; unmodeled native slots retain their original bounds. A normalized native result must satisfy a complete independently derived staged form, and reports distinguish normalized equivalence from raw native comparison. S17.48 records the exact cases and evidence. Native half backward uses the existing AVX2-limited oneDNN reference configuration; default-backend refusals remain recorded separately.
- Dtypes outside the 17 (complex32, float8, quantized and bit types) are out of scope: there is no storage dtype. u16, u32, u64, i128 and u128 stay supersets, with a reference gap where LibTorch lacks them. S17.00e lists planned behavioral divergences. Case-specific reference-path conflicts carry independent workspace-divergence obligations.
- S17.33 adds the `dtype=` argument to sum, sum_dims, mean, product, cumsum, cumprod, norm, softmax and log_softmax (ReduceOptions, NormOptions and AxisOptions carry an optional dtype; without it every result and result dtype is unchanged). The eight sum_dtype, mean_dtype, product_dtype, cumsum_dtype, cumprod_dtype, norm_dtype, softmax_dtype and log_softmax_dtype operations are internal and covered by their operation; the argument's evidence is the ledger-only <operation>_with_dtype families, so no default-dtype cell changes. Representative pairs are F32 to F64, I64 to F32 and F16 to F32 with empty, singleton, tail, extreme and (floating inputs) NaN and infinite fixtures, seeded nonuniform VJPs of the floating pairs and an independent sequential target-precision oracle. LibTorch refuses norm for integer input, so norm carries no I64 pair; the library accepts it as a superset (owner decision S17.00h) and that acceptance is not a ledger claim. The library converts in the load and accumulates in F32 for half and F32 targets and in F64 for an F64 target over the unchanged canonical tree; the VJP casts back to the input dtype once. Executed scope and remaining deferrals belong to refinement-2 final verification (commit `019af6ee`) and the final-tree T1/T2 gates.
