# Recipes: stable numerics, masks and state

Short rules for the places training code goes wrong silently. Each recipe states the rule, shows the
smallest form that is already in the repository, and names the test or guide that holds the
evidence. Everything is ordinary application code over public Tensor operations: the library has
no trainer, no mode manager and no ambient autocast. The examples live in the unpublished
`crates/train-station-examples` package (`src/losses/`, `src/layers/`, `src/optimizers.rs`, `src/optimizers/`,
`src/support/loop_policies.rs`, `src/store.rs`); tests are in `crates/train-station-examples/tests/`.

Scope: the verified tier is dense F32 on the CPU with Bool masks and I64 indices. A statement
that no test or guide backs is marked "not claimed". This page makes no performance statement.

Contents: [1 Numerics](#1-stable-numerics), [2 Masks](#2-masks),
[3 State](#3-state-management), [4 Mixed precision](#4-mixed-precision),
[5 Persistence](#5-persistence).

## 1. Stable numerics

**1.1 Use the fused stable primitives, never the textbook composition.**

| Quantity | Write | Not |
|---|---|---|
| `softplus(x)` | `x.logaddexp(&zero)` | `(1 + x.exp()).log()` |
| BCE on logits `x`, target `y` | `(1 - y) * logaddexp(x, 0) + y * logaddexp(-x, 0)` | `-log(sigmoid(x))` |
| log probabilities | `logits.log_softmax(dim)` | `logits.softmax(dim).log()` |
| `log(sum(exp(x)))` | `x.logsumexp_dim(dim, keepdim)` | `x.exp().sum().log()` |

`bce_with_logits_elements` in `src/losses/classification.rs` is the BCE row; a logit of `1000`
gives a finite value and the gradient `sigmoid(x) - y` (`0.5 - y` at a zero logit). Evidence:
`tests/loss_stability.rs::bce_extreme_finite_logits_are_finite_with_exact_gradients` and
`bce_matches_central_differences_and_naive_sigmoid_log_is_detected` (the naive route is a planted
fault). `logsumexp` versus `exp(1000)`: [Tensors](tutorials/basics/tensors.md)
step 4. `logaddexp`, `logsumexp` and `log_softmax` are F32 operations.

**1.2 Make an operand valid before the operation that needs it.** `sqrt(0)` has an infinite
derivative, `log(0)` is `-inf`, and `0 * -inf` is NaN. Replace the bad operand with a harmless one,
apply the operation, then select the result you want:

```rust
// KL term target * (ln(target) - log_input); a target of exactly 0 contributes 0.
let impossible = target.eq(&Tensor::scalar(0.0f32)?)?;
let safe = Tensor::scalar(1.0f32)?.where_cond(&impossible, target)?; // impossible ? 1 : target
let safe_input = Tensor::scalar(0.0f32)?.where_cond(&impossible, log_input)?; // impossible ? 0 : input
let term = target.mul(&safe.log()?.sub(&safe_input)?)?;
let term = Tensor::scalar(0.0f32)?.where_cond(&impossible, &term)?;  // impossible ? 0 : term
```

This is `kl_div_elements`; the value and both gradients stay finite even against a `-inf`, `+inf` or
NaN log probability (the discarded branch must not carry the infinite operand either: its `0 * inf`
would poison the target slot). Evidence: `tests/class_loss_checks.rs::kl_zero_probability_log_operand_is_sanitized_before_log`
(plants `log` before sanitizing) and `kl_zero_target_against_nonfinite_log_input_keeps_value_and_both_slots_zero`
(plants an unsanitized target and an unsanitized log input). Also [Losses and optimizers](tutorials/models_and_training/losses_and_optimizers.md),
"KL-style loss". `where_cond(self, condition, other)` returns `self` where the condition is true
and `other` elsewhere.

**1.3 Floor a norm or a denominator with the same pattern.** `cosine_similarity` divides each
vector by `max(|x|, eps)` whose value is computed outside the graph and whose slope comes from a
`sqrt` of a sanitized operand (`where(|x|^2 > 0, |x|^2, 1)`), so a zero vector has similarity exactly
`0` and a finite gradient while a nonzero sub-`eps` vector keeps the norm's slope as PyTorch does.
`eps >= 0` as in PyTorch. Evidence:
`tests/loss_stability.rs::cosine_zero_and_tiny_vectors_are_finite_and_documented` and
`cosine_planted_unsanitized_norm_is_detected`. For a norm clip, `clip_global_norm` clamps the
coefficient to at most 1 and adds `1e-6` to the norm, so a zero norm divides nothing
(`tests/loop_policies.rs::clipping_edge_cases_zero_norm_threshold_and_scale`).

**1.4 Handle `p = 0` and `p = 1` before dividing by `1 - p`.** `Dropout::forward` returns the input
for `rate <= 0` and zeros for `rate >= 1` before the `1 / (1 - rate)` scale
(`tests/dropout_recurrent.rs::dropout_keys_are_owned_replayed_and_edge_rates_are_exact`).

**1.5 Say which variance you mean.** `input.var_dims(&VarOptions::new(dims, keepdim, correction))`
takes the correction explicitly. Normalization in training uses the biased variance
(`correction` 0); the running variance of `BatchNorm` stores the unbiased estimate `n / (n - 1)`
times it, and training with fewer than two values per channel is an error rather than a guess.
Add `epsilon` inside the `rsqrt`. Evidence: `tests/norm_statistics.rs::batch_norm_train_inference_and_running_statistics_follow_the_definitions`,
`batch_norm_constant_channels_two_value_estimator_and_failed_updates`,
`layer_norm_constant_singleton_and_small_variance_inputs_are_finite_and_match_f64`, and the planted
fault `network_faults.rs::layer_norm_with_an_unbiased_variance_is_detected`.

**1.6 Check finiteness once per update, before clipping.** See recipe 3.7.

## 2. Masks

**2.1 A Bool mask describes values; it has no gradient.** Comparisons (`eq`, `ne`, `lt`, `le`,
`gt`, `ge`) return Bool Tensors. `where_cond` has no gradient edge for its condition, so the
selected value receives the gradient and the unselected one receives exactly zero
(the `where` row of the [PyTorch table](tutorials/basics/from_pytorch.md)). A Bool tells
you which values were chosen; it does not tell you whether a Tensor is differentiable. Ask the
Tensor: `grad()` is `None` when nothing recorded a gradient for a leaf, and `requires_grad` is
set on the leaf, not by any predicate. An additive F32 mask given to
`scaled_dot_product_attention_with` is differentiable; a Bool mask is not.

**2.2 `where_cond` selects values that already exist.** It cannot suppress an error or a
nonfinite gradient from an operation that has already been asked to produce an invalid value: the
unselected branch is still a producer. A selected-away `gather` with a label outside `0..classes`
is an `ErrorKind::Index` error, and `log(0)` is built whether or not it is selected: it is `-inf`
(no error, as in PyTorch), and its infinite local derivative meets the zero cotangent of the
unselected branch as `0 * inf`, a NaN in the gradient. The forward kernel does not read an
unselected NaN or infinity, but the operation that made it is not repaired by the selection.
Therefore: sanitize the *input* of the producer (recipe 1.2), then select. For gather indices:

```rust
// Ignored labels become class 0 before the gather reads them, then the sample is zeroed.
let kept = classes.ne(&Tensor::scalar(ignored)?)?;
let safe = classes.mul(&kept.cast(&I64_DTYPE)?)?;
let picked = weighted.gather(1, &safe.unsqueeze(1)?)?.squeeze(Some(1))?;
let losses = picked.neg()?.where_cond(&kept, &Tensor::scalar(0.0f32)?)?;
```

Evidence: `tests/class_loss_checks.rs::ignored_labels_are_sanitized_before_gather_and_bad_labels_stay_loud`
(masking after the gather fails on `-100`; an ignored sample's wild logits never reach the value or
the gradient) and `a_selected_away_log_of_zero_is_no_error_but_poisons_the_gradient_until_sanitized`
(the unsanitized `log(0)` gives a NaN gradient, the sanitized one a finite gradient). What happens to the derivative of an arbitrary unselected producer with an
infinite local derivative is not claimed beyond the sanitize-first tests above. `where_cond`
values are F32.

**2.3 Ignore masks and the all-ignored denominator.** `ClassLossOptions::ignore_index` zeroes the
loss and the weight of a sample. The weighted mean is `sum(losses) / sum(weights)` with IEEE
division as in PyTorch: when the total weight is `0` (every sample ignored, or every counted class
has weight `0`) the mean is NaN (`ClassLossTerms::mean`, `cross_entropy_with`, `nll_loss_with`).
The explicit safe path (`ClassLossTerms::safe_mean`, `cross_entropy_with_safe_mean`,
`nll_loss_with_safe_mean`) gives exactly `0` with a zero gradient there: the denominator is replaced
by `1` before the division and the quotient is selected away. The default `ignore_index` is
`Some(-100)` as in PyTorch, for the options and plain `cross_entropy`; `None` ignores nothing. Any
other invalid label is an `Index` error, not a dropped sample. `sum` and the per-sample `losses`
stay defined. A NaN weight sum propagates. Evidence:
`tests/loss_policies.rs::all_ignored_and_zero_total_weight_mean_is_nan_by_default_and_zero_when_safe`;
[Losses and optimizers](tutorials/models_and_training/losses_and_optimizers.md) step 2.

**2.4 Build position masks from integers.** `Tensor::arange` over I64 plus a comparison gives an
exact Bool mask:

```rust
let positions = Tensor::arange(Arange::new(0i64, length as i64, 1))?;
let causal = positions.unsqueeze(1)?.ge(&positions.unsqueeze(0)?)?; // [i, j] = i >= j
```

This is `layers::attention::causal_mask`. A per-sample padding mask is any Bool Tensor that
broadcasts to `[batch, heads, queries, keys]` (the tests use per-sample and rectangular masks). Polarity is part of the
contract: in `scaled_dot_product_attention_with` a **true** element takes part. An explicit mask
and the causal option are mutually exclusive. Evidence:
`tests/attention_embedding.rs::mask_polarity_cross_lengths_and_fully_masked_rows`,
`unequal_lengths_with_per_sample_and_rectangular_masks_match_f64_values_and_gradients`, and the
planted `network_faults.rs::inverted_attention_mask_polarity_is_detected`.

**2.5 Fully masked rows have a defined result; `-inf` is for padding.** A query whose keys are all
masked produces attention output zero (the library's defined result), so the attention layer
returns exactly the output bias for that row, its query gradient is exactly zero, and no NaN
reaches other rows or the shared projections. The policy is stated for Bool masks;
a hand-written additive `-inf` mask over a fully masked row is not claimed. Use `-inf` where a
value must never win a `max`: `layers::pooling::max_pool2d_padded` pads with `f32::NEG_INFINITY`,
so a border element cannot win even when every real value is negative (zero padding is a
planted fault). Evidence: `tests/attention_embedding.rs::a_fully_masked_row_is_the_output_bias_with_zero_gradient_and_no_nan_leakage`,
`tests/pooling_and_composition.rs::max_pool_padding_never_wins_ties_keep_the_first_element_and_overlaps_accumulate`.

**2.6 Dropout masks come from an explicit key** (recipe 3.9).

## 3. State management

**3.1 Update parameters under `no_grad`, in place.** An in-place update of a leaf that requires
gradients, while recording is on, is an `ErrorKind::Gradient` error that changes nothing.

```rust
let _guard = no_grad();
weight.sub_(&step)?;   // the handle stays a leaf and records the next pass
```

The update preserves the leaf's published gradient until an explicit `zero_grad`. An older clone
of the leaf is stale after the update: `zero_grad` on it is an error. `no_grad()` restores the previous mode
on drop, and `enable_grad()` nests inside it. Evidence: `tests/gradtrack.rs::a_leaf_updates_only_under_no_grad_and_old_clones_go_stale`,
`enable_grad_nests_inside_no_grad`. Optimizers (`Sgd`, `AdamW`, `RmsProp`, `Adagrad` in
`src/optimizers.rs`) do exactly this in `step`.

**3.2 `detach`, `no_grad` and a frozen view are three different tools.**

| Tool | What it does | Use for |
|---|---|---|
| `tensor.detach()` | Same values, no gradient identity; later operations on it record nothing back to the source | Targets, replay rows, logged scalars, truncating BPTT (`tests/dropout_recurrent.rs::detaching_the_state_truncates_history_exactly_where_the_application_says`) |
| `no_grad()` guard | Nothing created inside the scope records a graph; does not change `requires_grad` of any Tensor | Parameter and running-statistic updates, evaluation, rollouts |
| `Parameters::frozen_view()` | Detached views of the store's own buffers, no copy | Reading a critic as constants while the action path stays differentiable (`tests/rl_critic.rs::an_actor_loss_through_frozen_critics_reaches_the_actor_and_no_critic`; the `td3` program) |

A frozen `Param` read without `detach` still receives a gradient: that is a planted fault
(`tests/network_faults.rs::a_frozen_slot_read_without_detach_receives_a_gradient_and_is_detected`).
Wrapping the critic forward in `no_grad` cuts the actor path as well: the result has no graph and
requesting the actor's gradient is refused with the `Gradient` error kind.

**3.3 Train/eval is the application's flag, and independent of `no_grad`.** `layers::Mode` is a
plain enum the caller passes; nothing in the library infers it. It decides batch statistics versus
running statistics and dropout, and nothing else. `no_grad` decides only whether a graph is
recorded, and does not change any Tensor's `requires_grad`. Set them separately: training is
`Train` with recording on; validation is `Inference` under `no_grad`, as the `training_loop`
program does. `BatchNorm::forward` reads only `Mode`, and in `Train` it updates its
running statistics under its own inner `no_grad`. The programs exercise the first two settings;
`Train` under an outer `no_grad` has no test of its own and is stated from the source only.
Evidence: `tests/norm_statistics.rs::batch_norm_train_inference_and_running_statistics_follow_the_definitions`;
[Models](tutorials/models_and_training/models.md) step 3.

**3.4 Running statistics are state, not parameters.** `Parameters::add_state` holds Tensors
that are never differentiated and never handed to an optimizer; `BatchNorm` updates them with
`mul_` and `add_` under `no_grad` as `running = (1 - momentum) * running + momentum * batch`.
`Mode::Inference` changes no state (compared bit for bit in the test above).

**3.5 `Tensor::clone` is an alias, `detach` is a view, and a copy is explicit.** A clone shares
the gradient leaf: a backward through a clone fills the original's `grad()`. `detach()` makes a
new handle with no gradient identity, so `weight.detach().requires_grad(true)` is a *new leaf* that
does not feed the old one. To get an independent buffer (a DQN target, a snapshot that must not
change), copy it: `store::checked_copy` writes a new buffer with `copy_` and evaluates it at once;
`Parameters::frozen_copy` does it for a whole store. Cloning a tracked store's handles shares
the originals' gradient identity instead. Evidence: `tests/gradtrack.rs::a_clone_shares_the_leaf_and_detach_makes_a_new_one`;
`src/bin/reinforcement_learning/dqn.rs` (target network). Loading a file gives
untracked Tensors; wrap them as new leaves (`detach().requires_grad(true)`), never as clones of an
old leaf ([Save and load tensors](tutorials/basics/save_and_load_tensors.md) step 4; [Gradients](tutorials/basics/gradients.md) step 3).

**3.6 Optimizer state is ordinary Tensors; absent differs from zero.** State Tensors have no
`requires_grad` and start at zero or Adagrad's configured initial accumulator. `step` takes the
gradients explicitly, except `ClippedAdamW::step`, which reads and clears the leaf gradients
([recipe](../crates/train-station-examples/src/optimizers/clipped_adamw.rs), tested in `tests/optimizers/clipped_adamw.rs`).
A parameter whose gradient is `None` (unused or frozen) is skipped completely: no
state change, no step count, no weight decay. A present all-zero gradient is a real update:
momentum keeps moving, Adam moments decay, weight decay applies. Evidence:
`tests/optimizers/main.rs::absent_gradients_skip_and_zero_gradients_update`,
`optimizer_state_is_detached_and_updates_do_not_record`.

**3.7 Gradient accumulation, clearing and the nonfinite policy.** Backward adds into a leaf's
gradient until `zero_grad` (`zero_gradients(&parameters)` clears a set). Divide each microbatch
loss by the **full** batch size so microbatches of unequal size sum to the full-batch gradient.
Order the update as: backward, collect gradients, **finite check**, clip, optimizer step, clear.
`finite_gradient_step` (`src/support/loop_policies.rs`) reads one Bool (`isfinite().all()` over the
gradients) and runs `apply` only if it is true. With `NonFinitePolicy::Skip` the batch is dropped
and parameters, optimizer moments and step counts are bit-identical to before; with `Error` the run
fails with nothing modified. The check comes first because `clip_global_norm` of a NaN gradient
makes every gradient NaN, and a step writes NaN into the optimizer moments where it cannot be
undone. A skipped batch equals a run that never saw it. Evidence: `tests/gradtrack.rs::gradients_accumulate_until_zero_grad_and_seeds_scale_them`,
`tests/optimizers/main.rs::accumulation_with_full_batch_weights_equals_the_full_batch_gradient`,
`tests/loop_policies.rs::unequal_microbatches_weighted_by_size_equal_the_full_batch_gradient`,
`a_nonfinite_gradient_changes_no_parameter_or_optimizer_state`,
`skipping_a_bad_batch_equals_a_run_that_never_saw_it`,
`a_real_backward_pass_that_overflows_is_caught_before_clipping_and_the_step`. The
`isfinite` predicate says the values are finite; it says nothing about whether a gradient
exists (`None` is an absent gradient, handled by recipe 3.6). Early stopping is a plain value
(`EarlyStopping::observe`): a NaN or infinite metric never counts as an improvement.

**3.8 `backward` consumes its graph.** A second `backward` over a consumed history is an
`ErrorKind::Gradient` error (and publishes nothing) unless the pass used
`backward_with(BackwardOptions::new().with_retain(true))`, so a long run keeps no history
alive.
Evidence: `tests/gradtrack.rs::consumed_history_is_a_gradient_error_and_retain_allows_reuse`.

**3.9 Random keys are application state.** A key is a `GeneratorState::new(seed).with_counter(counter)`. The
caller passes the key of the next unreserved sample, receives the key after the call
(`key.advance(count)`), and stores it. The same key replays the same mask, an advanced key draws a
new one, `Mode::Inference` reserves nothing, and the key belongs in any checkpoint that must resume
exactly. Dropout is `uniform(shape, key, ..)` compared with `rate`, cast to F32 and scaled by
`1 / (1 - rate)`. Evidence: `tests/dropout_recurrent.rs::dropout_keys_are_owned_replayed_and_edge_rates_are_exact`,
`network_faults.rs::dropout_without_rescaling_and_stale_keys_are_detected`. A compiled
`Fusion` takes the mask as an ordinary input, never a hidden random stream.

## 4. Mixed precision

There is no autocast, loss scaler or master-weight manager. Mixed precision is the
application's explicit use of `Tensor::cast` or `cast_with`, together with the `with_dtype`
options on supported reductions and normalization operations. Floating casts preserve the
gradient path and return its contribution in the source dtype. `CastMode` selects the
integer-conversion policy; it does not enable automatic mixed precision.

The [generated support ledger](support-ledger/README.md) and its
[machine-readable grid](support-ledger/support-ledger.json) own operation × dtype × device ×
forward/VJP coverage. Read the exact operation and mode there, including its divergences,
reference gaps and hardware deferrals. A `supported` cell records obligations, not an
executed pass for every shape, option or layout. The
per-operation CPU rule of the 0.4 release scope covers the
PyTorch 2.14 CPU dtype set for each shipped operation, intersected with the 17 builtin
dtypes. F32, Bool masks and I64 indices remain the required composition workflow; the
other CPU dtypes are not restricted to the old step 38/40/41 subsets.

Choose storage and accumulation precision for the whole path, including its backward
rules, then cast at the intended boundaries. Half results can use wider internal
accumulation without changing their published dtype; the operation's contract determines
its rounding boundaries. `ReduceOptions::with_dtype`, `NormOptions::with_dtype` and
`AxisOptions::with_dtype` explicitly select the supported input conversion and result dtype.
They do not change precision globally. The ledger's `*_with_dtype` families distinguish
those obligations from the default-dtype paths.

The [Tensors](tutorials/basics/tensors.md) guide (step 6) demonstrates explicit casts and
an F64 widening. These examples do not establish an end-to-end mixed-precision
accuracy or speed guarantee. Unsupported work is refused rather than silently moved to
another device. CUDA retains its separately bounded domain and hardware evidence in the ledger.

## 5. Persistence

**5.1 Two artifacts, not one.**

| | Inference artifact | Resume checkpoint |
|---|---|---|
| Purpose | Predict | Continue training exactly |
| Holds | Parameters, state a prediction reads (running statistics, normalization), manifest | Everything in the inference artifact plus optimizer moments and per-parameter step counts, optimizer settings, step, batch size, and the random key (algorithm, seed, counter) that selects the next batch |
| Example | `save_inference` / `load_inference`, or `save_model` / `load_model` (`src/support/artifact.rs`) | `save_checkpoint` / `restore_checkpoint` (`src/checkpoint/mod.rs`) |
| Written | After training; a fresh process reloads it | At a completed-update boundary: no partial accumulation, no pending backward |

Miss one item a resume depends on and the continued run silently differs, so the manifest lists
them and a restore rejects a missing or different one. Guides: [Save and load tensors](tutorials/basics/save_and_load_tensors.md) and [Save and load models](tutorials/models_and_training/save_and_load_models.md).

**5.2 What a file never holds.** A saved Tensor is logical values and a shape. It carries no
gradient, no graph history, no storage layout or alias relation and no device identity. A compiled
executable is never saved either: the file holds named Tensors and text, loading reads data and
runs nothing the file supplies, and an executable belongs to its runtime, so it is regenerated for
the runtime that loads the model ([Ease versus speed](tutorials/runtime_and_performance/ease_vs_speed.md);
`tests/compiled_fusion.rs`). Live gradient
graphs are outside Tensor persistence. A loaded Tensor is a detached CPU Tensor; enabling
gradients (`detach().requires_grad(true)`, recipe 3.5) and any device transfer are explicit steps.

**5.3 Restore: validate everything, then replace.** The restore reads the header, validates the
manifest and every entry's name, shape and dtype **before** any payload, loads into locals,
builds new leaves and fresh optimizer state, and only then assigns. A renamed entry, a reshaped or
F64 weight, a wrong version or manifest field, a truncated file and a flipped payload byte are each
rejected with the target unchanged. `Limits` bound what a hostile file can make the loader allocate;
digests detect a changed payload and do not authenticate a file. Evidence: `tests/checkpoint.rs::every_alteration_is_rejected_by_class_without_touching_the_model`,
`every_manifest_field_is_validated_before_any_mutation`, `tests/artifact_and_data.rs::damaged_or_mismatched_files_are_rejected_before_the_store_changes`,
`tests/persistence.rs::limits_reject_before_loading_and_digests_catch_flipped_bytes`.

**5.4 Reproducibility limits.** Exact representation round trips (NaN payloads, signed zero,
integers wider than 32 bits as decimal strings) are specified by the formats
([JSON v1](../crates/train-station/docs/json-v1.md), [binary v1](../crates/train-station/docs/binary-v1.md);
plans 99,
100,
101) and verified on the host
below. Resuming
bit for bit is claimed only for the **same hardware, build profile and thread configuration**:
`tests/checkpoint.rs::resume_equals_the_uninterrupted_run_for_every_split` compares every split
point against the uninterrupted run on this host. The verified host is Linux x86-64 GNU,
little-endian, CPU. Bit-identical continuation on a different CPU, instruction set, build or
thread configuration, or on a device, is not claimed. The portable inference artifact is
exact in its stored values; the predictions computed from it are not claimed to be bit-identical
across such changes. The `Portable` archive profile refuses dtypes safetensors cannot name (`i128`,
`u128`, `c128`, custom); the default `TrainStationV1` profile stores them as tagged entries.
