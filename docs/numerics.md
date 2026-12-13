# <img src="assets/icons/op.png" height="44" align="absmiddle" alt=""> Numerics

The numerical contract: which formulas stay finite, how NaN, infinity and signed zero behave,
what is bit-reproducible, and the rules for masks, training state and mixed precision. The
verified tier is dense F32 on the CPU with Bool masks and I64 indices; anything no test backs is
marked "not claimed". This page makes no performance statement.

**At a glance**

| Topic | Rule in one line |
|---|---|
| [Stable numerics](#stable-numerics) | Use the fused stable primitive; sanitize an operand before the operation that needs it |
| [NaN, infinity and signed zero](#nan-infinity-and-signed-zero) | IEEE by default; extremes keep the first NaN; F32 matmul publishes one canonical NaN |
| [Determinism](#determinism) | CPU bits depend only on input bits, shapes and attributes, never on ISA or thread count |
| [Masks](#masks) | A Bool mask selects values; it cannot repair a producer, so sanitize first |
| [State](#state) | Update under `no_grad`; `Mode` and `no_grad` are independent; absent gradient differs from zero |
| [Mixed precision](#mixed-precision) | No autocast: explicit casts and `with_dtype` options |

The losses, layers and loop helpers named here live in `crates/train-station-examples/src/`;
the [Evidence](#evidence) table lists the tests that hold each rule.

## Stable numerics

| Quantity | Write | Not |
|---|---|---|
| `softplus(x)` | `x.logaddexp(&zero)` | `(1 + x.exp()).log()` |
| BCE on logits | `bce_with_logits_loss` (`logaddexp` form) | `-log(sigmoid(x))` |
| Log probabilities | `logits.log_softmax(dim)` | `logits.softmax(dim).log()` |
| `log(sum(exp(x)))` | `x.logsumexp_dim(dim, keepdim)` | `x.exp().sum().log()` |

**Make an operand valid before the operation that needs it.** `sqrt(0)` has an infinite
derivative, `log(0)` is `-inf` and `0 * -inf` is NaN. Replace the bad operand, apply the
operation, then select the result. This is `kl_div_elements`; value and gradients stay finite even
against a `-inf`, `+inf` or NaN log probability:

```rust
let impossible = target.eq(&Tensor::scalar(0.0f32)?)?;
let safe = Tensor::scalar(1.0f32)?.where_cond(&impossible, target)?; // 1 where impossible
let safe_input = Tensor::scalar(0.0f32)?.where_cond(&impossible, log_input)?;
let term = target.mul(&safe.log()?.sub(&safe_input)?)?;
let term = Tensor::scalar(0.0f32)?.where_cond(&impossible, &term)?; // 0 where impossible
```

`a.where_cond(&condition, &b)` returns `a` where the condition is true and `b` elsewhere.

- **Norms and denominators:** `cosine_similarity` floors the norm at `eps` with the same pattern,
  so a zero vector gives similarity `0` and a finite gradient. `clip_global_norm` adds `1e-6` to
  the norm and caps the coefficient at 1, so a zero norm divides nothing.
- **Edge rates:** `Dropout` returns the input for `rate <= 0` and zeros for `rate >= 1` before the
  `1 / (1 - rate)` scale.
- **Variance:** `var_dims(&VarOptions::new(dims, keepdim, correction))` takes the correction
  explicitly. Normalization uses the biased variance (`correction` 0); `BatchNorm` running
  variance stores the unbiased estimate; fewer than two values per channel in training is an
  error. Add `epsilon` inside the `rsqrt`.

## NaN, infinity and signed zero

| Operation | Rule |
|---|---|
| Elementwise arithmetic | IEEE 754: one correctly rounded operation each; NaN propagates; `log(0)` is `-inf` (no error) |
| `eq`, `ne`, `lt`, ... | IEEE: `NaN == x` is false (also `NaN == NaN`), `NaN != x` is true, `-0 == +0` |
| `max`, `min` (reductions) | Ties, including signed zero, keep the first row-major value; the first NaN's bits are the result |
| `argmax`, `argmin` | A NaN beats every finite value; the first index wins ties (signed zero, two NaNs) |
| `maximum`, `minimum` | Either NaN gives a canonical quiet NaN; a tie keeps the left operand's bits, including the zero sign |
| `clamp` | NaN input stays NaN; a NaN bound gives NaN; the gradient passes only strictly between the bounds |
| F32 `matmul` | Any NaN is published as the quiet NaN `0xffc00000`; other results keep the chain's bits |
| Sum | An empty sum is `+0.0`; sum lanes start at `+0.0`, so a lone `-0.0` sums to `+0.0` |
| Contraction | Empty `K` gives `+0.0`; a nonempty chain keeps IEEE signed zero, including `-0` on underflow |
| `cast` (float to integer) | `Exact` (default) refuses a fraction or out-of-range value; `Truncate` refuses NaN and infinity; `Saturate` maps NaN to 0 |
| Persistence | Exact bits: NaN payloads, infinities, `-0.0` and subnormals round-trip ([File formats](file-formats.md)) |

The library never enables flush-to-zero or denormals-are-zero, so subnormals follow IEEE 754 (and
can be slow on x86). Bit invariance assumes the default floating-point environment on every
participating thread; the library does not reset a caller's changed environment.

## Determinism

- **Canonical CPU numerics.** The built-in policy is `operation::Numerics::STRICT`. Output bits
  are a function of input bits, shapes and attributes only, not of ISA path, worker count,
  tiling, strides or offset, fusion or tuning.
- **Sums** use one fixed blocked tree in logical order (F32: 64 lanes, 1024-element blocks; F64:
  32 lanes, 512-element blocks). No reassociation.
- **Matrix products** follow one ascending-K FMA chain from `+0.0`, without split-K. A product with
  one output column (dot, matrix-vector) is the sum tree over fused products. A one-row `linear`
  is a matrix-vector product, so its bits differ from the same row inside a batch.
- `Numerics::allow_contraction` and `allow_reassociation` (via `RuntimeBuilder::numerics`) are
  extension permissions; no relaxed built-in kernel uses them.
- **Random values** come from counter-based keys (`GeneratorState`) with no hidden global state.
- **Measured:** one seeded `[256, 256]` matmul gives the same checksum with and without
  `parallel`, caller-only or with helpers, and under `-C target-cpu=native`
  ([Cargo features](getting-started.md#cargo-features)). PyTorch gives different bits for the same
  matmul at 24 and at 1 thread.
- **Resume scope.** A resumed checkpoint equals the uninterrupted run bit for bit on the verified
  host (Linux x86-64 GNU, CPU) with the same build profile and thread configuration. Across a
  different CPU, instruction set, build or device it is not claimed.
- The full policy text is the `Numerics` rustdoc
  ([`operation/numerics.rs`](../crates/train-station/src/operation/numerics.rs)). Device providers
  have their own bounded numerics ([CUDA](cuda.md)).

## Masks

- **A Bool mask has no gradient.** `where_cond` sends the gradient to the selected value and
  exactly zero to the other. An additive F32 mask given to `scaled_dot_product_attention_with` is
  differentiable; a Bool mask is not.
- **Selection cannot repair a producer.** The unselected branch still runs: a selected-away
  `gather` with a bad label is an `Index` error, and a selected-away `log(0)` puts `0 * inf` (NaN)
  into the gradient. Sanitize the producer's input, then select:

```rust
// Ignored labels become class 0 before the gather reads them, then the sample is zeroed.
let kept = classes.ne(&Tensor::scalar(ignored)?)?;
let safe = classes.mul(&kept.cast(&I64_DTYPE)?)?;
let picked = weighted.gather(1, &safe.unsqueeze(1)?)?.squeeze(Some(1))?;
let losses = picked.neg()?.where_cond(&kept, &Tensor::scalar(0.0f32)?)?;
```

- **Ignored labels.** `ignore_index` defaults to `Some(-100)` as in PyTorch. When every sample is
  ignored the weighted mean is NaN (IEEE, as in PyTorch); the `*_safe_mean` variants
  (`ClassLossTerms::safe_mean`, `cross_entropy_with_safe_mean`, `nll_loss_with_safe_mean`) give
  exactly `0` with a zero gradient. Any other invalid label is an `Index` error.
- **Position masks from integers:** `layers::attention::causal_mask` is
  `positions.unsqueeze(1)?.ge(&positions.unsqueeze(0)?)?` over an I64 `arange`. In
  `scaled_dot_product_attention_with` a **true** element takes part; an explicit mask and the
  causal option are mutually exclusive.
- **Fully masked rows** (Bool masks) give attention output zero, a zero query gradient and no NaN
  in other rows.
- **Excluded pairs** in F32 attention without dropout (a false Bool element, an F32 mask element
  of exactly `-inf`, a causal future key) take no part in their row: no output or gradient
  depends on their key, value or score, and a row with no pair that takes part is `+0.0` forward
  and backward. PyTorch 2.14 adds `-inf` and multiplies the zero probability instead, so a
  non-finite masked value gives NaN there and a masked pair's gradient can be `-0.0`.
- **`-inf` is for padding a max:** `max_pool2d_padded` pads with `f32::NEG_INFINITY` so a border
  never wins.

## State

| Tool | Does | Use for |
|---|---|---|
| `tensor.detach()` | Same values, no gradient identity | Targets, replay rows, logged scalars, truncated BPTT |
| `no_grad()` guard | Records no graph in its scope; `requires_grad` unchanged | Parameter and running-statistic updates, evaluation, rollouts |
| `Parameters::frozen_view()` | Detached views of the store, no copy | Reading a critic as constants while the actor path stays differentiable |
| `store::checked_copy`, `Parameters::frozen_copy` | An independent buffer | Target networks, snapshots |

- **Update in place under `no_grad`.** Updating a recording leaf is a `Gradient` error that changes
  nothing. The update keeps the published gradient until `zero_grad`; an older clone goes stale.
- **`Mode` and `no_grad` are independent.** `Mode` chooses batch versus running statistics and
  dropout; `no_grad` chooses only whether a graph is recorded. Training uses `Train` with
  recording on; validation uses `Inference` under `no_grad`.
- **Running statistics are buffers** (`Parameters::add_buffer`), never differentiated or optimized.
  `Mode::Inference` changes no state.
- **Clone aliases, detach cuts, copy is explicit.** A clone shares the leaf; a loaded Tensor becomes
  trainable as a new leaf (`detach().requires_grad(true)`).
- **Absent differs from zero.** A `None` gradient skips the parameter (no state change, no step
  count, no weight decay); a present zero gradient is a real update.
- **Non-finite policy.** Check `isfinite().all()` over the gradients before clipping
  (`finite_gradient_step`): `NonFinitePolicy::Skip` leaves parameters and optimizer state
  bit-identical, equal to a run that never saw the batch; `Error` fails with nothing modified.
  Clipping first would turn every gradient NaN and poison the optimizer moments.
- **`backward` consumes its graph** unless `BackwardOptions::new().with_retain(true)`.
- **Random keys are application state.** Draw each key with `GeneratorState::take(&shape)`, which
  moves the state past the samples drawn, and store the state in any checkpoint that must resume
  exactly. `Mode::Inference`
  reserves nothing; a compiled `Fusion` takes the mask as an ordinary input.

## Mixed precision

- There is no autocast, loss scaler or master-weight manager. Mixed precision is explicit
  `cast` / `cast_with` plus the `with_dtype` options of `ReduceOptions`, `NormOptions` and
  `AxisOptions`; none changes precision globally.
- Floating casts keep the gradient path and return its contribution in the source dtype.
- Half results may accumulate wider internally without changing their published dtype.
- The [support ledger](support-ledger/README.md) is the source of truth for operation, dtype,
  device and forward/VJP coverage. On the CPU each shipped operation supports PyTorch 2.14's CPU
  dtype set for it, intersected with the 17 built-in dtypes.
- Unsupported work is refused, never moved to another device. No end-to-end mixed-precision
  accuracy or speed guarantee is claimed.

## Evidence

Tests are in [`crates/train-station-examples/tests/`](../crates/train-station-examples/tests/).
Several plant the wrong formula and check that it is detected.

| Rule | Tests |
|---|---|
| Stable losses, norms, edge rates | `loss_stability.rs`, `class_loss_checks.rs`, `dropout_recurrent.rs`, `norm_statistics.rs` |
| Masks, ignored labels, padding | `class_loss_checks.rs`, `loss_policies.rs`, `attention_embedding.rs`, `pooling_and_composition.rs` |
| Planted faults (mask polarity, frozen slot, variance, dropout) | `network_faults.rs` |
| Gradient state, clones, consumption | `gradtrack.rs`, `rl_critic.rs` |
| Optimizers, accumulation, non-finite policy | `optimizers/main.rs`, `loop_policies.rs` |
| Checkpoints and resume | `checkpoint.rs`, `persistence.rs`, `artifact_and_data.rs` |
