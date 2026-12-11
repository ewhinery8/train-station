# Support ledger

What Train Station supports: every operation, by dtype and by forward pass or gradient (VJP), on the
CPU, plus the optional CUDA provider. `train-station-validate ledger` generates this page and
[`support-ledger.json`](support-ledger.json) ([schema](support-ledger.schema.json)) from the
operation registry and the validation catalog, and CI fails when they are out of date with the code.
Do not edit them by hand; regenerate them with the command below, or add `--check` to compare
without writing.

```sh
cargo run --profile examples -p train-station-validation --bin train-station-validate -- ledger
```

## At a glance

| | |
|---|---|
| Operations | 131 on the CPU ([matrix](#operation-matrix)) |
| Dtypes | 17; gradients on f32, f64, f16, bf16, c64 and c128 ([by dtype](#dtypes)) |
| Model building blocks | 17 of 17 supported ([table](#model-building-blocks)) |
| Differences from PyTorch | 12 ([list](#differences-from-pytorch)) |
| GPU | Optional CUDA provider: F32 `add`, `matmul` and `mul` ([details](#optional-cuda-provider)) |
| Open gaps | None |

## Dtypes

Operations each dtype supports on the CPU, out of 131, for the forward pass and with gradients. Each
operation supports the dtypes PyTorch 2.14 supports for it on the CPU, within these 17. Dtypes on
one row behave identically; the counts include the cells the notes list.

| Dtype | Forward | Gradients | Notes |
|---|---|---|---|
| f32 | 128 | 101 |  |
| f64 | 123 | 101 |  |
| f16, bf16 | 121 | 99 |  |
| c64, c128 | 87 | 71 | 2 have no LibTorch reference (R) |
| bool | 101 | 0 | 8 have no LibTorch reference (R); 2 accepted, not validated (D) |
| i8, i16, i32, i64, u8 | 113 | 0 | 4 have no LibTorch reference (R); 1 accepted, not validated (D) |
| u16, u32, u64 | 104 | 0 | 1 differs from LibTorch by design (W); 19 have no LibTorch reference (R); 1 accepted, not validated (D) |
| i128, u128 | 104 | 0 | 2 differ from LibTorch by design (W); 58 have no LibTorch reference (R); 1 accepted, not validated (D) |

## Model building blocks

A building block is supported when every operation it needs is supported on f32 (with bool masks and
i64 indices) and its example program and tests exist. The ledger checks this from the code and does
not run the programs; the JSON lists each block's operations.

| Building block | Status | Primitives | Example |
|---|---|---|---|
| Dense/MLP, residual projections | Supported | 12 | [`training_loop`](../../crates/train-station-examples/src/bin/models_and_training/training_loop.rs), [`models`](../../crates/train-station-examples/src/bin/models_and_training/models.rs) |
| Conv1d/Conv2d and a small residual CNN | Supported | 6 | [`models`](../../crates/train-station-examples/src/bin/models_and_training/models.rs) |
| Max/average/global pooling; constant padding | Supported | 7 (alternative: `concatenate`) | [`models`](../../crates/train-station-examples/src/bin/models_and_training/models.rs) |
| Embedding and one-hot labels | Supported | 5 | [`models`](../../crates/train-station-examples/src/bin/models_and_training/models.rs), [`tensors`](../../crates/train-station-examples/src/bin/basics/tensors.rs) |
| BatchNorm, LayerNorm, GroupNorm, RMSNorm | Supported | 10 (alternative: `layer_norm`, `rms_norm`) | [`models`](../../crates/train-station-examples/src/bin/models_and_training/models.rs), [`ease_vs_speed`](../../crates/train-station-examples/src/bin/runtime_and_performance/ease_vs_speed.rs) |
| Vanilla RNN, GRU and LSTM cells | Supported | 9 | [`models`](../../crates/train-station-examples/src/bin/models_and_training/models.rs), [`training_loop`](../../crates/train-station-examples/src/bin/models_and_training/training_loop.rs) |
| Multi-head self/cross attention and transformer block | Supported | 17 (alternative: `scaled_dot_product_attention`) | [`models`](../../crates/train-station-examples/src/bin/models_and_training/models.rs) |
| Dropout and initialization | Supported | 8 | [`models`](../../crates/train-station-examples/src/bin/models_and_training/models.rs) |
| MSE, MAE, Huber/smooth-L1, L1/L2 penalties, cosine loss | Supported | 12 | [`losses_and_optimizers`](../../crates/train-station-examples/src/bin/models_and_training/losses_and_optimizers.rs) |
| BCE with logits / softplus | Supported | 6 | [`losses_and_optimizers`](../../crates/train-station-examples/src/bin/models_and_training/losses_and_optimizers.rs) |
| NLL / cross-entropy and KL-style loss | Supported | 15 (alternative: `cross_entropy`) | [`losses_and_optimizers`](../../crates/train-station-examples/src/bin/models_and_training/losses_and_optimizers.rs) |
| SGD, Adam/AdamW, RMSProp/Adagrad, AMSGrad | Supported | 10 | [`losses_and_optimizers`](../../crates/train-station-examples/src/bin/models_and_training/losses_and_optimizers.rs) |
| Training loop and batching | Supported | 15 | [`training_loop`](../../crates/train-station-examples/src/bin/models_and_training/training_loop.rs), [`losses_and_optimizers`](../../crates/train-station-examples/src/bin/models_and_training/losses_and_optimizers.rs) |
| Tensor persistence and user-owned checkpoints | Supported | 3 | [`save_and_load_tensors`](../../crates/train-station-examples/src/bin/basics/save_and_load_tensors.rs), [`save_and_load_models`](../../crates/train-station-examples/src/bin/models_and_training/save_and_load_models.rs) |
| PPO with a Tensor simulator | Supported | 13 | [`ppo`](../../crates/train-station-examples/src/bin/reinforcement_learning/ppo.rs) |
| DQN with a Tensor simulator | Supported | 13 | [`dqn`](../../crates/train-station-examples/src/bin/reinforcement_learning/dqn.rs) |
| TD3 with a Tensor simulator | Supported | 11 | [`td3`](../../crates/train-station-examples/src/bin/reinforcement_learning/td3.rs), [`sac`](../../crates/train-station-examples/src/bin/reinforcement_learning/sac.rs) |

## Differences from PyTorch

- Only the 17 built-in dtypes exist (no complex32, float8, quantized or bit types). u16, u32, u64,
  i128 and u128 go beyond LibTorch, so many of their cells have no LibTorch reference (R).
- Some operations accept dtypes LibTorch refuses: `mean` on integers and Bool `sub_scalar` are
  checked independently (R); `norm` on integers is accepted but not validated (D).
- No autocast or gradient scaler: mixed precision uses explicit casts and the output-dtype option of
  `sum`, `sum_dims`, `mean`, `product`, `cumsum`, `cumprod`, `norm`, `softmax` and `log_softmax`.
- `reshape` and `flatten` refuse a non-contiguous source (call `contiguous` first) where PyTorch
  copies. `reshape` and `expand` have no `-1` inference. `slice` bounds never clamp; `index` slice
  bounds do, as in PyTorch.
- `concatenate` refuses an empty 1-D piece next to higher-rank pieces; PyTorch skips it.
- `scatter` with duplicate indices keeps the last write, and the backward pass sends the gradient
  only to that last writer; LibTorch sends it to every duplicate.
- `cross_entropy` probability targets and class weights must have the logits' dtype; PyTorch
  promotes them.
- `set_index_` requires the value to have the target's dtype; a mismatch is refused and leaves the
  target unchanged.
- Random tensors, including attention dropout, use Train Station's own keyed generator, so a seed
  gives different values than in PyTorch. `uniform`, `normal` and `linspace` take F64 parameters and
  default to F32 output.
- Complex `silu` (c64, c128) has no gradient: recording one is refused, as in LibTorch.
- There is no distributed training: tensors and gradients move between devices within one process,
  with no collectives across processes or GPUs.
- Where LibTorch's own result depends on its code path, CPU features or thread count, Train Station
  returns one fixed result, which can differ in the last bit, the sign of zero or a NaN payload:
  BF16 attention forward at a rounding midpoint, F64 `linear` and `bmm` gradients on large inputs,
  half-precision `layer_norm`, spatial F16 `cross_entropy`, F16 and BF16 convolution gradients, the
  zero sign of full `min()` and `max()`, complex `lerp` of (-0, -0) endpoints, overflowing complex
  products and the NaN payload of BF16 `scatter` and `scatter_add`.

## Optional CUDA provider

The optional `cuda` feature runs F32 `add` and `mul` (equal shapes, contiguous) and rank-2 `matmul`
with gradients, and fuses short `add`/`mul` chains. It is tested on one RTX 5080 Laptop GPU
(Linux/WSL2) and the ledger records no GPU runs, so its cells are marked H. Other operations, dtypes
and layouts are refused on the GPU, never moved to the CPU; multi-GPU work is not covered. Setup and
limits are in the [CUDA guide](../cuda.md).

## Operation matrix

Each cell is `forward/gradient` on the CPU: `S` supported, checked against LibTorch; `W` supported,
differs from LibTorch by design; `R` supported, no LibTorch reference; `G` work remaining; `H`
optional GPU provider, runs not recorded; `D` accepted, not validated; `-` not supported. Dtypes in
one column behave identically. The JSON also lists views and constructors that have no registered
operation.

| Operation | f32 | f64 | f16, bf16 | c64, c128 | bool | i8, i16, i32, i64, u8 | u16, u32, u64 | i128, u128 | cuda f32 |
|---|---|---|---|---|---|---|---|---|---|
| `abs` | S/S | S/S | S/S | S/S | -/- | S/- | -/- | -/- | -/- |
| `acos` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `acosh` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `add` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | H/H |
| `add_scalar` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `addcdiv` | S/S | S/S | S/S | S/S | R/- | R/- | R/- | R/- | -/- |
| `addcmul` | S/S | S/S | S/S | S/S | R/- | S/- | R/- | R/- | -/- |
| `all` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `any` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `arange` | S/- | S/- | S/- | -/- | -/- | S/- | W/- | W/- | -/- |
| `argmax` | S/- | S/- | S/- | -/- | R/- | S/- | R/- | R/- | -/- |
| `argmin` | S/- | S/- | S/- | -/- | R/- | S/- | R/- | R/- | -/- |
| `asin` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `asinh` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `atan` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `atan2` | S/S | S/S | S/S | -/- | S/- | S/- | S/- | R/- | -/- |
| `atanh` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `bitwise_and` | S/- | -/- | -/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `bitwise_not` | -/- | -/- | -/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `bitwise_or` | S/- | -/- | -/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `bitwise_xor` | S/- | -/- | -/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `bmm` | S/S | S/S | S/S | S/S | -/- | S/- | R/- | R/- | -/- |
| `cast` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `cast_f32_to_f64` | S/S | -/- | -/- | -/- | -/- | -/- | -/- | -/- | -/- |
| `cast_f64_to_f32` | -/- | S/S | -/- | -/- | -/- | -/- | -/- | -/- | -/- |
| `clamp` | S/S | S/S | S/S | -/- | S/- | S/- | R/- | R/- | -/- |
| `compact` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `concatenate` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `conv1d` | S/S | S/S | S/S | S/S | -/- | S/- | -/- | -/- | -/- |
| `conv2d` | S/S | S/S | S/S | S/S | -/- | S/- | -/- | -/- | -/- |
| `copy_f32` | S/S | -/- | -/- | -/- | -/- | -/- | -/- | -/- | -/- |
| `copy_f64` | -/- | S/S | -/- | -/- | -/- | -/- | -/- | -/- | -/- |
| `copy_host` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `cos` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `cosh` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `cross_entropy` | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- | -/- |
| `cumprod` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `cumsum` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `div` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `div_floor` | S/S | S/S | S/S | -/- | S/- | S/- | S/- | S/- | -/- |
| `div_scalar` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `div_trunc` | S/S | S/S | S/S | -/- | S/- | S/- | S/- | S/- | -/- |
| `eq` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `erf` | S/S | S/S | S/S | -/- | S/- | S/- | S/- | R/- | -/- |
| `erfc` | S/S | S/S | S/S | -/- | S/- | S/- | S/- | R/- | -/- |
| `exp` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `exp2` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `expm1` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `fill` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `fmod` | S/S | S/S | S/S | -/- | S/- | S/- | S/- | S/- | -/- |
| `fmod_scalar` | S/S | S/S | S/S | R/- | S/- | S/- | S/- | R/- | -/- |
| `gather` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `ge` | S/- | S/- | S/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `gelu` | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- | -/- |
| `gt` | S/- | S/- | S/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `index_select` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `isfinite` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `isinf` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `isnan` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `layer_norm` | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- | -/- |
| `le` | S/- | S/- | S/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `leaky_relu` | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- | -/- |
| `lerp` | S/S | S/S | S/S | S/S | R/- | R/- | R/- | R/- | -/- |
| `linear` | S/S | S/S | S/S | S/S | -/- | S/- | R/- | R/- | -/- |
| `linspace` | S/- | S/- | S/- | S/- | -/- | S/- | -/- | -/- | -/- |
| `log` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `log10` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `log1p` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `log2` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `log_softmax` | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- | -/- |
| `logaddexp` | S/S | S/S | S/S | S/S | R/- | R/- | R/- | R/- | -/- |
| `logical_and` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `logical_not` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `logical_or` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `logsumexp` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `lt` | S/- | S/- | S/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `masked_fill` | S/S | S/S | S/S | S/S | S/- | S/- | R/- | R/- | -/- |
| `masked_scatter` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `masked_select` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `matmul` | S/S | S/S | S/S | S/S | -/- | S/- | R/- | R/- | H/H |
| `max` | S/S | S/S | S/S | -/- | S/- | S/- | R/- | R/- | -/- |
| `max_all` | S/S | S/S | S/S | -/- | S/- | S/- | R/- | R/- | -/- |
| `max_dim` | S/S | S/S | S/S | -/- | S/- | S/- | R/- | R/- | -/- |
| `maximum` | S/S | S/S | S/S | -/- | S/- | S/- | S/- | S/- | -/- |
| `mean` | S/S | S/S | S/S | S/S | R/- | R/- | R/- | R/- | -/- |
| `min` | S/S | S/S | S/S | -/- | S/- | S/- | R/- | R/- | -/- |
| `min_all` | S/S | S/S | S/S | -/- | S/- | S/- | R/- | R/- | -/- |
| `min_dim` | S/S | S/S | S/S | -/- | S/- | S/- | R/- | R/- | -/- |
| `minimum` | S/S | S/S | S/S | -/- | S/- | S/- | S/- | S/- | -/- |
| `mul` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | H/H |
| `mul_scalar` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `ne` | S/- | S/- | S/- | S/- | S/- | S/- | S/- | S/- | -/- |
| `neg` | S/S | S/S | S/S | S/S | -/- | S/- | -/- | -/- | -/- |
| `norm` | S/S | S/S | S/S | S/S | D/- | D/- | D/- | D/- | -/- |
| `normal` | S/- | S/- | S/- | S/- | -/- | -/- | -/- | -/- | -/- |
| `pow` | S/S | S/S | S/S | S/S | D/- | S/- | R/- | R/- | -/- |
| `pow_scalar` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `product` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `randint` | S/- | S/- | S/- | -/- | S/- | S/- | S/- | W/- | -/- |
| `randperm` | S/- | S/- | S/- | -/- | -/- | S/- | -/- | -/- | -/- |
| `reciprocal` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `relu` | S/S | S/S | S/S | -/- | -/- | S/- | -/- | -/- | -/- |
| `remainder` | S/S | S/S | S/S | -/- | S/- | S/- | S/- | S/- | -/- |
| `remainder_scalar` | S/S | S/S | S/S | R/- | S/- | S/- | S/- | R/- | -/- |
| `rms_norm` | S/S | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- |
| `rsqrt` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `scaled_dot_product_attention` | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- | -/- |
| `scatter` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `scatter_add` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `set_index` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `shift_left` | S/- | -/- | -/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `shift_right` | S/- | -/- | -/- | -/- | S/- | S/- | S/- | S/- | -/- |
| `sigmoid` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `sign` | S/S | S/S | S/S | -/- | S/- | S/- | -/- | -/- | -/- |
| `silu` | S/S | S/S | S/S | S/- | -/- | -/- | -/- | -/- | -/- |
| `sin` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `sinh` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `softmax` | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- | -/- |
| `sqrt` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `square` | S/S | S/S | S/S | S/S | S/- | S/- | -/- | -/- | -/- |
| `stack` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `std` | S/S | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- |
| `sub` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `sub_scalar` | S/S | S/S | S/S | S/S | R/- | S/- | S/- | R/- | -/- |
| `sum` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `sum_dims` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | S/- | -/- |
| `tan` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `tanh` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
| `uniform` | S/- | S/- | S/- | S/- | -/- | -/- | -/- | -/- | -/- |
| `var` | S/S | S/S | S/S | S/S | -/- | -/- | -/- | -/- | -/- |
| `where_cond` | S/S | S/S | S/S | S/S | S/- | S/- | S/- | R/- | -/- |
