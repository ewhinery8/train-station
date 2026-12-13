//! The fundamental machine learning toolkit for Rust: PyTorch-style tensors, automatic
//! differentiation and a fast CPU runtime in pure Rust, with zero dependencies.
//!
//! Guides, performance results and the support ledger are in the
//! [repository](https://github.com/ewhinery8/train-station#readme).
//!
//! # Quick start
//!
//! No setup is needed on the CPU. Fit `y = 2x` by gradient descent:
//!
//! ```
//! use train_station::{Tensor, no_grad};
//!
//! let x = Tensor::from_slice(&[1.0_f32, 2.0, 3.0])?;
//! let y = Tensor::from_slice(&[2.0_f32, 4.0, 6.0])?;
//! let mut w = Tensor::scalar(0.5_f32)?.requires_grad(true)?;
//!
//! for _ in 0..50 {
//!     let loss = (&x * &w - &y).square()?.mean()?;
//!     loss.backward()?;
//!     let _guard = no_grad();
//!     let step = w.grad().expect("backward sets the gradient") * 0.1;
//!     w -= step;
//!     w.zero_grad()?;
//! }
//! assert!((w.item::<f32>()? - 2.0).abs() < 1e-4);
//! # Ok::<(), train_station::TensorError>(())
//! ```
//!
//! # Operators or methods
//!
//! Every operator calls the method of the same name (`&a + &b` is [`Tensor::add`],
//! `&a * 0.5` is [`Tensor::mul_scalar`], `a -= b` is [`Tensor::sub_`]), so both forms run the
//! same kernels and are deferred and fused the same way. An operator panics with the error that
//! the method returns. Use methods to handle errors with `?` and for operations without an
//! operator, such as [`Tensor::matmul`].
//!
//! # Deferred execution
//!
//! A result may be computed later than the call that created it, which lets the runtime fuse
//! chains of elementwise operations. Shape, dtype and device errors are returned by the call;
//! errors that depend on values appear when the value is observed ([`Tensor::item`],
//! [`Tensor::to_vec`], [`Tensor::eval`]). See [`Tensor`] for the full contract.
//!
//! # Threads
//!
//! [`Tensor`], [`Runtime`] and [`GradGuard`] are `!Send + !Sync`; values cross threads only
//! through explicit types such as [`Transfer`]. [`ExecutionGrant`] and [`TeamGrant`] are also
//! `!Send + !Sync`, so publication cannot be shared.
//!
//! [`ExecutionGrant`]: runtime::ExecutionGrant
//! [`TeamGrant`]: runtime::TeamGrant
//!
//! # Modules
//!
//! The crate root re-exports the types an ordinary program writes: [`Tensor`], dtypes, errors,
//! the [`Runtime`], gradient mode and the option types that `Tensor` methods take. Everything
//! else is at its domain path:
//!
//! | Module | Contents |
//! |---|---|
//! | [`tensor`] | [`Tensor`], builders, iterators, layouts and [`Transfer`] |
//! | [`dtype`] | Element types, dtype handles and custom dtype descriptors |
//! | [`gradtrack`] | Gradient mode, backward options and differentiation contracts |
//! | [`ops`] | Operation marker types and `Tensor` method arguments |
//! | [`plan`] | [`plan::Fusion`], [`plan::Executable`], compile options and planning extensions |
//! | [`runtime`] | [`Runtime`], devices, providers, CPU execution and tuning |
//! | [`memory`] | Allocation policy, pools and memory statistics |
//! | [`operation`] | Operation authorship contracts and catalog descriptors |
//! | [`kernel`] | Kernel authorship contracts; concrete kernels are in [`kernels`] |
//!
//! # Features
//!
//! | Feature | Default | Adds |
//! |---|---|---|
//! | `parallel` | yes | Library-owned CPU helper threads |
//! | `io` | yes | [`io`]: JSON and safetensors-compatible binary persistence |
//! | `cuda` | no | [`cuda`]: GPU providers; the driver loads at run time |
//!
//! Features never change a result. The `validation` feature exposes hidden controls for the
//! project's unpublished harness; they are unstable and outside the semver contract.
//!
//! # Stability
//!
//! Concrete kernel implementations are in [`kernels`]. The planning extension types
//! [`plan::Plan`], [`plan::Region`], [`plan::Lowering`] and [`plan::Generator`] and the details
//! exposed by [`plan::Explanation`] are a preview and may change in a 0.x release;
//! [`plan::Fusion`], [`plan::FusionBuilder`] and [`plan::Executable::explain`] are stable.

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/logo.png",
    html_favicon_url = "https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/logo.png"
)]
#![warn(missing_docs)]
#![cfg_attr(
    feature = "io",
    doc = r#"
# Persistence

The `io` feature (on by default) saves tensor data, without restoring graphs or device
placement. One call saves or loads with the defaults, which are safe for files from anywhere:

```no_run
use train_station::Tensor;
use train_station::io::{load_named, save_named};

let weight = Tensor::from_slice(&[1.0_f32, 2.0, 3.0])?;
weight.save("weight.safetensors")?;
let loaded = Tensor::load("weight.safetensors")?;
assert_eq!(loaded.to_vec::<f32>()?, vec![1.0, 2.0, 3.0]);

save_named("model.safetensors", [("weight", &weight)])?;
let parameters = load_named("model.safetensors")?;
assert_eq!(parameters["weight"].to_vec::<f32>()?, vec![1.0, 2.0, 3.0]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

For control, the `_with` forms take write options or a
[`LoadContext`](crate::io::LoadContext), the one place to set read limits:

```no_run
use train_station::{BuiltinCpuProvider, Runtime, Tensor};
use train_station::io::{Limits, LimitsSpec, LoadContext};

let runtime = Runtime::builder().install(BuiltinCpuProvider)?.build()?;
let limits = Limits::try_new(LimitsSpec {
    encoded_bytes: 1 << 20,
    selected_bytes: 64 << 10,
    ..LimitsSpec::default()
})?;
let context = LoadContext::new(&runtime).with_limits(limits);
let upload = Tensor::load_with("upload.safetensors", &context)?;
println!("loaded {} values", upload.numel());
# Ok::<(), Box<dyn std::error::Error>>(())
```
"#
)]
#![cfg_attr(docsrs, feature(doc_cfg))]

// The CUDA unit tests share the public integration-test rig.
#[cfg(all(test, feature = "cuda"))]
extern crate self as train_station;

#[cfg(doctest)]
mod affinity_doctests;
mod consist;
#[cfg(feature = "cuda")]
#[cfg_attr(docsrs, doc(cfg(feature = "cuda")))]
pub mod cuda;
pub mod dtype;
mod error;
mod execution;
pub mod gradtrack;
#[cfg(feature = "io")]
#[cfg_attr(docsrs, doc(cfg(feature = "io")))]
pub mod io;
pub mod kernel;
pub mod kernels;
mod layout;
pub mod memory;
pub mod operation;
pub mod ops;
pub mod plan;
pub mod runtime;
pub mod tensor;
#[cfg(test)]
mod tests;
mod transfer;

pub(crate) use ops::shared::attr_unary::unary_attr_kernels_with;
pub(crate) use ops::shared::drivers::macros::elementwise_kernels;
pub(crate) use ops::shared::row_walk::reduction_isa_kernels;
pub(crate) use ops::shared::unary::macros::unary_math;

pub use dtype::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, Dtype, Element, F16,
    F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE,
    TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};
pub use error::{ErrorKind, TensorError};
pub use gradtrack::{
    BackwardOptions, GradGuard, GradientOptions, enable_grad, is_grad_enabled, no_grad,
    set_grad_enabled,
};
pub use ops::{
    AttentionOptions, CastMode, CastOptions, ConvOptions, ConvPadding, CrossEntropyOptions,
    Distribution, GeluApproximation, GeneratorState, IndexSpec, IntegerRange, LossReduction,
    NormOptions, ReduceOptions, Scatter, Unfold, VarOptions,
};
pub use runtime::{BuiltinCpuProvider, DeviceInstance, Runtime, RuntimeBuilder, default_runtime};
pub use tensor::{
    AxisOptions, HostRead, SliceRange, Tensor, TensorBuilder, TensorIteratorExt, Transfer,
};

#[doc(hidden)]
pub use ops::shared::canonical::{canonical_sum_depth, canonical_sum_depth_f64, contraction_depth};
