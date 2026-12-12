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
//! # Features
//!
//! | Feature | Default | Adds |
//! |---|---|---|
//! | `parallel` | yes | Library-owned CPU helper threads |
//! | `io` | no | [`io`]: JSON and safetensors-compatible binary persistence |
//! | `cuda` | no | [`cuda`]: GPU providers; the driver loads at run time |
//!
//! Features never change a result. The `validation` feature exposes hidden controls for the
//! project's unpublished harness; they are unstable and outside the semver contract.
//!
//! # Stability
//!
//! Concrete kernel implementations are in [`kernels`]. The planning extension types [`Plan`],
//! [`Region`], [`Lowering`] and [`Generator`] and the details exposed by [`Explanation`] are a
//! preview and may change in a 0.x release; [`Fusion`], [`FusionBuilder`] and
//! [`Executable::explain`] are stable.

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/logo.png",
    html_favicon_url = "https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/logo.png"
)]
#![warn(missing_docs)]
#![cfg_attr(
    feature = "io",
    doc = r#"
# Persistence

The `io` feature saves tensor data, without restoring graphs or device placement. One call
saves or loads with the defaults, which are safe for files from anywhere:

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
mod dtype;
mod error;
mod execution;
mod gradtrack;
#[cfg(feature = "io")]
#[cfg_attr(docsrs, doc(cfg(feature = "io")))]
pub mod io;
mod kernel;
pub mod kernels;
mod layout;
mod memory;
pub mod operation;
mod ops;
mod plan;
mod runtime;
mod tensor;
#[cfg(test)]
mod tests;
mod transfer;

pub(crate) use ops::shared::attr_unary::unary_attr_kernels_with;
pub(crate) use ops::shared::drivers::macros::elementwise_kernels;
pub(crate) use ops::shared::row_walk::reduction_isa_kernels;
pub(crate) use ops::shared::unary::macros::unary_math;

pub use dtype::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, CatalogDtypeId,
    CatalogToken, Dtype, DtypeCaps, DtypeIdentity, DtypeSpec, Element, F16, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, TensorOptions, U8_DTYPE,
    U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};
pub use error::{ErrorKind, TensorError};
pub use gradtrack::{
    BackwardOptions, Differentiation, GradGuard, GradientBatch, GradientMerge, GradientOptions,
    GradientWork, HigherOrderVjp, InputGradient, RequestedDifferentiation, RequestedInputs,
    RequestedOrdinals, RequestedVjp, SaveKind, SaveRequirements, SaveSet, SavedOrigin,
    SavedOriginKind, SavedValue, enable_grad, is_grad_enabled, no_grad, set_grad_enabled,
};
pub use kernel::{
    CandidateAdmission, ConfigurationIdentity, ConfigurationMode, ConfigurationParameters,
    ConfigurationParts, ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY,
    DispatchMode, FallbackReason, IsaLane, Kernel, KernelCall, KernelConfiguration,
    KernelDescriptor, KernelDomain, KernelFeature, KernelIdentity, KernelInput, KernelOutcome,
    KernelOutput, KernelSignature, KernelSpec, MAX_CANDIDATES, MAX_PROPOSALS, MatmulBlocking,
    PackingChoice, PartitionMode, ResourceRequirements, SelectedPath, SelectionKind, TailStrategy,
    TileCall, TileFailure, TileImplementation, TilePairImplementation, Traversal, WorkFacts,
};
pub use layout::{Layout, SliceRange};
pub use memory::{
    AllocationPlacement, AllocationRequest, Block, DeviceFrame, HostAllocatorKind, MemoryPolicy,
    MemoryStats, NumaLocation, PackedCacheStats, Pool, PoolDiagnostics, RetentionMode,
};
pub use operation::{
    Arity, CastOperation, CatalogOpId, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior,
    FromTensors, FusionBarrier, InferredOutputs, Numerics, Operation, OperationDescriptor,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
pub use ops::{
    Abs, Acos, Acosh, Add, Addcdiv, AddcdivScalar, Addcmul, AddcmulScalar, All, Any, ArgMax,
    ArgMin, Asin, Asinh, Atan, Atan2, Atanh, AttentionOptions, AxisKeep, BitwiseAnd, BitwiseNot,
    BitwiseOr, BitwiseXor, Blocks, Bmm, CastF32ToF64, CastF64ToF32, CastMode, CastOptions, Clamp,
    ClampBounds, ClampScalar, Conv, ConvOptions, ConvPadding, Cos, Cosh, CrossEntropyOptions,
    CumProd, CumSum, Discovery, Distribution, Div, DivFloor, DivTrunc, Eq, Erf, Erfc, Exp, Exp2,
    Expm1, Fill, FillScalar, Fmod, Ge, Gelu, GeluApproximation, GeneratorState, Gt, InProjection,
    IndexSpec, IntegerRange, IsFinite, IsInf, IsNan, KeyValueCache, Le, LeakyRelu, Lerp,
    LerpScalar, LerpWeight, Linear, Log, Log1p, Log2, Log10, LogAddExp, LogSoftmax, LogSumExp,
    LogicalAnd, LogicalNot, LogicalOr, LossReduction, Lt, MaskedFill, MaskedFillValue,
    MaskedScatter, Matmul, Max, Maximum, Mean, Min, Minimum, Mul, MultiHeadAttention, Ne, Neg,
    Norm, NormOptions, Pow, PowScalar, Product, Projection, Reciprocal, ReduceOptions, Relu,
    Remainder, Rsqrt, Scatter, ShiftLeft, ShiftRight, Sigmoid, Sign, Silu, Sin, Sinh, Softmax,
    Sqrt, Square, Std, Sub, Sum, SumDims, Tan, Tanh, Unfold, Var, VarOptions, WhereCond,
};
pub use plan::{
    Applicability, Choice, CompileLimits, CompileOptions, CompileReport, DeclineReason, Declined,
    DependencyDeclaration, DeviceEntry, Dimension, Executable, Explanation, Fusion, FusionBuilder,
    FusionIdentity, FusionLimits, Generation, GenerationKind, GenerationRequest, Generator,
    GeneratorIdentity, GeneratorSpec, GradientSupport, IntoTensors, Lowering, LoweringIdentity,
    LoweringSpec, MissReason, NativeAddMulProvider, NativeEntry, NativeProbe, NativeTier, Operands,
    Plan, PlanCacheStats, Producer, Region, RegionNode, RegionSave, Slot, Specialization,
    SpecializationPolicy, VariantKind, VariantReport,
};
pub use runtime::{
    AdmissionPriority, AdmissionRequest, AffinityPolicy, AllocationHandle, BuiltinCpuProvider,
    CPU_DEVICE, CacheGroup, Catalog, CatalogDeviceId, CatalogRevision, ClassTopology, ClientId,
    Completion, CoreClass, CorePlacement, CpuDevice, CpuExecutionOptions, CpuExecutor, CpuFeatures,
    CpuPreparation, CpuQuota, CpuThreading, DeferralDiagnostics, DeferralGuard, DeferralPolicy,
    Device, DeviceIdentity, DeviceInstance, DeviceMemory, EventId, ExecutionGrant, FactProvenance,
    HardwareFingerprint, HardwareProfile, HardwareSnapshot, ImportOutcome, ImportReport,
    MAX_DIAGNOSTICS, MAX_TUNING_CANDIDATES, MAX_WORKER_CLASSES, MemoryDomain, MemoryKind, Payback,
    PinningSupport, PlacementClass, PlacementPreference, PreparationOutcome, PreparationReport,
    Provider, ProviderIdentity, QuarantineReason, ReleaseConfirmation, Rigor, Runtime,
    RuntimeBuilder, ScopedNumeric, StreamId, Submission, SubmissionResources, TeamGrant,
    TuningDecline, TuningDiagnostic, TuningMode, TuningPolicy, TuningStats, WorkerClasses,
    default_runtime,
};
pub use tensor::{
    AxisOptions, HostRead, LogicalElements, ScalarRhs, Tensor, TensorAxisIterator, TensorBuilder,
    TensorItem, TensorIterator, TensorIteratorExt,
};
pub use transfer::Transfer;

#[doc(hidden)]
pub use ops::shared::canonical::{canonical_sum_depth, canonical_sum_depth_f64, contraction_depth};

#[cfg(feature = "validation")]
pub use runtime::CpuidCacheFact;
