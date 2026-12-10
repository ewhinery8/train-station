#![doc = include_str!("../README.md")]

//! High-performance, PyTorch-inspired, zero-dependency Rust Tensor library.
//!
//! [`Tensor`], [`Runtime`], and [`GradGuard`] are `!Send + !Sync` and cannot cross threads.
//! [`ExecutionGrant`] and [`TeamGrant`] are `!Send + !Sync` so publication cannot be shared.
//!
//! Concrete kernel implementations live in [`kernels`]. The planning extension types
//! [`Plan`], [`Region`], [`Lowering`] and [`Generator`] and the details exposed by
//! [`Explanation`] are preview in 0.4 and may change as step-level planning evolves.
//! [`Fusion`], [`FusionBuilder`] and [`Executable::explain`] remain supported.
//!
//! The optional `validation` feature exposes hidden controls for the unpublished
//! harness. Those controls are unstable and outside the semver contract.

#![warn(missing_docs)]
#![cfg_attr(
    feature = "io",
    doc = r#"
# Persistence

The `io` feature saves tensor data, without restoring graphs or device placement.
Use explicit limits for both writing and loading untrusted files:

```no_run
use train_station::{BuiltinCpuProvider, Runtime, Tensor};
use train_station::io::{
    JsonOptions, Limits, LimitsSpec, LoadContext, TensorIo, WriteOptions,
};

let runtime = Runtime::builder().install(BuiltinCpuProvider)?.build()?;
let tensor = runtime.enter(|| Tensor::from_slice(&[1.0_f32, 2.0, 3.0]))?;
let limits = Limits::try_new(LimitsSpec {
    encoded_bytes: 1 << 20,
    tensor_bytes: 64 << 10,
    selected_bytes: 64 << 10,
    ..LimitsSpec::default()
})?;
let options = JsonOptions::default().with_write_options(WriteOptions::new(limits));
tensor.save_json("tensor.json", &options)?;

let context = LoadContext::new(&runtime).with_limits(limits);
let loaded = Tensor::load_json("tensor.json", &context)?;
assert_eq!(loaded.to_vec::<f32>()?, vec![1.0, 2.0, 3.0]);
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
    Abs, Acos, Acosh, Add, Addcdiv, AddcdivScalar, Addcmul, AddcmulScalar, All, Any, Arange,
    ArgMax, ArgMin, Asin, Asinh, Atan, Atan2, Atanh, AttentionOptions, AxisKeep, BitwiseAnd,
    BitwiseNot, BitwiseOr, BitwiseXor, Blocks, Bmm, CastF32ToF64, CastF64ToF32, CastMode,
    CastOptions, Clamp, ClampBounds, ClampScalar, Conv, ConvOptions, ConvPadding, Cos, Cosh,
    CrossEntropyOptions, CumProd, CumSum, Discovery, Distribution, Div, DivFloor, DivTrunc, Eq,
    Erf, Erfc, Exp, Exp2, Expm1, Fill, FillScalar, Fmod, Ge, Gelu, GeluApproximation,
    GeneratorState, Gt, InProjection, IndexSpec, IntegerRange, IsFinite, IsInf, IsNan,
    KeyValueCache, Le, LeakyRelu, Lerp, LerpScalar, LerpWeight, Linear, Log, Log1p, Log2, Log10,
    LogAddExp, LogSoftmax, LogSumExp, LogicalAnd, LogicalNot, LogicalOr, LossReduction, Lt,
    MaskedFill, MaskedFillValue, MaskedScatter, Matmul, Max, Maximum, Mean, Min, Minimum, Mul,
    MultiHeadAttention, Ne, Neg, Norm, NormOptions, Pow, PowScalar, Product, Projection,
    Reciprocal, ReduceOptions, Relu, Remainder, Rsqrt, Scatter, ShiftLeft, ShiftRight, Sigmoid,
    Sign, Silu, Sin, Sinh, Softmax, Sqrt, Square, Std, Sub, Sum, SumDims, Tan, Tanh, Unfold, Var,
    VarOptions, WhereCond,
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
