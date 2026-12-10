//! `cast`: [`Tensor::cast`], [`Tensor::cast_with`] and the operations behind them.
//!
//! F32 and F64 convert through two directional operations: widening is exact, narrowing rounds
//! to nearest even with overflow to infinity and a NaN that keeps its sign and the top of its
//! payload. Each direction is its own zero-attribute operation, so the VJP knows the source
//! dtype without saving anything: the cotangent goes through the opposite cast. Every other
//! pair of built-in dtypes goes through [`kernels::numeric::NumericCast`], which retains edges only between real floating dtypes.

use crate::dtype::{Dtype, DtypeIdentity, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::Layout;
use crate::operation::{
    CastOperation, DtypeDomain, FailureBehavior, InferredOutputs, Operation, OperationIdentity,
    OperationKey, TensorSpec,
};
use crate::ops::shared::drivers::run::{ElementwiseNames, PrioritySlot, register_elementwise};
use crate::ops::shared::predicate::{F32_DTYPES, unit_attrs};
use crate::ops::shared::unary::owner::register_unary_operation;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

mod convert;
mod kernels;
mod mode;
#[cfg(test)]
mod tests;

pub use kernels::cpu::CastCpuKernel;
pub use mode::{CastMode, CastOptions};

const F64_ONLY: &[DtypeIdentity] = &[DtypeIdentity {
    name: "f64",
    version: "1.0.0",
}];

/// Declares one directional cast operation, its VJP and its registration.
macro_rules! cast_operation {
    (
        $op:ident, $opposite:ident, $identity:ident, $install:ident,
        ($name:literal, $kernel_prefix:literal, $widen:literal),
        ($source:ident, $target:ident, $domain:ident)
    ) => {
        #[doc = concat!("The `", $name, "` operation: converts elementwise into a fresh packed tensor.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $op;

        const $identity: OperationIdentity = OperationIdentity {
            name: $name,
            version: "1.0.0",
        };

        impl Operation for $op {
            const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
            type Attributes = ();
            type Output = Tensor;

            #[inline]
            fn attributes(&self) -> &Self::Attributes {
                unit_attrs()
            }

            fn infer(
                _attributes: &Self::Attributes,
                inputs: &[TensorSpec<&Layout>],
            ) -> Result<InferredOutputs, TensorError> {
                let [input] = inputs else {
                    return Err(TensorError::new(
                        ErrorKind::Shape,
                        concat!($name, " requires one input"),
                    ));
                };
                if input.dtype != $source.identity() {
                    return Err(TensorError::new(
                        ErrorKind::Dtype,
                        concat!($name, " requires its source dtype"),
                    ));
                }
                if input.device != CPU_DEVICE {
                    return Err(TensorError::new(
                        ErrorKind::Device,
                        concat!($name, " requires cpu"),
                    ));
                }
                let layout = Layout::from_shape(input.shape(), $target.element_stride())?;
                Ok(InferredOutputs::one(TensorSpec::new(
                    $target.identity(),
                    layout,
                    CPU_DEVICE,
                )))
            }

            fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
                Some(OperationKey::new([]))
            }
        }

        impl CastOperation for $op {}

        impl Differentiation for $op {
            const SAVE: SaveRequirements =
                SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
            const EDGES: SaveSet = SaveSet::all(1);
            const HIGHER_ORDER: bool = true;
            fn vjp_graph(
                attributes: &Self::Attributes,
                request: crate::HigherOrderVjp<'_>
            ) -> Result<Vec<crate::InputGradient>, TensorError> {
                crate::gradtrack::higher::linear_formula::<Self>(attributes, request)
            }

            /// The cotangent returns to the source dtype through the opposite cast.
            fn vjp(
                _attributes: &Self::Attributes,
                _saved: &[SavedValue],
                cotangents: &[Tensor],
            ) -> Result<Vec<Tensor>, TensorError> {
                let cotangent = cotangents.first().ok_or_else(|| {
                    TensorError::new(ErrorKind::Gradient, concat!($name, " cotangent is missing"))
                })?;
                Ok(vec![cotangent.apply($opposite)?])
            }
        }

        fn $install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
            register_unary_operation::<$op>(builder, $identity, DtypeDomain::OneOf($domain))?;
            register_elementwise(
                builder,
                $identity,
                ElementwiseNames {
                    scalar: concat!($kernel_prefix, "_cpu_scalar"),
                    sse: concat!($kernel_prefix, "_cpu_sse"),
                    avx2: concat!($kernel_prefix, "_cpu_avx2"),
                    avx512: concat!($kernel_prefix, "_cpu_avx512"),
                    version: "1.0.0",
                    slot: PrioritySlot::F32,
                },
                (
                    CastCpuKernel::<$widen, 0>,
                    CastCpuKernel::<$widen, 1>,
                    CastCpuKernel::<$widen, 2>,
                    CastCpuKernel::<$widen, 3>,
                ),
            )?;
            builder.register_differentiation::<$op>()?;
            builder.register_cast::<$op>($source.identity(), $target.identity())
        }
    };
}

cast_operation!(
    CastF32ToF64,
    CastF64ToF32,
    CAST_F32_TO_F64,
    install_widen,
    ("cast_f32_to_f64", "cast_f32_to_f64", true),
    (F32_DTYPE, F64_DTYPE, F32_DTYPES)
);
cast_operation!(
    CastF64ToF32,
    CastF32ToF64,
    CAST_F64_TO_F32,
    install_narrow,
    ("cast_f64_to_f32", "cast_f64_to_f32", false),
    (F64_DTYPE, F32_DTYPE, F64_ONLY)
);

pub(crate) fn install_cast(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_widen(builder)?;
    install_narrow(builder)?;
    kernels::numeric::install_numeric_cast(builder)?;

    builder.register_promotion(
        (F32_DTYPE.identity(), F64_DTYPE.identity()),
        F64_DTYPE.identity(),
    )
}

impl Tensor {
    /// Converts every element to `dtype`; [`CastMode::Exact`], so a value the target cannot
    /// hold is an error. See [`Self::cast_with`].
    ///
    /// # Errors
    ///
    /// As [`Self::cast_with`].
    pub fn cast(&self, dtype: &Dtype) -> Result<Self, TensorError> {
        self.cast_with(dtype, CastOptions::default())
    }

    /// Converts every element to `dtype` under `options.mode`.
    ///
    /// F32 to F64 is exact; F64 to F32 rounds to nearest even, overflows to infinity and keeps
    /// the sign and top payload bits of a NaN. Every other pair among the seventeen built-in
    /// dtypes follows [`CastMode`]. Complex components round independently; real to complex
    /// supplies imaginary `+0`. An explicit complex to real/integer cast discards the imaginary
    /// component, and a cast to Bool tests both components for zero. An integer converts to a
    /// float to nearest even (only `u128` can overflow, to infinity) and Bool reads as 0 or 1. A
    /// float is checked against the integer's range as exact powers of two, never against
    /// `MAX as float`, so `2147483648.0` is out of range for I32 in every mode but
    /// [`CastMode::Saturate`].
    ///
    /// The result is a fresh contiguous tensor. A float result carries the gradient edge of an
    /// real/complex conversion (the cotangent casts back, projecting onto the real component
    /// for a real source); an integer or Bool result is not
    /// differentiable and records no edge. The same dtype returns this handle, tracking and
    /// storage unchanged; a descriptor that reuses the tensor's identity with another
    /// representation is a dtype error. A failing [`CastMode::Exact`] or [`CastMode::Truncate`] conversion is
    /// reported when the result is evaluated, naming the lowest logical index it rejects for
    /// every worker count, and publishes nothing.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if `dtype` is not installed in this tensor's runtime (or conflicts
    /// with this tensor's own identity) or no cast is installed between the two dtypes (a downstream dtype needs its own registered cast).
    /// [`ErrorKind::Execution`], when the result is evaluated, for a value the mode rejects.
    pub fn cast_with(&self, dtype: &Dtype, options: CastOptions) -> Result<Self, TensorError> {
        if dtype.identity() == self.dtype().identity() {
            // One identity names one representation, as for the catalog lookup below.
            if dtype != self.dtype() {
                return Err(TensorError::new(
                    ErrorKind::Dtype,
                    "dtype representation conflicts with the tensor's own dtype",
                ));
            }
            return self.clone().finish_immediate();
        }

        let runtime = self.value().runtime();
        let Some(target) = runtime
            .catalog()
            .lookup_dtype(dtype.identity())
            .filter(|&id| runtime.dtype(id) == Some(dtype))
        else {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "dtype representation is not installed in the runtime catalog",
            ));
        };

        runtime.catalog().cast_tensor(self, (target, options.mode))
    }
}

/// Total conversion body for two distinct kinds selected by built-in promotion.
/// Same-kind pieces bypass conversion and preserve their encoded bits.
pub(crate) fn promotion_block(
    source: crate::dtype::NumericKind,
    target: crate::dtype::NumericKind,
) -> unsafe fn(*const u8, *mut u8, usize) -> bool {
    use crate::dtype::NumericKind::{F32, F64};

    match (source, target) {
        (F32, F64) => widen_promotion,
        (F64, F32) => narrow_promotion,
        _ => {
            kernels::table::entry(
                source,
                mode::CastPlan {
                    target,
                    mode: CastMode::Truncate,
                },
            )
            .expect("distinct promoted kinds have a conversion")
            .block
        }
    }
}

/// # Safety
/// Source and destination cover `count` initialized F32 and exclusive F64 elements.
unsafe fn widen_promotion(source: *const u8, destination: *mut u8, count: usize) -> bool {
    // SAFETY: forwarded from the caller; the scalar body admits unaligned elements.
    unsafe { convert::widen_scalar(source.cast(), destination.cast(), (0, count)) };
    false
}

/// # Safety
/// Source and destination cover `count` initialized F64 and exclusive F32 elements.
unsafe fn narrow_promotion(source: *const u8, destination: *mut u8, count: usize) -> bool {
    // SAFETY: forwarded from the caller, including views whose elements may be unaligned.
    unsafe { convert::narrow_scalar(source.cast(), destination.cast(), (0, count)) };
    false
}
