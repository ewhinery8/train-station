//! Unary kernels whose attributes are not `()`.

#![allow(clippy::too_many_arguments)]

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE};
use crate::error::TensorError;
use crate::kernel::{Kernel, KernelCall, KernelOutcome};
use crate::operation::OperationIdentity;
use crate::ops::shared::bodies::UnaryBody;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::drivers::run::{run_unary_body, run_unary_body_of};
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;

/// Register scalar and three ISA kernels for one unary attribute operation (the F32 band).
pub(crate) fn register_unary_attr<A, Ks, Ksse, Kavx2, Kavx512>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    names: UnaryAttrNames,
    kernels: (Ks, Ksse, Kavx2, Kavx512),
) -> Result<(), TensorError>
where
    A: Clone + Send + Sync + 'static,
    Ks: Kernel<Attributes = A>,
    Ksse: Kernel<Attributes = A>,
    Kavx2: Kernel<Attributes = A>,
    Kavx512: Kernel<Attributes = A>,
{
    register_unary_attr_in(builder, operation, names, PrioritySlot::F32, kernels)
}

/// [`register_unary_attr`] in the priority band `slot` (`F64` for the 8-byte kernels, so no two
/// bands of one operation share a priority).
pub(crate) fn register_unary_attr_in<A, Ks, Ksse, Kavx2, Kavx512>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    names: UnaryAttrNames,
    slot: PrioritySlot,
    kernels: (Ks, Ksse, Kavx2, Kavx512),
) -> Result<(), TensorError>
where
    A: Clone + Send + Sync + 'static,
    Ks: Kernel<Attributes = A>,
    Ksse: Kernel<Attributes = A>,
    Kavx2: Kernel<Attributes = A>,
    Kavx512: Kernel<Attributes = A>,
{
    let (scalar, sse, avx2, avx512) = kernels;
    register_cpu_kernel(
        builder,
        operation,
        (names.scalar, names.version),
        (None, slot),
        scalar,
    )?;
    register_cpu_kernel(
        builder,
        operation,
        (names.avx512, names.version),
        (Some(Isa::Avx512), slot),
        avx512,
    )?;
    register_cpu_kernel(
        builder,
        operation,
        (names.avx2, names.version),
        (Some(Isa::Avx2), slot),
        avx2,
    )?;
    register_cpu_kernel(
        builder,
        operation,
        (names.sse, names.version),
        (Some(Isa::Sse), slot),
        sse,
    )
}

pub(crate) struct UnaryAttrNames {
    pub scalar: &'static str,
    pub sse: &'static str,
    pub avx2: &'static str,
    pub avx512: &'static str,
    pub version: &'static str,
}

/// Four unary attribute kernels over the element types `$supports` accepts
/// (`predicate::supports_unary_half`: F32, F16 and BF16; `supports_unary_f64`: F64).
macro_rules! unary_attr_kernels_with {
    ($attr:ty, $run:path, $supports:path, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
        $crate::unary_attr_kernels_with!(
            $attr,
            $run,
            $supports,
            $scalar,
            $sse,
            $avx2,
            $avx512,
            $crate::ops::shared::cpu::unary_configs
        );
    };
    ($attr:ty, $run:path, $supports:path, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident, $configurations:path) => {
        #[doc = concat!("`", stringify!($scalar), "`: the portable scalar CPU lane of the unary attribute kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $scalar;
        #[doc = concat!("`", stringify!($sse), "`: the SSE CPU lane of the unary attribute kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $sse;
        #[doc = concat!("`", stringify!($avx2), "`: the AVX2 CPU lane of the unary attribute kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $avx2;
        #[doc = concat!("`", stringify!($avx512), "`: the AVX-512 CPU lane of the unary attribute kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $avx512;
        macro_rules! __attr_one {
            ($ty:ty, $isa:expr) => {
                // SAFETY: unary layout is gated in supports; the output lease is exclusive.
                unsafe impl $crate::kernel::Kernel for $ty {
                    type Attributes = $attr;
                    fn supports(
                        &self,
                        _attributes: &$attr,
                        signature: $crate::kernel::KernelSignature<'_>,
                    ) -> bool {
                        let ok = $supports(signature);
                        match $isa {
                            Some(isa) => isa.host_available() && ok,
                            None => ok,
                        }
                    }

                    fn configurations(
                        &self,
                        _attributes: &$attr,
                        query: $crate::kernel::ConfigurationQuery<'_>,
                    ) -> $crate::kernel::ConfigurationSet {
                        let lane = $crate::ops::shared::drivers::run::isa_lane($isa);
                        $configurations(query, lane)
                    }

                    fn run(
                        &self,
                        attributes: &$attr,
                        mut call: $crate::kernel::KernelCall<'_>,
                    ) -> Result<$crate::kernel::KernelOutcome, $crate::error::TensorError> {
                        $run(attributes, $isa, &mut call)
                    }
                }
            };
        }
        __attr_one!($scalar, Option::<$crate::ops::shared::simd::Isa>::None);
        __attr_one!($sse, Some($crate::ops::shared::simd::Isa::Sse));
        __attr_one!($avx2, Some($crate::ops::shared::simd::Isa::Avx2));
        __attr_one!($avx512, Some($crate::ops::shared::simd::Isa::Avx512));
    };
}

pub(crate) use unary_attr_kernels_with;

/// Runs a unary body over F32, F16 or BF16 elements, by the dtype of the input: `single` for F32
/// and `half` for F16 and BF16 (the same body unless the F32 contract differs). Both bodies run
/// on F32 lanes; a half element is widened and rounds once on store.
pub(crate) fn run_unary_float<B: UnaryBody, H: UnaryBody>(
    (single, half): (B, H),
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let identity = call.inputs()[0].spec().dtype;

    if identity == F16_DTYPE.identity() {
        run_unary_body_of::<H, F16>(half, isa, call)
    } else if identity == BF16_DTYPE.identity() {
        run_unary_body_of::<H, Bf16>(half, isa, call)
    } else {
        run_unary_body(single, isa, call)
    }
}
