// This module imports `LaneOps` only: the F32 registers implement it through the blanket
// impl, and `Lanes` is named by path where the body trait asks for it.
use crate::ops::shared::bodies::{BinaryBody, RepairedBinaryBody};
use crate::ops::shared::lane_ops::{LaneOps, canonical_nan};

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
};
use crate::ops::add::ADD;
use crate::ops::shared::drivers::run::{
    ElementwiseNames, PrioritySlot, isa_lane, register_elementwise, run_binary_body,
};
use crate::ops::shared::predicate::supports_binary_f32;
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;

mod transpose;

/// `left + right`, one IEEE rounding; the first NaN input in logical order wins.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct AddBody;

impl BinaryBody for AddBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: crate::ops::shared::lanes::Lanes>(self, left: L, right: L) -> L {
        Self::shared(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, left: L, right: L) -> L {
        Self::shared(left, right)
    }
}

impl RepairedBinaryBody for AddBody {
    #[inline(always)]
    fn raw<L: LaneOps>(left: L, right: L) -> L {
        left.add(right)
    }
}

impl AddBody {
    /// The formula for both element types: one add, then the NaN repair when any lane is NaN.
    #[inline(always)]
    fn shared<L: LaneOps>(left: L, right: L) -> L {
        canonical_nan((left, right), Self::raw(left, right))
    }
}

macro_rules! add_kernel {
    ($name:ident, $isa:expr, $lane:literal) => {
        #[doc = concat!("Canonical CPU `add` kernel for F32 and half tensors on the ", $lane, " lane.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;
        // SAFETY: validated F32 layouts and exclusive packed outputs; ISA is host gated.
        unsafe impl Kernel for $name {
            type Attributes = ();
            const TILE: Option<crate::kernel::TileImplementation<()>> =
                Some(crate::kernel::TileImplementation {
                    supports: |_, signature| {
                        crate::ops::shared::fusion_tiles::supports(signature, 2)
                    },
                    run: |_, call| crate::ops::shared::fusion_tiles::binary(AddBody, call),
                    pair: None,
                });
            fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
                (supports_binary_f32(signature)
                    || crate::ops::shared::predicate::supports_binary::<crate::dtype::F16>(
                        signature,
                    )
                    || crate::ops::shared::predicate::supports_binary::<crate::dtype::Bf16>(
                        signature,
                    ))
                    && Isa::optional_available($isa)
            }

            fn configurations(
                &self,
                _attributes: &(),
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                transpose::configurations(query, isa_lane($isa))
            }

            fn run(
                &self,
                _attributes: &(),
                mut call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                if call.inputs()[0].spec().dtype == crate::dtype::F16_DTYPE.identity() {
                    return crate::ops::shared::drivers::run::run_binary_body_of::<
                        _,
                        crate::dtype::F16,
                    >(AddBody, $isa, &mut call);
                }
                if call.inputs()[0].spec().dtype == crate::dtype::BF16_DTYPE.identity() {
                    return crate::ops::shared::drivers::run::run_binary_body_of::<
                        _,
                        crate::dtype::Bf16,
                    >(AddBody, $isa, &mut call);
                }

                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if crate::ops::shared::packed_nan::run::<_, f32>(AddBody, $isa, &mut call)? {
                    return Ok(KernelOutcome::Ready);
                }

                if transpose::run(&mut call) {
                    Ok(KernelOutcome::Ready)
                } else {
                    run_binary_body(AddBody, $isa, &mut call)
                }
            }
        }
    };
}

add_kernel!(AddCpuScalarKernel, Option::<Isa>::None, "scalar");
add_kernel!(AddCpuSseKernel, Some(Isa::Sse), "SSE");
add_kernel!(AddCpuAvx2Kernel, Some(Isa::Avx2), "AVX2");
add_kernel!(AddCpuAvx512Kernel, Some(Isa::Avx512), "AVX-512");

pub(in crate::ops::add) fn install_kernels(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_elementwise(
        builder,
        ADD,
        ElementwiseNames {
            scalar: "add_cpu_scalar",
            sse: "add_cpu_sse",
            avx2: "add_cpu_avx2",
            avx512: "add_cpu_avx512",
            version: "1.0.0",
            slot: PrioritySlot::F32,
        },
        (
            AddCpuScalarKernel,
            AddCpuSseKernel,
            AddCpuAvx2Kernel,
            AddCpuAvx512Kernel,
        ),
    )
}
