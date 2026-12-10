// Both lane traits are imported: `apply` names `Lanes`, the shared formulas are `LaneOps` generics,
// and no function calls a lane method on a `Lanes`-bounded value.
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::simd::Isa;

use crate::ops::div::DIV;

/// `left / right`, one IEEE rounding. A zero divisor gives `+-inf` (or NaN for `0 / 0`), as in PyTorch.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct DivBody;

impl BinaryBody for DivBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        divide(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, left: L, right: L) -> L {
        divide(left, right)
    }

    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, left: L, right: L) -> L {
        #[cfg(test)]
        crate::ops::div::tests::packed_tests::note_body(L::WIDTH);
        divide(left, right)
    }
}

#[inline(always)]
fn divide<L: LaneOps>(left: L, right: L) -> L {
    left.div(right)
}

// Keep the shared half driver's schedules. Only Div adds packed half schedules that need an
// explicit configuration.
macro_rules! div_kernel {
    ($kernel:ident, $isa:expr) => {
        /// CPU true division over F32, F16 and BF16 storage.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $kernel;

        // SAFETY: shared admission validates the dtype/layout and host ISA; outputs are fresh.
        unsafe impl crate::kernel::Kernel for $kernel {
            type Attributes = ();
            const TILE: Option<crate::kernel::TileImplementation<()>> =
                crate::elementwise_kernels!(@tile binary_half, DivBody);

            fn supports(&self, _: &(), signature: crate::kernel::KernelSignature<'_>) -> bool {
                Isa::optional_available($isa)
                    && crate::elementwise_kernels!(@supports binary_half, signature, $isa)
            }

            fn configurations(
                &self,
                _: &(),
                query: crate::kernel::ConfigurationQuery<'_>,
            ) -> crate::kernel::ConfigurationSet {
                super::packed::configurations(query, $isa)
            }

            fn run(
                &self,
                _: &(),
                mut call: crate::kernel::KernelCall<'_>,
            ) -> Result<crate::kernel::KernelOutcome, crate::error::TensorError> {
                if super::packed::is_selected(&call) {
                    return super::packed::run($isa, &mut call);
                }
                crate::elementwise_kernels!(@run binary_half, DivBody, $isa, call)
            }
        }
    };
}

div_kernel!(DivCpuScalarKernel, None);
div_kernel!(DivCpuSseKernel, Some(Isa::Sse));
div_kernel!(DivCpuAvx2Kernel, Some(Isa::Avx2));
div_kernel!(DivCpuAvx512Kernel, Some(Isa::Avx512));

pub(in crate::ops::div) fn install_kernels(
    builder: &mut crate::runtime::RuntimeBuilder,
) -> Result<(), crate::error::TensorError> {
    use crate::ops::shared::drivers::run::{ElementwiseNames, PrioritySlot, register_elementwise};

    register_elementwise(
        builder,
        DIV,
        ElementwiseNames {
            scalar: "div_cpu_scalar",
            sse: "div_cpu_sse",
            avx2: "div_cpu_avx2",
            avx512: "div_cpu_avx512",
            version: "1.0.0",
            slot: PrioritySlot::F32,
        },
        (
            DivCpuScalarKernel,
            DivCpuSseKernel,
            DivCpuAvx2Kernel,
            DivCpuAvx512Kernel,
        ),
    )
}
