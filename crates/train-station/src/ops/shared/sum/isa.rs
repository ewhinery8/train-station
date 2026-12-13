//! The row and leading sum kernels compiled for each instruction set, and the table a
//! reduction selects once per call.

use crate::ops::shared::canonical::LeafKind;
use crate::ops::shared::lanes::fold::TreeElement;
use crate::ops::shared::sum::leading::{Dest, LeadingScratch, Runs, Slab};
use crate::ops::shared::sum::rows::RowSpan;

/// The sum kernels of one element type on one register type.
///
/// Every entry keeps the contract of the function it compiles; the instruction set is one
/// this host runs, because [`Reduced::kernels`] is the only way to a table.
#[derive(Clone, Copy)]
pub(crate) struct SumKernels<E> {
    /// [`reduce_rows`](crate::ops::shared::sum::rows::reduce_rows).
    pub rows: unsafe fn(&RowSpan<E>, *mut E, bool),
    /// [`reduce_leading`](crate::ops::shared::sum::leading::reduce_leading).
    pub leading: unsafe fn(&Slab<E>, Dest<E>, &mut LeadingScratch<E>),
    /// [`combine_runs`](crate::ops::shared::sum::leading::combine_runs).
    pub combine: unsafe fn(&Runs<E>, Dest<E>, &mut LeadingScratch<E>),
    /// [`scale`](crate::ops::shared::sum::rows::scale).
    pub scale: unsafe fn(*mut E, usize, usize),
}

/// An element type with the kernels above.
pub(crate) trait Reduced: TreeElement {
    /// The kernels of `kind` when this host runs it, the scalar kernels otherwise.
    fn kernels(kind: LeafKind) -> SumKernels<Self>;
}

/// `kind` when this host runs it, the scalar kind otherwise.
fn supported(kind: LeafKind) -> LeafKind {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let host = crate::ops::shared::simd::CpuFeatures::detect();
        let present = match kind {
            LeafKind::Scalar => true,
            LeafKind::Sse => host.sse2(),
            LeafKind::Avx2 => host.avx2(),
            LeafKind::Avx512 => host.avx512f(),
        };
        if present {
            return kind;
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = kind;

    LeafKind::Scalar
}

macro_rules! isa_kernels {
    ($name:ident, $elem:ty, $lanes:ty, $registers:literal $(, $feature:literal)?) => {
        /// The kernels for one element type on one register type.
        mod $name {
            use crate::ops::shared::sum::isa::SumKernels;
            use crate::ops::shared::sum::leading::{Dest, LeadingScratch, Runs, Slab, combine_runs, reduce_leading};
            use crate::ops::shared::sum::rows::{RowSpan, reduce_rows, scale as scale_rows};

            /// # Safety
            /// The host supports the target feature; see [`reduce_rows`].
            $(#[target_feature(enable = $feature)])?
            unsafe fn rows(span: &RowSpan<$elem>, out: *mut $elem, mean: bool) {
                // SAFETY: forwarded contract.
                unsafe { reduce_rows::<$lanes, $registers>(span, out, mean) }
            }

            /// # Safety
            /// The host supports the target feature; see [`reduce_leading`].
            $(#[target_feature(enable = $feature)])?
            unsafe fn leading(
                slab: &Slab<$elem>,
                dest: Dest<$elem>,
                scratch: &mut LeadingScratch<$elem>,
            ) {
                // SAFETY: forwarded contract.
                unsafe { reduce_leading::<$lanes, $registers>(slab, dest, scratch) }
            }

            /// # Safety
            /// The host supports the target feature; see [`combine_runs`].
            $(#[target_feature(enable = $feature)])?
            unsafe fn combine(
                runs: &Runs<$elem>,
                dest: Dest<$elem>,
                scratch: &mut LeadingScratch<$elem>,
            ) {
                // SAFETY: forwarded contract.
                unsafe { combine_runs::<$lanes>(runs, dest, scratch) }
            }

            /// # Safety
            /// The host supports the target feature; see [`scale_rows`].
            $(#[target_feature(enable = $feature)])?
            unsafe fn scale(out: *mut $elem, rows: usize, count: usize) {
                // SAFETY: forwarded contract.
                unsafe { scale_rows::<$lanes>(out, rows, count) }
            }

            pub(super) const KERNELS: SumKernels<$elem> = SumKernels {
                rows,
                leading,
                combine,
                scale,
            };
        }
    };
}

isa_kernels!(f32_scalar, f32, crate::ops::shared::lanes::F32x1, 64);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
isa_kernels!(f32_sse, f32, crate::ops::shared::lanes::F32x4, 16, "sse2");
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
isa_kernels!(f32_avx2, f32, crate::ops::shared::lanes::F32x8, 8, "avx2");
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
isa_kernels!(
    f32_avx512,
    f32,
    crate::ops::shared::lanes::F32x16,
    4,
    "avx512f"
);
isa_kernels!(f64_scalar, f64, crate::ops::shared::lanes::F64x1, 32);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
isa_kernels!(f64_sse, f64, crate::ops::shared::lanes::F64x2, 16, "sse2");
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
isa_kernels!(f64_avx2, f64, crate::ops::shared::lanes::F64x4, 8, "avx2");
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
isa_kernels!(
    f64_avx512,
    f64,
    crate::ops::shared::lanes::F64x8,
    4,
    "avx512f"
);

macro_rules! reduced {
    ($elem:ty, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
        impl Reduced for $elem {
            fn kernels(kind: LeafKind) -> SumKernels<Self> {
                let kind = supported(kind);
                #[cfg(test)]
                crate::ops::shared::canonical::note_executed_leaf(kind);

                match kind {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    LeafKind::Sse => $sse::KERNELS,
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    LeafKind::Avx2 => $avx2::KERNELS,
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    LeafKind::Avx512 => $avx512::KERNELS,
                    _ => $scalar::KERNELS,
                }
            }
        }
    };
}

reduced!(f32, f32_scalar, f32_sse, f32_avx2, f32_avx512);
reduced!(f64, f64_scalar, f64_sse, f64_avx2, f64_avx512);
