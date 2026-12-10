//! Integer SIMD eligibility and force-only elementwise candidates.
//!
//! Existing arithmetic/comparison eligibility retains its TS39 census and timing provenance
//! (`evidence/ts39-dtype-int-bool/m5` and `m6`). K3 adds unary and extrema candidates for an
//! AVX2/SSE2 instruction census; it does not claim a measured win or promote a new default.
//!
//! Design record (arithmetic): unary traffic is 2 * element_bytes per output; binary extrema
//! is 3 * element_bytes. The existing engine supplies broadcasts, strided fallback, disjoint
//! worker ranges and scalar tails without packing or another tensor-sized allocation. Integer
//! operations have zero floating-point work. Large packed calls are expected to be bandwidth
//! limited; tiny, strided and team-boundary calls are the disconfirming controls. The incumbent
//! portable bodies remain selected until B4's matched comparisons establish promotion.
//!
//! No kernel: 16-byte integers have no packed compare/arithmetic lane in SSE2/AVX2. Integer pow
//! has per-element exponentiation and no packed instruction; it retains the portable body.
//! AVX-512 integer unary/extrema is hardware-deferred, with no new AVX-512 body registered.
//! Native byte/word instructions need AVX-512BW and native 64-bit multiply needs AVX-512DQ;
//! the current feature envelope names only F. B4 owns promotion after the SSE2/AVX2 census.

use crate::ops::shared::int::engine::IntOp;

/// # Safety
/// SSE2 is available. Each argument contains two initialized 64-bit lanes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn greater_sse64(
    left: std::arch::x86_64::__m128i,
    right: std::arch::x86_64::__m128i,
    signed: bool,
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_cmpeq_epi32, _mm_cmpgt_epi32, _mm_or_si128, _mm_set1_epi32,
        _mm_shuffle_epi32, _mm_xor_si128,
    };

    // SAFETY: only baseline SSE2 operations are used; shuffles duplicate each lane's halves.
    unsafe {
        let sign = _mm_set1_epi32(i32::MIN);
        let high_bias = _mm_set1_epi32(if signed { 0 } else { i32::MIN });
        let left_high = _mm_shuffle_epi32::<0xf5>(left);
        let right_high = _mm_shuffle_epi32::<0xf5>(right);
        let high_greater = _mm_cmpgt_epi32(
            _mm_xor_si128(left_high, high_bias),
            _mm_xor_si128(right_high, high_bias),
        );
        let high_equal = _mm_cmpeq_epi32(left_high, right_high);
        let low_greater = _mm_cmpgt_epi32(
            _mm_xor_si128(_mm_shuffle_epi32::<0xa0>(left), sign),
            _mm_xor_si128(_mm_shuffle_epi32::<0xa0>(right), sign),
        );
        _mm_or_si128(high_greater, _mm_and_si128(high_equal, low_greater))
    }
}

/// First winning index of a nonempty ordered row, without conversion or sentinel arithmetic.
/// Also the fallback for short, strided and 128-bit integer extrema.
#[inline]
pub(crate) fn extreme_index<E: Copy + Ord>(values: &[E], minimum: bool) -> usize {
    let mut best = values[0];
    let mut index = 0;
    for (step, &next) in values.iter().enumerate().skip(1) {
        if if minimum { next < best } else { next > best } {
            best = next;
            index = step;
        }
    }
    index
}

/// Whether `op` may instantiate the AVX2 body at this width. K3 additions are force-only.
#[inline]
pub(crate) const fn lane_vectorizes(op: IntOp, bytes: usize) -> bool {
    match op {
        IntOp::Add
        | IntOp::Sub
        | IntOp::Mul
        | IntOp::Eq
        | IntOp::Ne
        | IntOp::Lt
        | IntOp::Le
        | IntOp::Gt
        | IntOp::Ge
        | IntOp::And
        | IntOp::Or
        | IntOp::Xor
        | IntOp::Not
        | IntOp::ShiftLeft
        | IntOp::ShiftRight => matches!(bytes, 1 | 2 | 4 | 8),
        // Converting to f32 and dividing is packed up to 4 bytes (`vcvtdq2ps`, `vdivps`); the
        // 8-byte conversion has no packed form in AVX2 and the lane measured slower.
        IntOp::Div => matches!(bytes, 1 | 2 | 4),
        // A floating-point unary function of an integer converts in the load (`vcvtdq2ps`, packed
        // up to 4 bytes) and runs the F32 body on the converted value.
        IntOp::Promote => matches!(bytes, 1 | 2 | 4),
        // Hardware integer division has no packed form.
        IntOp::DivTrunc | IntOp::DivFloor | IntOp::Rem | IntOp::FloorRem => false,
        IntOp::Abs
        | IntOp::Relu
        | IntOp::Neg
        | IntOp::Sign
        | IntOp::Square
        | IntOp::Clamp
        | IntOp::Maximum
        | IntOp::Minimum => matches!(bytes, 1 | 2 | 4 | 8),
        IntOp::Pow => false,
    }
}

/// Integer matrix products stay on the blocked scalar body.
///
/// S17.46 records that baseline and does not register a vector lane. A later performance
/// pass may enable a width only after a paired measurement shows a gain over this scalar GEMM.
#[inline]
pub(crate) const fn contraction_lane_vectorizes(bytes: usize) -> bool {
    let _ = bytes;
    false
}

/// Prefix scans stay on the portable row walk.
///
/// The carry of one row is sequential, so a packed integer lane does not shorten it. Independent
/// rows already share the operation's team. No AVX2 or AVX-512 scan body is registered.
#[inline]
pub(crate) const fn scan_lane_vectorizes(bytes: usize) -> bool {
    let _ = bytes;
    false
}

/// Candidate schedules keep their existing names so forced teams use the same partitioner.
pub(crate) fn candidate_configurations<B: super::engine::IntBody>(
    query: crate::kernel::ConfigurationQuery<'_>,
    isa: crate::kernel::IsaLane,
) -> crate::kernel::ConfigurationSet {
    let mut forced = crate::kernel::ConfigurationSet::EMPTY;
    for configuration in super::dispatch::configurations::<B>(query, isa).as_slice() {
        forced.push(configuration.for_force());
    }
    forced
}

/// Portable incumbent plus force-only SSE2 and AVX2 candidates over one integer body.
/// SSE2 uses the x86-64 baseline instantiation; AVX2 uses the engine's target-feature entry.
/// The owning operation reexports the two candidate types beside its portable kernel.
macro_rules! integer_candidates {
    ($body:ty, $op:expr, $prefix:literal, $portable:ident, $sse:ident, $avx2:ident) => {
        $crate::ops::shared::int::ops::integer_portable_kernel!($body, $portable);

        macro_rules! candidate {
            ($kernel:ident, $isa:ident, $vector:literal) => {
                /// Force-only integer SIMD candidate; promotion belongs to B4.
                #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
                pub struct $kernel;

                // SAFETY: admission proves integer encodings and fresh output; the engine
                // writes disjoint worker ranges, and registration gates the complete ISA.
                unsafe impl $crate::kernel::Kernel for $kernel {
                    type Attributes = ();
                    const DOMAIN: $crate::kernel::KernelDomain =
                        $crate::kernel::KernelDomain::Integral;

                    fn supports(
                        &self,
                        _: &(),
                        signature: $crate::kernel::KernelSignature<'_>,
                    ) -> bool {
                        cfg!(target_arch = "x86_64")
                            && $crate::ops::shared::simd::Isa::$isa.host_available()
                            && $crate::ops::shared::int::dispatch::admitted_vector_lane::<$body>(
                                signature,
                            )
                    }

                    fn configurations(
                        &self,
                        _: &(),
                        query: $crate::kernel::ConfigurationQuery<'_>,
                    ) -> $crate::kernel::ConfigurationSet {
                        $crate::ops::shared::int::vector::candidate_configurations::<$body>(
                            query,
                            $crate::kernel::IsaLane::$isa,
                        )
                    }

                    fn run(
                        &self,
                        _: &(),
                        mut call: $crate::kernel::KernelCall<'_>,
                    ) -> Result<$crate::kernel::KernelOutcome, $crate::error::TensorError> {
                        $crate::ops::shared::int::dispatch::run_call::<$body>($vector, &mut call)
                    }
                }
            };
        }
        candidate!($sse, Sse, false);
        candidate!($avx2, Avx2, true);

        pub(crate) fn install_int_kernels(
            builder: &mut $crate::runtime::RuntimeBuilder,
        ) -> Result<(), $crate::error::TensorError> {
            use $crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
            use $crate::ops::shared::simd::Isa;

            $crate::ops::shared::int::ops::register_integer_portable(
                builder,
                $op,
                (concat!($prefix, "_int_cpu_portable"), $portable),
            )?;
            register_cpu_kernel(
                builder,
                $op,
                (concat!($prefix, "_int_cpu_sse"), "1.0.0"),
                (Some(Isa::Sse), PrioritySlot::Integral),
                $sse,
            )?;
            register_cpu_kernel(
                builder,
                $op,
                (concat!($prefix, "_int_cpu_avx2"), "1.0.0"),
                (Some(Isa::Avx2), PrioritySlot::Integral),
                $avx2,
            )
        }
    };
}

pub(crate) use integer_candidates;
