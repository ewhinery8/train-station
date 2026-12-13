//! One F32 product of ascending-K FMA chains on raw operands.
//!
//! Operations that own the loops around a contraction (fused attention and its adjoint) call
//! this entry once per product. Every output is one ascending-K FMA chain, so the kernel that
//! runs, its blocking and the orientation the caller picked never change a bit.

use super::finish::CANONICAL_NAN;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::kernels::tile_avx2::BiasRow;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::kernels::{live_avx2, live_avx2::LiveBlocking, live_avx2::LiveProduct};
use crate::ops::shared::simd::Isa;

/// Loop blocking of a chain product, sized by the caller from the cache hierarchy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct ChainBlocking {
    /// K terms accumulated per sweep over a row block.
    pub(crate) terms: usize,
    /// Output rows swept before the next K terms.
    pub(crate) rows: usize,
    /// Output columns finished before the next column block.
    pub(crate) columns: usize,
}

/// One product `out[row][column] = Σ_term left[row][term] · right[term][column]`. Strides are
/// in bytes.
///
/// The left operand takes any row and term stride. The right operand and the output hold a
/// row's columns adjacently.
#[derive(Clone, Copy)]
pub(crate) struct ChainProduct {
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    pub(crate) terms: usize,
    pub(crate) left: *const f32,
    pub(crate) left_row: isize,
    pub(crate) left_term: isize,
    pub(crate) right: *const f32,
    pub(crate) right_term: isize,
    pub(crate) out: *mut f32,
    pub(crate) out_row: isize,
    /// The output already holds every chain's partial sum and the product continues it.
    pub(crate) resume: bool,
    /// These terms end the chains: NaNs take the published Matmul bits.
    pub(crate) publish: bool,
    // Only the x86 live kernel blocks; gating it would touch every attention call site.
    #[cfg_attr(
        not(any(target_arch = "x86", target_arch = "x86_64")),
        allow(dead_code)
    )]
    pub(crate) blocking: ChainBlocking,
}

/// Runs the product on the kernel `isa` names: AVX2 and AVX-512 hosts take the live AVX2+FMA
/// register tiles, every other host one `mul_add` chain at a time.
///
/// # Safety
/// The host supports `isa`, with FMA3 when it is AVX2 or AVX-512. The operands span
/// `rows × terms` and `terms × columns` initialized elements at the given strides. The output
/// spans `rows × columns` elements nothing else reads or writes, initialized when the product
/// resumes. Blocking extents are nonzero.
pub(crate) unsafe fn product(isa: Option<Isa>, product: &ChainProduct) {
    if product.rows == 0 || product.columns == 0 {
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if matches!(isa, Some(Isa::Avx2 | Isa::Avx512)) && product.terms != 0 {
            let live = LiveProduct {
                bias: BiasRow::NONE,
                rows: product.rows,
                columns: product.columns,
                terms: product.terms,
                left: product.left,
                left_row: product.left_row,
                left_term: product.left_term,
                right: product.right,
                right_term: product.right_term,
                out: product.out,
                out_row: product.out_row,
                resume: product.resume,
                publish: product.publish,
                blocking: LiveBlocking {
                    terms: product.blocking.terms,
                    rows: product.blocking.rows,
                    columns: product.blocking.columns,
                },
            };

            // SAFETY: the caller proved AVX2 and FMA3 and the operands; the product has terms.
            unsafe { live_avx2::product(&live) };
            return;
        }
    }

    let _ = isa;
    // SAFETY: the caller proved the operands and the output.
    unsafe { scalar(product) };
}

/// Every output as one `mul_add` chain: the definition, on any strides and any term count.
///
/// # Safety
/// As for [`product`], without its ISA requirement.
unsafe fn scalar(product: &ChainProduct) {
    for row in 0..product.rows {
        // SAFETY: the row is inside the left operand and the output.
        let (left, out) = unsafe {
            (
                product.left.byte_offset(row as isize * product.left_row),
                product.out.byte_offset(row as isize * product.out_row),
            )
        };

        for column in 0..product.columns {
            // SAFETY: a resumed output is initialized; every term is inside both operands.
            unsafe {
                let mut sum = if product.resume {
                    out.add(column).read()
                } else {
                    0.0
                };

                for term in 0..product.terms as isize {
                    let factor = left.byte_offset(term * product.left_term).read();
                    let lane = product
                        .right
                        .byte_offset(term * product.right_term)
                        .add(column)
                        .read();
                    sum = factor.mul_add(lane, sum);
                }

                if product.publish && sum.is_nan() {
                    sum = CANONICAL_NAN;
                }
                out.add(column).write(sum);
            }
        }
    }
}
