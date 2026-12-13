//! Accurate scalar base derivative directly on seed/base borrowed spans.

use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lanes::{LaneMask, Lanes};

#[derive(Clone, Copy, Debug)]
pub(in crate::ops::pow) struct ScalarBaseTangentBody {
    pub(in crate::ops::pow) exponent: f32,
}

impl BinaryBody for ScalarBaseTangentBody {
    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, base: L) -> L {
        let value = super::tangent_math::base_gradient(seed, base, L::splat(self.exponent));

        // ATen differentiates `x.pow(e)` as `seed * (e * x.pow(e - 1))` and the scalar `pow`
        // kernel turns `e - 1 == 0.5` into `sqrt` and `-0.5` into `rsqrt`, which part from the
        // C99 power only at `-0` (`-0`, `-Inf`) and `-Inf` (NaN); the exceptional lanes follow.
        let adjusted = self.exponent - 1.0;
        if adjusted != 0.5 && adjusted != -0.5 {
            return value;
        }

        let zero = L::splat(0.0);
        let negative_zero = base
            .cmpeq(zero)
            .and(base.shr_u32(31).i32_bits_to_f32().cmpne(zero));
        let negative_infinity = base.cmpeq(L::splat(f32::NEG_INFINITY));

        let root = if adjusted > 0.0 {
            L::select(negative_zero, L::splat(-0.0), L::splat(f32::NAN))
        } else {
            L::select(
                negative_zero,
                L::splat(f32::NEG_INFINITY),
                L::splat(f32::NAN),
            )
        };

        let exact = seed.mul(L::splat(self.exponent).mul(root));
        let value = L::select(negative_zero.or(negative_infinity), exact, value);
        crate::ops::pow::body::canonical_lanes(value)
    }
}

#[cfg(test)]
mod tests;
