//! The floor remainder and floor quotient of one element pair, as ATen computes them.

use crate::ops::shared::lane_ops::LaneElement;

/// One `F32` or `F64` element of the floor operations.
///
/// Both functions are the scalar lanes of ATen: [`FloorElement::floor_remainder`] is
/// `remainder_kernel` and [`FloorElement::floor_quotient`] is `c10::div_floor_floating`. The
/// quotient is not `floor(a / b)`: `6 / 0.3f32` rounds to 20 but the floor quotient is 19, and
/// `a - b * floor(a / b)` would answer 0 where the remainder is 0.29999977.
pub(in crate::ops) trait FloorElement: LaneElement {
    /// `a - b * floor(a / b)`, the sign of the divisor: the native `fmod`, plus the divisor when
    /// the modulus is nonzero and its sign differs. A zero divisor and an infinite dividend give
    /// NaN; a finite dividend over an infinite divisor of the other sign gives that infinity; an
    /// exact multiple keeps the dividend's zero sign.
    fn floor_remainder(self, divisor: Self) -> Self;

    /// The floor quotient: the divisor cotangent's factor and `div_floor`. A zero divisor
    /// gives the IEEE quotient `a / 0`; a zero floor quotient keeps the sign of `a / b`.
    fn floor_quotient(self, divisor: Self) -> Self;
}

macro_rules! floor_element {
    ($float:ty) => {
        impl FloorElement for $float {
            #[inline(always)]
            fn floor_remainder(self, divisor: Self) -> Self {
                let modulus = self % divisor;

                if modulus != 0.0 && (divisor < 0.0) != (modulus < 0.0) {
                    return modulus + divisor;
                }

                modulus
            }

            // Provenance: PyTorch 2.14.0 c10/util/generic_math.h::div_floor_floating (BSD-3); see THIRD-PARTY-NOTICES.md.
            #[inline(always)]
            fn floor_quotient(self, divisor: Self) -> Self {
                if divisor == 0.0 {
                    return self / divisor;
                }

                // The quotient is rebuilt from the rounded difference, as c10 does, so it
                // is the integer the rounded remainder implies and not the rounded division.
                let modulus = self % divisor;
                let mut quotient = (self - modulus) / divisor;
                if modulus != 0.0 && (divisor < 0.0) != (modulus < 0.0) {
                    quotient -= 1.0;
                }

                if quotient == 0.0 {
                    return (0.0 as $float).copysign(self / divisor);
                }

                let mut floor = quotient.floor();
                if quotient - floor > 0.5 {
                    floor += 1.0;
                }

                floor
            }
        }
    };
}

floor_element!(f32);
floor_element!(f64);
