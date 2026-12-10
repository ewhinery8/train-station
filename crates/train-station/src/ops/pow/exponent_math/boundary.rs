//! Outward enclosures at final Float overflow and half-minsub boundaries.

use super::Evaluation;

const LN2: f64 = std::f64::consts::LN_2;
const HALF_MIN_SUBNORMAL: f64 = f64::from_bits(873u64 << 52);
const OVERFLOW: f64 = f64::from_bits(1151u64 << 52) - f64::from_bits(1126u64 << 52);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Interval {
    lower: f64,
    upper: f64,
}

impl Interval {
    #[inline]
    const fn point(value: f64) -> Self {
        Self {
            lower: value,
            upper: value,
        }
    }

    #[inline]
    fn add(self, other: Self) -> Self {
        Self {
            lower: next_lower(self.lower + other.lower),
            upper: next_upper(self.upper + other.upper),
        }
    }

    #[inline]
    fn negate(self) -> Self {
        Self {
            lower: -self.upper,
            upper: -self.lower,
        }
    }

    #[inline]
    fn subtract(self, other: Self) -> Self {
        self.add(other.negate())
    }

    #[inline]
    fn multiply(self, other: Self) -> Self {
        let products = [
            self.lower * other.lower,
            self.lower * other.upper,
            self.upper * other.lower,
            self.upper * other.upper,
        ];
        let lower = products.into_iter().fold(f64::INFINITY, f64::min);
        let upper = products.into_iter().fold(f64::NEG_INFINITY, f64::max);
        Self {
            lower: next_lower(lower),
            upper: next_upper(upper),
        }
    }

    /// Denominators are strictly positive in both bounded series.
    #[inline]
    fn divide(self, other: Self) -> Self {
        self.multiply(Self {
            lower: next_lower(1.0 / other.upper),
            upper: next_upper(1.0 / other.lower),
        })
    }

    #[inline]
    fn scale(self, value: f64) -> Self {
        self.multiply(Self::point(value))
    }

    #[inline]
    fn widen(self, radius: f64) -> Self {
        Self {
            lower: next_lower(self.lower - radius),
            upper: next_upper(self.upper + radius),
        }
    }
}

#[inline]
fn next_lower(value: f64) -> f64 {
    if value == 0.0 {
        return -f64::from_bits(1);
    }
    f64::from_bits(if value > 0.0 {
        value.to_bits() - 1
    } else {
        value.to_bits() + 1
    })
}

#[inline]
fn next_upper(value: f64) -> f64 {
    if value == 0.0 {
        return f64::from_bits(1);
    }
    f64::from_bits(if value > 0.0 {
        value.to_bits() + 1
    } else {
        value.to_bits() - 1
    })
}

#[inline]
pub(super) fn uncertain(product: f64, error: f64) -> bool {
    let absolute = product.abs();
    [HALF_MIN_SUBNORMAL, OVERFLOW].into_iter().any(|threshold| {
        let lower = next_lower(threshold * (1.0 - error));
        let upper = next_upper(threshold * (1.0 + error));
        absolute >= lower && absolute <= upper
    })
}

/// The shipped nearest-double constant is bracketed by its two neighbors;
/// the independent rational ln(2) bound is recorded in the experiment evidence.
#[inline]
fn logarithm_two() -> Interval {
    Interval {
        lower: next_lower(LN2),
        upper: next_upper(LN2),
    }
}

fn logarithm(base: f32) -> Interval {
    let bits = base.to_bits();
    let fraction = bits & 0x007f_ffff;
    let biased = (bits >> 23) as i32;
    let (mut mantissa, mut integer) = if biased == 0 {
        let top = 31 - fraction.leading_zeros();
        (
            f64::from(fraction) / f64::from(1u32 << top),
            top as i32 - 149,
        )
    } else {
        (1.0 + f64::from(fraction) / 8_388_608.0, biased - 127)
    };
    if mantissa > std::f64::consts::SQRT_2 {
        mantissa *= 0.5;
        integer += 1;
    }
    // Both dyadic operands are exact; the division gets one outward ulp.
    let quotient = (mantissa - 1.0) / (mantissa + 1.0);
    let negative = quotient < 0.0;
    let absolute = quotient.abs();
    let step = Interval {
        lower: next_lower(absolute),
        upper: next_upper(absolute),
    };
    let square = step.multiply(step);
    let mut term = step;
    let mut sum = term;
    for index in 1..32 {
        term = term.multiply(square);
        sum = sum.add(term.divide(Interval::point(f64::from(2 * index + 1))));
    }
    // The omitted positive atanh series is bounded by its first term
    // divided by 1-q, with denominator 65 for every omitted term.
    let remainder = term
        .multiply(square)
        .scale(2.0)
        .divide(Interval::point(65.0).multiply(Interval::point(1.0).subtract(square)));
    let mut local = sum.scale(2.0);
    local.upper = next_upper(local.upper + remainder.upper);
    if negative {
        local = local.negate();
    }
    logarithm_two().scale(f64::from(integer)).add(local)
}

fn exponential(argument: Interval) -> Interval {
    let mut term = Interval::point(1.0);
    let mut sum = term;
    for index in 1..=32 {
        term = term
            .multiply(argument)
            .divide(Interval::point(f64::from(index)));
        sum = sum.add(term);
    }
    let absolute = argument.lower.abs().max(argument.upper.abs());
    let last = term.lower.abs().max(term.upper.abs());
    let first = Interval::point(last)
        .multiply(Interval::point(absolute))
        .divide(Interval::point(33.0));
    let ratio = Interval::point(absolute).divide(Interval::point(34.0));
    let remainder = first.divide(Interval::point(1.0).subtract(ratio));
    sum.widen(remainder.upper)
}

#[cold]
#[inline(never)]
pub(super) fn refine(inputs: (f32, f32, f32), approximation: f32) -> Evaluation {
    admit(
        gradient_enclosure(inputs, logarithm(inputs.0)),
        approximation,
    )
}

/// Positive finite nonunit base and finite nonzero seed. The production caller
/// refines only active arguments in [-288,304]; the independent true-argument
/// enclosure fits [-289,305], keeping every F64 scale encoding normal.
fn gradient_enclosure(inputs: (f32, f32, f32), logarithm: Interval) -> Interval {
    let (_, exponent, seed) = inputs;
    let argument = logarithm.scale(f64::from(exponent));
    let middle = argument.lower + (argument.upper - argument.lower) * 0.5;
    let integer = crate::ops::pow::backward::tangent_math::nearest_integer(middle / LN2);
    let reduced = argument.subtract(logarithm_two().scale(f64::from(integer)));
    let power = exponential(reduced).scale(f64::from_bits(((integer + 1023) as u64) << 52));
    power.multiply(logarithm).scale(f64::from(seed))
}

fn admit(product: Interval, approximation: f32) -> Evaluation {
    let lower = product.lower as f32;
    let upper = product.upper as f32;
    if lower.to_bits() == upper.to_bits() {
        return Evaluation::Admitted(lower);
    }
    let ordinary = lower != 0.0
        && upper != 0.0
        && lower.is_finite()
        && upper.is_finite()
        && lower.is_sign_negative() == upper.is_sign_negative();
    if ordinary && lower.to_bits().abs_diff(upper.to_bits()) <= 2 {
        return Evaluation::Admitted(approximation.clamp(lower, upper));
    }
    // No native/legacy fallback or certification of a straddling class band.
    // This deterministic experimental value is visible as Unresolved to tests.
    Evaluation::Unresolved(approximation)
}

#[cfg(test)]
pub(super) fn unresolved_midpoint() -> Evaluation {
    admit(
        Interval::point(HALF_MIN_SUBNORMAL).widen(f64::from_bits(800u64 << 52)),
        0.0,
    )
}

#[cfg(test)]
pub(super) fn check_candidate(inputs: (f32, f32, f32), candidate: f32) -> Option<bool> {
    // Tests supply ordinary positive finite inputs. These exact shortcuts also
    // prevent an arbitrary huge finite exponent from reaching integer encoding.
    let (base, exponent, seed) = inputs;
    let sign = (seed.to_bits() & 0x8000_0000) ^ if base < 1.0 { 0x8000_0000 } else { 0 };
    if base == 1.0 || seed == 0.0 {
        return Some(candidate.to_bits() == sign);
    }
    let logarithm = logarithm(base);
    let argument = logarithm.scale(f64::from(exponent)).divide(logarithm_two());
    if argument.upper < -288.0 {
        return Some(candidate.to_bits() == sign);
    }
    if argument.lower > 304.0 {
        return Some(candidate.to_bits() == (sign | 0x7f80_0000));
    }
    if argument.lower < -289.0 || argument.upper > 305.0 {
        return None;
    }
    let product = gradient_enclosure(inputs, logarithm);
    let lower = product.lower as f32;
    let upper = product.upper as f32;
    if lower.to_bits() == upper.to_bits() {
        return Some(if lower == 0.0 || !lower.is_finite() {
            candidate.to_bits() == lower.to_bits()
        } else {
            candidate.is_finite()
                && candidate != 0.0
                && candidate.to_bits().abs_diff(lower.to_bits()) <= 2
        });
    }
    if lower == 0.0 || upper == 0.0 || !lower.is_finite() || !upper.is_finite() {
        return None;
    }
    Some(
        candidate.is_finite()
            && candidate != 0.0
            && candidate.is_sign_negative() == lower.is_sign_negative()
            && candidate.to_bits().abs_diff(lower.to_bits()) <= 2
            && candidate.to_bits().abs_diff(upper.to_bits()) <= 2,
    )
}
