//! Lane-generic `pow` / `pow_scalar` bodies using `exp`/`log` (no libm).

use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lanes::{LaneMask, Lanes};
use crate::ops::shared::math::exp::exp2_hi_lo;
use crate::ops::shared::math::log::{log_lanes, log2_hi_lo};
use crate::ops::shared::math::poly::{mul_f32_pair, two_prod};

/// Quiet NaN with a fixed payload so ISA paths stay bitwise identical.
const QNAN: f32 = f32::from_bits(0x7fc0_0000);

/// C99 Annex F `pow` (as `powf` / LibTorch). Finite general path is
/// `exp2(y·log2|x|)` with `log2` and the product kept as double-F32, negated
/// for a sign-bit base with an odd-integer exponent.
///
/// That path already yields the ±0 and ±Inf base rows and the `|x| ≶ 1` with
/// `y = ±Inf` rows. Explicit selects give `x^±0 = 1` and `1^y = 1` (NaN
/// included), `(-1)^±Inf = 1`, NaN for other NaN inputs, and NaN for a finite
/// negative base with a finite non-integer exponent. Exponents
/// 1/2/3/-1 and 0.5/1.5/-0.5 use multiply / [`Lanes::sqrt`] chains.
#[inline(always)]
pub(crate) fn pow_lanes<L: Lanes>(base: L, exponent: L) -> L {
    pow_impl::<L, true>(base, exponent)
}

#[inline(always)]
fn pow_impl<L: Lanes, const SELECTED_CHAINS: bool>(base: L, exponent: L) -> L {
    let one = L::splat(1.0);
    if !base.cmpne(one).any() {
        return one;
    }

    let zero = L::splat(0.0);
    let infinity = L::splat(f32::INFINITY);
    let abs_base = base.abs();
    let exp_trunc = exponent.trunc();

    // `cvttps2dq` maps ±Inf and |y| ≥ 2^31 (all even) to 0x80000000.
    let odd_int = exponent.cmpeq(exp_trunc).and(
        exp_trunc
            .trunc_to_i32_bits()
            .and_u32(1)
            .i32_bits_to_f32()
            .cmpne(zero),
    );

    // Integer sign-bit test; a float compare would miss `-0`.
    let sign_bit = base.shr_u32(31).i32_bits_to_f32().cmpne(zero);
    let mag = pow_magnitude(abs_base, exponent);
    let mut y = L::select(sign_bit.and(odd_int), mag.neg(), mag);

    if SELECTED_CHAINS {
        let base_nonnegative = base.cmpge(zero);
        let sqrt_abs = abs_base.sqrt();
        y = L::select(exponent.cmpeq(L::splat(-1.0)), one.div(base), y);
        y = L::select(
            exponent.cmpeq(L::splat(-0.5)).and(base.cmpgt(zero)),
            one.div(sqrt_abs),
            y,
        );
        y = L::select(
            exponent.cmpeq(L::splat(1.5)).and(base_nonnegative),
            abs_base.mul(sqrt_abs),
            y,
        );
        y = L::select(
            exponent.cmpeq(L::splat(0.5)).and(base_nonnegative),
            sqrt_abs,
            y,
        );
        let square = base.mul(base);
        y = L::select(exponent.cmpeq(L::splat(3.0)), square.mul(base), y);
        y = L::select(exponent.cmpeq(L::splat(2.0)), square, y);
        y = L::select(exponent.cmpeq(one), base, y);
    }

    let finite_negative = base
        .cmplt(zero)
        .and(base.cmpgt(L::splat(f32::NEG_INFINITY)));
    let non_int = exponent.cmpne(exp_trunc);
    let nan_in = base.cmpne(base).or(exponent.cmpne(exponent));
    y = L::select(finite_negative.and(non_int).or(nan_in), L::splat(QNAN), y);
    let unit = exponent.cmpeq(zero).or(base.cmpeq(one)).or(base
        .cmpeq(L::splat(-1.0))
        .and(exponent.abs().cmpeq(infinity)));

    L::select(unit, one, y)
}

/// `|x|^y` via the canonical separate-F64 product of the split logarithm.
#[inline(always)]
fn pow_magnitude<L: Lanes>(abs_base: L, exponent: L) -> L {
    let (log_hi, log_lo) = log2_hi_lo(abs_base);
    let (product_hi, product_lo) = pow_product(exponent, (log_hi, log_lo));
    let magnitude = exp2_hi_lo(product_hi, product_lo);
    canonical_lanes(magnitude)
}

#[inline(always)]
pub(super) fn canonical_lanes<L: Lanes>(value: L) -> L {
    const { assert!(L::WIDTH <= 32) };
    let mut values = [0.0; 32];

    // SAFETY: the initialized array covers every register, including paired lanes.
    unsafe { value.store(values.as_mut_ptr()) };

    for value in &mut values[..L::WIDTH] {
        *value = canonical(*value);
    }

    // SAFETY: every lane was initialized and canonicalized above.
    unsafe { L::load(values.as_ptr()) }
}

#[inline(always)]
pub(super) fn canonical(value: f32) -> f32 {
    let bits = value.to_bits();

    // Select integer words: a float select between NaNs can be optimized away.
    let canonical = if bits & 0x7fff_ffff > 0x7f80_0000 {
        0x7fc0_0000
    } else {
        bits
    };

    f32::from_bits(canonical)
}

/// Pow-private product association. Each finite F32 product is exact in F64;
/// one F64 addition precedes the normalized F32 split. Nonfinite initial high
/// products preserve their class, and combined overflow has a zero low word.
/// The shared exponent-tangent multiplication retains its existing definition.
#[inline(always)]
fn pow_product<L: Lanes>(exponent: L, logarithm: (L, L)) -> (L, L) {
    const { assert!(L::WIDTH <= 32) };
    let zero = L::splat(0.0);
    let infinity = L::splat(f32::INFINITY);
    let initial = exponent.mul(logarithm.0);
    let finite_initial = initial.abs().cmplt(infinity);

    let mut factors = [0.0f32; 32];
    let mut high = [0.0f32; 32];
    let mut low = [0.0f32; 32];
    let mut products = [0.0f64; 32];
    let mut output_high = [0.0f32; 32];
    let mut output_low = [0.0f32; 32];

    // SAFETY: all initialized buffers cover L::WIDTH, including paired AVX512.
    unsafe {
        exponent.store(factors.as_mut_ptr());
        logarithm.0.store(high.as_mut_ptr());
        logarithm.1.store(low.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        let primary = f64::from(factors[lane]) * f64::from(high[lane]);
        let correction = f64::from(factors[lane]) * f64::from(low[lane]);
        products[lane] = primary + correction;
    }
    for lane in 0..L::WIDTH {
        output_high[lane] = products[lane] as f32;
    }
    for lane in 0..L::WIDTH {
        output_low[lane] = (products[lane] - f64::from(output_high[lane])) as f32;
    }

    // SAFETY: the initialized result arrays cover the complete logical width.
    let (rounded, residual) =
        unsafe { (L::load(output_high.as_ptr()), L::load(output_low.as_ptr())) };

    let valid_residual = finite_initial
        .and(rounded.abs().cmplt(infinity))
        .and(rounded.cmpne(zero))
        .and(residual.cmpne(zero));
    let nonfinite = canonical_lanes(initial);
    let result = L::select(finite_initial, rounded, nonfinite);

    (
        L::select(result.cmpeq(zero), zero, result),
        L::select(valid_residual, residual, zero),
    )
}

/// Base tangent `gy * (e * x^(e-1))`, exact `0` when `e` is ±0.
#[inline(always)]
pub(crate) fn pow_base_tangent<L: Lanes>(seed: L, base: L, exponent: L) -> L {
    super::backward::tangent_math::base_gradient(seed, base, exponent)
}

/// Ordinary finite exponent tangent recomputes wide power and logarithm.
/// Exceptional lanes retain the saved-result path below.
#[inline(always)]
pub(crate) fn pow_exponent_tangent<L: Lanes>(seed: L, operands: (L, L, L)) -> L {
    super::exponent_math::exponent_gradient(seed, operands)
}

/// Exponent tangent. `gy * where(x == 0 && e >= 0, 0, y * ln x)` as ATen's
/// `pow_backward_exponent` multiplies the seed by the masked factor.
///
/// The product is one rounding of the double-f32 value `seed * (result * ln)`,
/// so the two factors do not each round before the seed. The zero arm is a
/// zero factor times the seed: a finite seed keeps its sign (`-0` when the
/// seed is negative, including `-0`) and a nonfinite seed gives NaN. A zero
/// product keeps the IEEE sign of `seed * factor` (the double-f32 sum would
/// otherwise turn `-0` into `+0`).
#[inline(always)]
pub(super) fn pow_exponent_tangent_legacy<L: Lanes>(seed: L, operands: (L, L, L)) -> L {
    let (base, exponent, result) = operands;
    let zero = L::splat(0.0);

    let (factor, factor_error) = two_prod(result, log_lanes(base));
    let (value, _) = mul_f32_pair(seed, factor, factor_error);
    let value = L::select(
        value.cmpeq(zero),
        seed.mul(factor).and_u32(0x8000_0000),
        value,
    );

    let negative = seed.shr_u32(31).i32_bits_to_f32().cmpne(zero);
    let signed_zero = L::select(negative, L::splat(-0.0), zero);
    let nonfinite = seed
        .cmpne(seed)
        .or(seed.abs().cmpeq(L::splat(f32::INFINITY)));
    let zero_arm = L::select(nonfinite, L::splat(QNAN), signed_zero);

    let at_zero = base.cmpeq(zero).and(exponent.cmpge(zero));
    let value = L::select(at_zero, zero_arm, value);

    L::select(value.cmpne(value), L::splat(QNAN), value)
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(super) struct PowBody;

impl BinaryBody for PowBody {
    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        pow_lanes(left, right)
    }
}

/// General attributes after `scalar_cpu` dispatch excludes selected exponents.
#[derive(Clone, Copy, Debug)]
pub(super) struct PowScalarBody {
    pub exponent: f32,
}

impl UnaryBody for PowScalarBody {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        pow_impl::<L, false>(input, L::splat(self.exponent))
    }
}

/// AVX2 scheduling of general attributes after the same dispatch exclusions.
#[derive(Clone, Copy, Debug)]
pub(super) struct PowScalarPairedBody {
    pub exponent: f32,
}

impl UnaryBody for PowScalarPairedBody {
    const VECTOR_UNROLL: usize = 2;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        pow_impl::<L, false>(input, L::splat(self.exponent))
    }

    #[inline(always)]
    fn apply_pair<L: Lanes>(self, left: L, right: L) -> (L, L) {
        let one = L::splat(1.0);
        let exponent = L::splat(self.exponent);
        let left_nonunit = left.cmpne(one);
        let right_nonunit = right.cmpne(one);

        if !left_nonunit.or(right_nonunit).any() {
            return (one, one);
        }
        if !left_nonunit.any() {
            return (one, pow_impl::<L, false>(right, exponent));
        }
        if !right_nonunit.any() {
            return (pow_impl::<L, false>(left, exponent), one);
        }

        pow_impl::<crate::ops::shared::pair_lanes::PairLanes<L>, false>(
            crate::ops::shared::pair_lanes::PairLanes::new(left, right),
            crate::ops::shared::pair_lanes::PairLanes::splat(self.exponent),
        )
        .into_pair()
    }
}

#[cfg(test)]
mod tests;

/// Exact existing exponent-1.5 chain, including C99 negative-base classes.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PowThreeHalves;

impl UnaryBody for PowThreeHalves {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        let one = L::splat(1.0);
        if !input.cmpne(one).any() {
            return one;
        }

        let magnitude = input.abs();
        let value = magnitude.mul(magnitude.sqrt());
        let finite_negative = input
            .cmplt(L::splat(0.0))
            .and(input.cmpgt(L::splat(f32::NEG_INFINITY)));

        L::select(
            finite_negative.or(input.cmpne(input)),
            L::splat(QNAN),
            value,
        )
    }
}

/// `x²`. LibTorch `pow_tensor_scalar` exponent `2` (`base * base`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PowSquare;

impl UnaryBody for PowSquare {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        input.mul(input)
    }
}

/// `(x·x)·x`. LibTorch exponent `3`, left-associated.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PowCube;

impl UnaryBody for PowCube {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        input.mul(input).mul(input)
    }
}

/// `x^0 = 1`, including a NaN base. LibTorch `fill_(1)` for exponent 0.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PowFillOne;

impl UnaryBody for PowFillOne {
    #[inline(always)]
    fn apply<L: Lanes>(self, _input: L) -> L {
        L::splat(1.0)
    }
}

/// `x^1 = x`. LibTorch `copy_`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PowIdentity;

impl UnaryBody for PowIdentity {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        input
    }
}

/// `x^-1`. LibTorch `reciprocal_kernel`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PowReciprocal;

impl UnaryBody for PowReciprocal {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        L::splat(1.0).div(input)
    }
}

/// `1/(x·x)`. LibTorch vector exponent `-2` (`(base * base).reciprocal()`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PowReciprocalSquare;

impl UnaryBody for PowReciprocalSquare {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        L::splat(1.0).div(input.mul(input))
    }
}

/// `√x`. LibTorch `sqrt_kernel` for exponent `0.5`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PowHalf;

impl UnaryBody for PowHalf {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        input.sqrt()
    }
}

/// `1/√x`. LibTorch `rsqrt_kernel` for exponent `-0.5`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct PowNegHalf;

impl UnaryBody for PowNegHalf {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        L::splat(1.0).div(input.sqrt())
    }
}
