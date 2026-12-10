//! GELU in packed f64 lanes: cancellation-free forms, no host libm.
//!
//! `Tanh`: `0.5 x (1 + tanh u) = x sigma(2u)` with `u = sqrt(2/pi) (x + 0.044715 x^3)`.
//! `Erf`: `0.5 x (1 + erf(x / sqrt2)) = x Phi(x)`, `Phi` the standard normal CDF.
//! Neither form adds `1` to a quantity that approaches `-1`. The sigmoid and the
//! lower tail `Q(a) = Phi(-a) = phi(a) R(a)` carry their own relative accuracy,
//! so the negative tail keeps every digit down to the f32 underflow edge.
//!
//! Every body evaluates one f64 formula per lane and rounds once after the seed
//! multiply (VJP). Operations are plain IEEE f64 add, sub, mul and div in a fixed
//! order, so scalar, SSE2, AVX2 and AVX-512 return the same bits.

use super::exp_f64::exp_f64;
use super::wide::{EXP_LIMIT, exp_neg, horner};
use crate::ops::shared::lanes::{Lanes, WideBinary, WideLanes, WideUnary};

/// `1 / sqrt(2 pi)`, the standard normal density at 0.
pub(in crate::ops::shared) const NORMAL_DENSITY_ZERO: f64 = 0.398_942_280_401_432_7;
/// `2 sqrt(2 / pi)`.
const TWO_BETA: f64 = 1.595_769_121_605_730_8;
const KAPPA: f64 = 0.044_715;
/// `3 * KAPPA`.
const THREE_KAPPA: f64 = 0.134_145;

/// `(-1)^n / (2^n n! (2n + 1))` for `n = 0..=15`, so `erf(x / sqrt2) = x sqrt(2/pi) P(x^2)`.
const MACLAURIN: [f64; 16] = [
    f64::from_bits(0x3ff0000000000000), // 1.0
    f64::from_bits(0xbfc5555555555555), // -0.16666666666666666
    f64::from_bits(0x3f9999999999999a), // 0.025
    f64::from_bits(0xbf68618618618618), // -0.002976190476190476
    f64::from_bits(0x3f32f684bda12f68), // 0.00028935185185185184
    f64::from_bits(0xbef8d3018d3018d3), // -2.3674242424242424e-05
    f64::from_bits(0x3ebc01c01c01c01c), // 1.6693376068376068e-06
    f64::from_bits(0xbe7bbd779334ef0b), // -1.033399470899471e-07
    f64::from_bits(0x3e387a00187a0018), // 5.698894140989729e-09
    f64::from_bits(0xbdf3777c55568ccd), // -2.832783637334076e-10
    f64::from_bits(0x3dac2e3054870b38), // 1.2814973597463678e-11
    f64::from_bits(0xbd62b67310aa9f3a), // -5.318467303295202e-13
    f64::from_bits(0x3d16f448e13e85e1), // 2.038745799596494e-14
    f64::from_bits(0xbcca289ee7e40f74), // -7.260490739303754e-16
    f64::from_bits(0x3c7bd577e658d020), // 2.4142025857290806e-17
    f64::from_bits(0xbc2bc6250fb14231), // -7.5281586006605745e-19
];
/// Monomial coefficients in `u` of the Chebyshev fit of `a R(a)` on `a` in `[1, 3]`, `R` the Mills ratio.
const MILLS_NEAR: [f64; 14] = [
    f64::from_bits(0x3fe8c257b22bf463), // 0.7737234573284123
    f64::from_bits(0xbfc0ef3a061beb2e), // -0.13230061815542044
    f64::from_bits(0x3f8b372f7111e05c), // 0.013288851392857896
    f64::from_bits(0x3f63a8bf284d7769), // 0.0023998006385416615
    f64::from_bits(0xbf60cbda544b243f), // -0.0020503296130738586
    f64::from_bits(0x3f4a8c7a6c034ae2), // 0.0008102033389384112
    f64::from_bits(0xbf2ef4008357545f), // -0.0002361536623271291
    f64::from_bits(0x3f09fdbd366c070a), // 4.9574219522353634e-05
    f64::from_bits(0xbecd1cdfff90faaa), // -3.47051536356222e-06
    f64::from_bits(0xbecc509ebbec1364), // -3.3754017459995884e-06
    f64::from_bits(0x3ec402664cfa76ff), // 2.385303197473677e-06
    f64::from_bits(0xbeb34364b615ee8f), // -1.1481795002256638e-06
    f64::from_bits(0x3ea012ece8993bf7), // 4.790403675488819e-07
    f64::from_bits(0xbe7e6b1d903b9ae7), // -1.1331744436856192e-07
];
/// The same fit on `a` in `[3, 40]`.
const MILLS_FAR: [f64; 14] = [
    f64::from_bits(0x3fef0f01c7b3fbff), // 0.9705819035006015
    f64::from_bits(0xbfa7db350efe2a98), // -0.04659429367082629
    f64::from_bits(0xbf8c915eab7ca3af), // -0.01394914589725879
    f64::from_bits(0x3f707c40cba899d9), // 0.004024746997436123
    f64::from_bits(0xbf2120653f50671b), // -0.00013066516808706786
    f64::from_bits(0xbf2e441cf6f7d478), // -0.0002309117657969572
    f64::from_bits(0x3f146456d4a59cfa), // 7.778911564103658e-05
    f64::from_bits(0xbed44e5bece3e023), // -4.841349165334049e-06
    f64::from_bits(0xbed94bdc12a8aa39), // -6.031114291130953e-06
    f64::from_bits(0x3ec815350305e444), // 2.870898264170409e-06
    f64::from_bits(0xbe9d2dda66e0fe9a), // -4.348026781987401e-07
    f64::from_bits(0xbe8956bb853ca308), // -1.887887629500818e-07
    f64::from_bits(0x3e7f490b26c4539d), // 1.1654692294957877e-07
    f64::from_bits(0xbe53b9db520995fa), // -1.8371271728181688e-08
];
/// `u = SCALE / a - SHIFT` maps `a` in `[1, 3]` onto `[-1, 1]`.
const MILLS_NEAR_SCALE: f64 = f64::from_bits(0x4008000000000000); // 3.0
const MILLS_NEAR_SHIFT: f64 = f64::from_bits(0x4000000000000000); // 2.0
/// The same map for `a` in `[3, 40]`.
const MILLS_FAR_SCALE: f64 = f64::from_bits(0x4019f22983759f23); // 6.486486486486487
const MILLS_FAR_SHIFT: f64 = f64::from_bits(0x3ff2983759f22983); // 1.162162162162162

/// `(Phi(x), phi(x))`: the standard normal CDF and density.
///
/// `|x| < 1`: `Phi = 1/2 + phi(0) x P(x^2)`, the Maclaurin series of `erf`, which
/// keeps the `Phi + x phi` derivative accurate where it crosses zero (`x = -0.7518`).
/// `x <= -1`: `Phi = Q(|x|)`. `x >= 1`: `Phi = 1 - Q(x)`. `Q(a) = phi(a) / a * F(1/a)`
/// with `F` a Chebyshev fit of `a R(a)`, `R` the Mills ratio, so the tail has
/// full relative accuracy (about `3e-12` from the fit).
#[inline(always)]
fn normal_cdf_density<W: WideLanes>(x: W) -> (W, W) {
    let one = W::splat(1.0);
    let magnitude = x.abs();
    let square = x.mul(x);
    let density = W::splat(NORMAL_DENSITY_ZERO).mul(exp_neg(square.mul(W::splat(0.5))));
    let series = W::splat(0.5).add(
        W::splat(NORMAL_DENSITY_ZERO)
            .mul(x)
            .mul(horner(square, &MACLAURIN)),
    );

    let inverse = one.div(magnitude);
    let near = horner(
        inverse
            .mul(W::splat(MILLS_NEAR_SCALE))
            .sub(W::splat(MILLS_NEAR_SHIFT)),
        &MILLS_NEAR,
    );
    let far = horner(
        inverse
            .mul(W::splat(MILLS_FAR_SCALE))
            .sub(W::splat(MILLS_FAR_SHIFT)),
        &MILLS_FAR,
    );

    let ratio = W::select(magnitude.cmplt(W::splat(3.0)), near, far);
    let tail = density.mul(inverse).mul(ratio);
    let upper = W::select(x.cmpge(one), one.sub(tail), series);
    let cdf = W::select(x.cmple(one.neg()), tail, upper);

    (cdf, density)
}

/// Sigmoid pieces of `u`-form Tanh GELU: `(s, 1 - s, x^2)` for `s = sigma(2u)`.
///
/// `d = exp(-|2u|)`, `1/(1+d)` is the larger piece and `d/(1+d)` the smaller.
/// Neither is a difference of nearly equal numbers, and `1 - s` is exact in
/// relative terms for the whole tail.
#[inline(always)]
fn tanh_sigmoid<W: WideLanes>(x: W) -> (W, W, W) {
    let square = x.mul(x);
    let argument = W::splat(TWO_BETA)
        .mul(x)
        .mul(W::splat(1.0).add(W::splat(KAPPA).mul(square)));
    let decay = exp_neg(argument.abs());
    let large = W::splat(1.0).div(W::splat(1.0).add(decay));
    let small = decay.mul(large);

    let positive = argument.cmpge(W::splat(0.0));
    (
        W::select(positive, large, small),
        W::select(positive, small, large),
        square,
    )
}

#[derive(Clone, Copy)]
struct ErfForward;
impl WideUnary for ErfForward {
    #[inline(always)]
    fn apply<W: WideLanes>(self, x: W) -> W {
        let value = x.mul(normal_cdf_density(x).0);

        // For this integer subnormal grid, x/2 is exact or a midpoint. The true
        // positive O(x²) correction rounds a midpoint toward +infinity.
        let tiny = x
            .mul(W::splat(0.5))
            .add(x.abs().mul(W::splat(f64::EPSILON)));
        let tiny = W::select(x.cmpeq(W::splat(0.0)), x, tiny);

        W::select(
            x.abs().cmplt(W::splat(2.0 * f64::from(f32::MIN_POSITIVE))),
            tiny,
            value,
        )
    }
}

#[derive(Clone, Copy)]
struct ErfGradient;
impl WideBinary for ErfGradient {
    #[inline(always)]
    fn apply<W: WideLanes>(self, seed: W, x: W) -> W {
        let (cdf, density) = normal_cdf_density(x);
        seed.mul(cdf.add(x.mul(density)))
    }
}

#[derive(Clone, Copy)]
struct TanhForward;
impl WideUnary for TanhForward {
    #[inline(always)]
    fn apply<W: WideLanes>(self, x: W) -> W {
        x.mul(tanh_sigmoid(x).0)
    }
}

#[derive(Clone, Copy)]
struct TanhGradient;
impl WideBinary for TanhGradient {
    #[inline(always)]
    fn apply<W: WideLanes>(self, seed: W, x: W) -> W {
        let (rising, falling, square) = tanh_sigmoid(x);
        let slope = W::splat(TWO_BETA).mul(W::splat(1.0).add(W::splat(THREE_KAPPA).mul(square)));
        let curvature = rising.mul(falling);

        // A saturated `s (1 - s)` is an exact zero; select it so an infinite
        // `x * slope` cannot form `inf * 0` in an arm that does not change the result.
        let correction = W::select(
            curvature.cmpeq(W::splat(0.0)),
            W::splat(0.0),
            x.mul(slope).mul(curvature),
        );

        seed.mul(rising.add(correction))
    }
}

/// Erf GELU `x Phi(x)`, rounded once to f32. NaN stays NaN.
///
/// Every zero result is stored as `+0`, including `gelu(-0)` and a negative input whose
/// value underflows. LibTorch `approximate="none"` does the same (it returns `+0` for all
/// of them), and the validation harness compares zero signs with it exactly. The oracle
/// ignores zero signs on estimates. The Tanh form keeps the sign of its f64 value instead.
#[inline(always)]
pub(crate) fn gelu_erf_lanes<L: Lanes>(x: L) -> L {
    let value = x.map_wide(ErfForward);
    let value = L::select(value.cmpeq(L::splat(0.0)), L::splat(0.0), value);
    L::select(x.cmpne(x), x, value)
}

/// [`gelu_erf_lanes`] for F16 and BF16, where the sign of an underflowed negative result is kept
/// (`-0`, as ATen's half kernel).
#[inline(always)]
pub(crate) fn gelu_erf_half_lanes<L: Lanes>(x: L) -> L {
    L::select(x.cmpne(x), x, x.map_wide(ErfForward))
}

/// `seed * (Phi(x) + x phi(x))`, rounded once after the seed multiply.
#[inline(always)]
pub(crate) fn gelu_erf_grad<L: Lanes>(seed: L, x: L) -> L {
    L::select(x.cmpne(x), x, seed.map_wide_pair(x, ErfGradient))
}

/// Tanh GELU `x sigma(2u)`, rounded once to f32. `-0` stays `-0`; a negative input whose
/// value underflows gives `-0`, as the f64 value does (LibTorch agrees).
#[inline(always)]
pub(crate) fn gelu_tanh_lanes<L: Lanes>(x: L) -> L {
    L::select(x.cmpne(x), x, x.map_wide(TanhForward))
}

/// `seed * (s + x s (1 - s) 2u')`, rounded once after the seed multiply, with
/// `u' = sqrt(2/pi) (1 + 3 * 0.044715 x^2)`.
#[inline(always)]
pub(crate) fn gelu_tanh_grad<L: Lanes>(seed: L, x: L) -> L {
    L::select(x.cmpne(x), x, seed.map_wide_pair(x, TanhGradient))
}

/// Full-range exponential parts for the F64 negative tail.
#[inline(always)]
fn tanh_f64_tail<W: WideLanes>(x: W) -> (W, W) {
    let square = x.mul(x);
    let argument = W::splat(TWO_BETA)
        .mul(x)
        .mul(W::splat(1.0).add(W::splat(KAPPA).mul(square)));
    let half_decay = exp_f64(argument.abs().neg().mul(W::splat(0.5)));

    (argument, half_decay)
}

/// Tanh GELU `x sigma(2u)` on F64 registers. Ordinary lanes retain the shared formula;
/// negative tails retain their exponential through the final product. NaN stays NaN.
#[inline(always)]
pub(crate) fn gelu_tanh_f64<W: WideLanes>(x: W) -> W {
    let (argument, half_decay) = tanh_f64_tail(x);
    // The shared F32 helper deliberately truncates exp below exp(-700).
    // F64 keeps the scaled exponential through its final product instead.
    let tail = x.mul(half_decay).mul(half_decay);
    let value = W::select(
        argument.cmplt(W::splat(-EXP_LIMIT)),
        tail,
        TanhForward.apply(x),
    );

    W::select(x.cmpeq(x), value, x)
}

/// The F64 gradient of Tanh GELU, `seed * (s + x s (1 - s) 2u')`.
#[inline(always)]
pub(crate) fn gelu_tanh_vjp_f64<W: WideLanes>(seed: W, x: W) -> W {
    let ordinary = TanhGradient.apply(seed, x);
    let (argument, half_decay) = tanh_f64_tail(x);
    let derivative = W::splat(TWO_BETA).mul(W::splat(1.0).add(W::splat(THREE_KAPPA).mul(x.mul(x))));
    let slope = W::splat(1.0)
        .add(x.mul(derivative))
        .mul(half_decay)
        .mul(half_decay);
    let tail = W::select(slope.cmpeq(W::splat(0.0)), ordinary, seed.mul(slope));

    // Outside this finite window the Jacobian is saturated at zero; retain
    // its existing zero signs and avoid publishing an unused inf*0 arm.
    let tail = W::select(x.cmpge(W::splat(-24.0)), tail, ordinary);
    let value = W::select(argument.cmplt(W::splat(-EXP_LIMIT)), tail, ordinary);

    W::select(x.cmpeq(x), value, x)
}
