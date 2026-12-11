//! Native interleaved complex representations and component arithmetic.
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::dtype::{Dtype, DtypeCaps, Element, builtin_dtype};

macro_rules! dtype_complex {
    ($name:ident, $real:ty, $dtype:ident, $label:literal) => {
        #[doc = concat!("Complex number with two native `", stringify!($real), "` components, real first.")]
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        pub struct $name {
            /// Real component.
            pub re: $real,
            /// Imaginary component.
            pub im: $real,
        }

        impl $name {
            /// Creates a value from its components, without changing their bits.
            #[inline]
            pub const fn new(re: $real, im: $real) -> Self { Self { re, im } }
            /// Returns the complex conjugate, negating the imaginary sign bit (including for zero
            /// and NaN).
            #[inline]
            pub const fn conj(self) -> Self { Self::new(self.re, -self.im) }
        }

        #[doc = concat!("Built-in complex dtype of two `", stringify!($real), "` components. Native host element is [`", stringify!($name), "`].")]
        pub static $dtype: Dtype = {
            // SAFETY: the name literal is nonempty and the zero encoding is the pair's width;
            // repr(C) of two equally aligned native floats has no padding.
            unsafe { builtin_dtype::<$name>($label, DtypeCaps::COMPLEX, &[0; size_of::<$name>()]) }
        };
        // SAFETY: the descriptor is exactly the native repr(C) pair, with valid +0/+0 zero.
        unsafe impl Element for $name {
            #[inline]
            fn descriptor() -> &'static Dtype { &$dtype }
        }

        impl Add for $name {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Self) -> Self { Self::new(self.re + rhs.re, self.im + rhs.im) }
        }

        impl Sub for $name {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self { Self::new(self.re - rhs.re, self.im - rhs.im) }
        }

        impl Mul for $name {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                Self::new(self.re * rhs.re - self.im * rhs.im,
                    self.re * rhs.im + self.im * rhs.re)
            }
        }

        impl Div for $name {
            type Output = Self;
            #[inline]
            fn div(self, rhs: Self) -> Self {
                let (re, im) = divide((self.re as f64, self.im as f64),
                    (rhs.re as f64, rhs.im as f64));
                Self::new(re as $real, im as $real)
            }
        }

        impl Neg for $name {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self { Self::new(-self.re, -self.im) }
        }

        impl AddAssign for $name { #[inline] fn add_assign(&mut self, rhs: Self) { *self = *self + rhs; } }
        impl SubAssign for $name { #[inline] fn sub_assign(&mut self, rhs: Self) { *self = *self - rhs; } }
        impl MulAssign for $name { #[inline] fn mul_assign(&mut self, rhs: Self) { *self = *self * rhs; } }
        impl DivAssign for $name { #[inline] fn div_assign(&mut self, rhs: Self) { *self = *self / rhs; } }
        impl From<$real> for $name {
            #[inline] fn from(value: $real) -> Self { Self::new(value, 0.0) }
        }
    };
}
dtype_complex!(C64, f32, C64_DTYPE, "c64");
dtype_complex!(C128, f64, C128_DTYPE, "c128");

/// Scaled finite division and explicit nonfinite recovery. Scaling bounds the denominator
/// to \[1,2\], avoiding overflow of its squared norm.
#[inline]
fn divide(
    (dividend_re, dividend_im): (f64, f64),
    (divisor_re, divisor_im): (f64, f64),
) -> (f64, f64) {
    if divisor_im == 0.0 && divisor_re != 0.0 {
        return (dividend_re / divisor_re, dividend_im / divisor_re);
    }
    if divisor_re == 0.0 && divisor_im != 0.0 {
        return (dividend_im / divisor_im, -dividend_re / divisor_im);
    }

    let scale = divisor_re.abs().max(divisor_im.abs());

    let (re, im) = if dividend_re.is_finite()
        && dividend_im.is_finite()
        && divisor_re.is_finite()
        && divisor_im.is_finite()
        && scale != 0.0
    {
        let numerator_exponent = exponent(dividend_re.abs().max(dividend_im.abs()));
        let denominator_exponent = exponent(scale);
        let numerator_scale = power(numerator_exponent);
        let denominator_scale = power(denominator_exponent);

        let (scaled_dividend_re, scaled_dividend_im) =
            (dividend_re / numerator_scale, dividend_im / numerator_scale);
        let (scaled_divisor_re, scaled_divisor_im) = (
            divisor_re / denominator_scale,
            divisor_im / denominator_scale,
        );

        let denominator =
            scaled_divisor_re * scaled_divisor_re + scaled_divisor_im * scaled_divisor_im;
        let shift = numerator_exponent - denominator_exponent;

        (
            rescale(
                (scaled_dividend_re * scaled_divisor_re + scaled_dividend_im * scaled_divisor_im)
                    / denominator,
                shift,
            ),
            rescale(
                (scaled_dividend_im * scaled_divisor_re - scaled_dividend_re * scaled_divisor_im)
                    / denominator,
                shift,
            ),
        )
    } else {
        let denominator = divisor_re * divisor_re + divisor_im * divisor_im;
        (
            (dividend_re * divisor_re + dividend_im * divisor_im) / denominator,
            (dividend_im * divisor_re - dividend_re * divisor_im) / denominator,
        )
    };

    if !(re.is_nan() && im.is_nan()) {
        return (re, im);
    }

    if scale == 0.0 && (!dividend_re.is_nan() || !dividend_im.is_nan()) {
        // As in PyTorch/c10, both zero-component signs are ignored.
        return (dividend_re / 0.0, dividend_im / 0.0);
    }

    if (dividend_re.is_infinite() || dividend_im.is_infinite())
        && divisor_re.is_finite()
        && divisor_im.is_finite()
    {
        let (dividend_re_unit, dividend_im_unit) = (
            f64::from(dividend_re.is_infinite()).copysign(dividend_re),
            f64::from(dividend_im.is_infinite()).copysign(dividend_im),
        );

        return (
            f64::INFINITY * (dividend_re_unit * divisor_re + dividend_im_unit * divisor_im),
            f64::INFINITY * (dividend_im_unit * divisor_re - dividend_re_unit * divisor_im),
        );
    }

    if scale.is_infinite() && dividend_re.is_finite() && dividend_im.is_finite() {
        let (divisor_re_unit, divisor_im_unit) = (
            f64::from(divisor_re.is_infinite()).copysign(divisor_re),
            f64::from(divisor_im.is_infinite()).copysign(divisor_im),
        );

        return (
            0.0 * (dividend_re * divisor_re_unit + dividend_im * divisor_im_unit),
            0.0 * (dividend_im * divisor_re_unit - dividend_re * divisor_im_unit),
        );
    }

    (re, im)
}

/// Floor log2 of a finite magnitude; zero uses the neutral scale.
#[inline]
fn exponent(value: f64) -> i32 {
    let bits = value.to_bits();
    let encoded = (bits >> 52) as i32;

    if encoded != 0 {
        encoded - 1023
    } else if bits == 0 {
        0
    } else {
        63 - bits.leading_zeros() as i32 - 1074
    }
}

#[inline]
fn power(exponent: i32) -> f64 {
    if exponent >= -1022 {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (exponent + 1074))
    }
}

/// Exact exponent adjustment until the final subnormal rounding.
#[inline]
fn rescale(value: f64, shift: i32) -> f64 {
    if value == 0.0 {
        return value;
    }

    let old = exponent(value.abs());
    let next = old + shift;

    if next > 1023 {
        return f64::INFINITY.copysign(value);
    }
    if next < -1075 {
        return 0.0f64.copysign(value);
    }

    let significand = value / power(old);
    if next == -1075 {
        return (significand * 0.5) * f64::from_bits(1);
    }

    significand * power(next)
}

/// Operations required by the complex live-layout kernels, monomorphized per pair width.
pub(crate) trait Complex:
    Element
    + Default
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + PartialEq
{
    const ZERO: Self;
    /// The component type, which is also the output of `abs`.
    type Real: Copy;
    fn conj(self) -> Self;
    /// Both components widened to `f64`, exactly.
    fn parts(self) -> (f64, f64);
    /// Both components rounded to the native width, once each.
    fn from_parts(re: f64, im: f64) -> Self;
    /// The real component.
    fn real_part(self) -> Self::Real;
    /// `z / |z|`, zero at zero, in native arithmetic (`sgn`).
    fn sgn(self) -> Self;
    /// Each component times the real `factor` rounded to the native width.
    fn scale_real(self, factor: f64) -> Self;
    /// Each component divided by the real `divisor` rounded to the native width.
    fn div_real(self, divisor: f64) -> Self;
    /// The real component plus `addend` rounded to the native width.
    fn add_real(self, addend: f64) -> Self;
    /// `self / divisor` by c10's scaled (numpy) division in native arithmetic, whose infinite
    /// and zero denominators give NaN or infinity as LibTorch does.
    fn quotient(self, divisor: Self) -> Self;
    /// `exp(z) - 1` as c10's `expm1`, in native arithmetic: its cancellation terms must round as
    /// LibTorch's do for the derivative `grad * (conj(y) + 1)` to agree.
    fn expm1_native(self) -> Self;
    /// LibTorch's scalar complex product, which the derivative formulas of `rsqrt`,
    /// `reciprocal` and `tan` cancel against. LibTorch 2.14's C128 product contracts `a*c - b*d`
    /// and `a*d + b*c` into fused multiply-adds (one rounding after the first product, whose
    /// error survives where the two products are equal); its C64 product rounds every product
    /// (a cancelling real part is an exact zero).
    fn fused_product(self, rhs: Self) -> Self;
    /// `1 - z` as LibTorch's `tanh` backward evaluates `scalar_t{1} - b * b`: the real part
    /// `1 - re`, the imaginary part negated (a zero imaginary part changes sign, where `0 - im`
    /// would not).
    fn one_minus(self) -> Self;
    /// `conj((1 - y) y)` as LibTorch's `sigmoid_backward` scalar body evaluates it, `self = y`:
    /// the compiler contracts the product into `re = fma(d.re, y.re, -(d.im y.im))` and the
    /// conjugated imaginary part `fma(-d.re, y.im, -(d.im y.re))` with `d = 1 - y` (`0 - y.im`
    /// imaginary part); an exactly cancelling imaginary part is `+0`, where negating the
    /// product's gives `-0`.
    fn output_slope_conjugate(self) -> Self;
    /// Principal square root in native component arithmetic.
    fn sqrt_native(self) -> Self;
    /// Complex sine in native component arithmetic.
    fn sin_native(self) -> Self;
    /// Complex cosine in native component arithmetic.
    fn cos_native(self) -> Self;
    /// Complex tangent in native component arithmetic.
    fn tan_native(self) -> Self;
    /// Principal inverse sine in native component arithmetic.
    fn asin_native(self) -> Self;
    /// Inverse cosine with the component width's c10 convention.
    fn acos_native(self) -> Self;
    /// Principal inverse tangent in native component arithmetic.
    fn atan_native(self) -> Self;
    /// Complex hyperbolic sine in native component arithmetic.
    fn sinh_native(self) -> Self;
    /// Complex hyperbolic cosine in native component arithmetic.
    fn cosh_native(self) -> Self;
    /// Complex hyperbolic tangent in native component arithmetic.
    fn tanh_native(self) -> Self;
    /// Principal inverse hyperbolic sine in native component arithmetic.
    fn asinh_native(self) -> Self;
    /// Principal inverse hyperbolic cosine in native component arithmetic.
    fn acosh_native(self) -> Self;
    /// Principal inverse hyperbolic tangent in native component arithmetic.
    fn atanh_native(self) -> Self;
    fn accumulate(self, left: Self, right: Self) -> Self;
    fn reduce(extent: usize, load: impl FnMut(usize) -> Self) -> Self;
}

macro_rules! complex_canonical {
    ($name:ident, $real:ty, $block:ident, $functions:ident, $fused:literal) => {
        impl crate::ops::shared::canonical::CanonicalFloat for $name {
            const ZERO: Self = Self::new(0.0, 0.0);
        }

        impl Complex for $name {
            const ZERO: Self = Self::new(0.0, 0.0);
            type Real = $real;

            #[inline]
            fn parts(self) -> (f64, f64) {
                (f64::from(self.re), f64::from(self.im))
            }

            #[inline]
            fn from_parts(re: f64, im: f64) -> Self {
                Self::new(re as $real, im as $real)
            }

            #[inline]
            fn real_part(self) -> $real {
                self.re
            }

            #[inline]
            fn sgn(self) -> Self {
                let magnitude = self.re.hypot(self.im);
                if magnitude == 0.0 {
                    Self::ZERO
                } else {
                    // c10's `sgn` is the complex quotient `z / (|z| + 0i)`; on the unit-scaled
                    // components its two sums keep the sign of a zero as the naive formula does.
                    let (unit_re, unit_im) = (self.re / magnitude, self.im / magnitude);
                    Self::new(unit_re + unit_im * 0.0, unit_im - unit_re * 0.0)
                }
            }

            #[inline]
            fn scale_real(self, factor: f64) -> Self {
                let factor = factor as $real;
                Self::new(self.re * factor, self.im * factor)
            }

            #[inline]
            fn div_real(self, divisor: f64) -> Self {
                let divisor = divisor as $real;
                Self::new(self.re / divisor, self.im / divisor)
            }

            // Provenance: PyTorch 2.14.0 torch/headeronly/util/complex.h::operator/= (BSD-3); see THIRD-PARTY-NOTICES.md.
            #[inline]
            fn quotient(self, divisor: Self) -> Self {
                let (dividend_re, dividend_im) = (self.re, self.im);
                let (divisor_re, divisor_im) = (divisor.re, divisor.im);

                if divisor_re.abs() >= divisor_im.abs() {
                    if divisor_re.abs() == 0.0 && divisor_im.abs() == 0.0 {
                        // Dividing by zero is a complex infinity or NaN.
                        return Self::new(
                            dividend_re / divisor_re.abs(),
                            dividend_im / divisor_im.abs(),
                        );
                    }

                    let ratio = divisor_im / divisor_re;
                    let scale = 1.0 / (divisor_re + divisor_im * ratio);
                    return Self::new(
                        (dividend_re + dividend_im * ratio) * scale,
                        (dividend_im - dividend_re * ratio) * scale,
                    );
                }

                let ratio = divisor_re / divisor_im;
                let scale = 1.0 / (divisor_im + divisor_re * ratio);
                Self::new(
                    (dividend_re * ratio + dividend_im) * scale,
                    (dividend_im * ratio - dividend_re) * scale,
                )
            }

            // Provenance: PyTorch 2.14.0 c10/util/complex_math.h::expm1 (BSD-3); see THIRD-PARTY-NOTICES.md.
            #[inline]
            fn expm1_native(self) -> Self {
                let half_sine = (self.im / 2.0).sin();
                Self::new(
                    self.re.exp_m1() * self.im.cos() - 2.0 * half_sine * half_sine,
                    self.re.exp() * self.im.sin(),
                )
            }

            #[inline]
            fn add_real(self, addend: f64) -> Self {
                Self::new(self.re + addend as $real, self.im)
            }

            #[inline]
            fn conj(self) -> Self {
                self.conj()
            }

            #[inline]
            fn fused_product(self, rhs: Self) -> Self {
                if $fused {
                    Self::new(
                        self.re.mul_add(rhs.re, -(self.im * rhs.im)),
                        self.re.mul_add(rhs.im, self.im * rhs.re),
                    )
                } else {
                    self * rhs
                }
            }

            #[inline]
            fn one_minus(self) -> Self {
                Self::new(1.0 - self.re, -self.im)
            }

            #[inline]
            fn output_slope_conjugate(self) -> Self {
                let (output_re, output_im) = (self.re, self.im);
                let (difference_re, difference_im) = (1.0 - output_re, 0.0 - output_im);

                Self::new(
                    difference_re.mul_add(output_re, -(difference_im * output_im)),
                    (-difference_re).mul_add(output_im, -(difference_im * output_re)),
                )
            }

            #[inline]
            fn sqrt_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::sqrt(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn sin_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::sin(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn cos_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::cos(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn tan_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::tan(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn asin_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::asin(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn acos_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::acos(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn atan_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::atan(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn sinh_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::sinh(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn cosh_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::cosh(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn tanh_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::tanh(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn asinh_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::asinh(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn acosh_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::acosh(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn atanh_native(self) -> Self {
                let (re, im) = super::complex_functions::$functions::atanh(self.re, self.im);
                Self::new(re, im)
            }

            #[inline]
            fn accumulate(self, left: Self, right: Self) -> Self {
                // One ascending-K pair of FMA chains, real product before imaginary product.
                Self::new(
                    (-left.im).mul_add(right.im, left.re.mul_add(right.re, self.re)),
                    left.im
                        .mul_add(right.re, left.re.mul_add(right.im, self.im)),
                )
            }

            fn reduce(extent: usize, mut load: impl FnMut(usize) -> Self) -> Self {
                use crate::ops::shared::canonical::{reduce_blocks, $block};
                const LANES: usize = $block / 16;

                reduce_blocks((0, extent.div_ceil($block)), |block| {
                    let mut lanes = [Self::new(0.0, 0.0); LANES];
                    let start = block * $block;

                    for index in start..extent.min(start + $block) {
                        let lane = (index - start) % LANES;
                        lanes[lane] += load(index);
                    }

                    let mut width = LANES / 2;
                    while width != 0 {
                        for index in 0..width {
                            lanes[index] += lanes[index + width];
                        }
                        width /= 2;
                    }

                    lanes[0]
                })
            }
        }
    };
}
complex_canonical!(C64, f32, BLOCK, single, false);
complex_canonical!(C128, f64, BLOCK_F64, double, true);
