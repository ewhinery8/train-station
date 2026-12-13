/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2011 David Schultz <das@FreeBSD.ORG>
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 */
/*-
 * Copyright (c) 2013 Bruce D. Evans
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice unmodified, this list of conditions, and the following
 *    disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
 * IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
 * NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
 * THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

//! Complex `exp`, `log` and their relatives over component pairs, as LibTorch's CPU scalar path
//! (`std::exp`, `std::log`, c10's `log1p`/`expm1`, and ATen's vector `log2`): C99 Annex G
//! special values (signed zeros, infinities, NaN), computed once in `f64` and rounded to the
//! native width by the caller. Pure functions of the two components, so every worker count and
//! layout gives the same bits.
//!
//! Upstream versions and licence notices: see THIRD-PARTY-NOTICES.md at the crate root.

use crate::dtype::Complex;

const LN_2: f64 = std::f64::consts::LN_2;
const LN_10: f64 = std::f64::consts::LN_10;

/// `exp(re + i im)`.
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_cexp.c (BSD-2-Clause), with Annex G zero signs.
fn exp_pair(re: f64, im: f64) -> (f64, f64) {
    if im == 0.0 {
        return (re.exp(), im);
    }

    if !im.is_finite() {
        return if re == f64::NEG_INFINITY {
            (0.0, 0.0f64.copysign(im))
        } else if re == f64::INFINITY {
            (f64::INFINITY, f64::NAN)
        } else {
            (f64::NAN, f64::NAN)
        };
    }

    if re.is_finite() {
        return exp_finite(re, im);
    }

    let magnitude = re.exp();
    let (sine, cosine) = im.sin_cos();

    (magnitude * cosine, magnitude * sine)
}

/// `exp` of a finite pair, retaining finite products beyond the scalar overflow boundary.
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_cexp.c and k_exp.c (BSD-2-Clause).
fn exp_finite(re: f64, im: f64) -> (f64, f64) {
    let (sine, cosine) = im.sin_cos();
    let magnitude_word = (re.to_bits() >> 32) as u32;

    if (0x4086_2e42..=0x4096_b8e4).contains(&magnitude_word) {
        // This reduction keeps the significand normal even when a trig factor is
        // subnormal. Apply both powers of two after that factor has been included.
        let reduced = (re - 1_246.971_777_827_341_6).exp();
        let significand =
            f64::from_bits((reduced.to_bits() & 0x000f_ffff_ffff_ffff) | 0x7fe0_0000_0000_0000);
        let exponent = (reduced.to_bits() >> 52) as i32 - 2046 + 1799;
        let first_scale = f64::from_bits(((1023 + exponent / 2) as u64) << 52);
        let second_scale = f64::from_bits(((1023 + exponent - exponent / 2) as u64) << 52);

        return (
            ((cosine * significand) * first_scale) * second_scale,
            ((sine * significand) * first_scale) * second_scale,
        );
    }

    let magnitude = re.exp();

    (magnitude * cosine, magnitude * sine)
}

/// `log(re + i im)`: `ln |z|` and the principal argument.
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_clog.c (BSD-2-Clause).
fn log_pair(re: f64, im: f64) -> (f64, f64) {
    let argument = im.atan2(re);

    if !re.is_finite() || !im.is_finite() {
        return (re.hypot(im).ln(), argument);
    }

    (
        log_magnitude(re.abs().max(im.abs()), re.abs().min(im.abs())),
        argument,
    )
}

/// `ln hypot(large, small)` for finite `large >= small >= 0`, accurate near the unit circle.
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_clog.c (BSD-2-Clause), using FMA product residuals.
fn log_magnitude(large: f64, small: f64) -> f64 {
    const LN_2_HIGH: f64 = 6.931_471_805_582_987e-1;
    const LN_2_LOW: f64 = 1.646_594_958_289_708_2e-12;
    let large_exponent = (large.to_bits() >> 52) as i32 - 1023;
    let small_exponent = (small.to_bits() >> 52) as i32 - 1023;

    if large == 1.0 {
        if small_exponent < -511 {
            return (small / 2.0) * small;
        }
        return 0.5 * (small * small).ln_1p();
    }

    if large_exponent - small_exponent > 53 || small == 0.0 {
        return large.ln();
    }

    if large_exponent >= 1023 {
        return (large * f64::MIN_POSITIVE)
            .hypot(small * f64::MIN_POSITIVE)
            .ln()
            + 1022.0 * LN_2_LOW
            + 1022.0 * LN_2_HIGH;
    }

    if large_exponent <= -1023 {
        let scale = f64::from_bits(0x7fe0_0000_0000_0000);
        return (large * scale).hypot(small * scale).ln() - 1023.0 * LN_2_LOW - 1023.0 * LN_2_HIGH;
    }

    if large_exponent >= 511 || small_exponent < -458 {
        return large.hypot(small).ln();
    }

    let large_square = large * large;
    let small_square = small * small;
    let large_error = large.mul_add(large, -large_square);
    let small_error = small.mul_add(small, -small_square);
    let (sum, remainder) = two_sum(large_square, small_square);

    if !(0.5..3.0).contains(&sum) {
        return 0.5 * (small_error + large_error + remainder + sum).ln();
    }

    // Briggs-Kahan compensated summation keeps the subtraction of one exact even
    // when it cancels almost three significands of the squared magnitude.
    let (sum, remainder) = two_sum(sum - 1.0, remainder);
    let (large_error, small_error) = two_sum(large_error, small_error);
    let (sum, large_error) = two_sum(sum, large_error);
    let (remainder, small_error) = two_sum(remainder, small_error);
    let (sum, remainder) = two_sum(sum, large_error + remainder);

    0.5 * (small_error + remainder + sum).ln_1p()
}

/// Rounded sum and its exact residual for finite inputs without overflow.
// Provenance: FreeBSD 14.3.0 lib/msun/src/math_private.h::_2sum (Sun permissive notice).
#[inline]
fn two_sum(first: f64, second: f64) -> (f64, f64) {
    let sum = first + second;
    let second_rounded = sum - first;
    let error = (first - (sum - second_rounded)) + (second - second_rounded);

    (sum, error)
}

/// `exp(z)` rounded to the native width.
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_cexp.c via exp_pair (BSD-2-Clause).
pub(crate) fn exp<C: Complex>(value: C) -> C {
    let (re, im) = value.parts();
    let (re, im) = exp_pair(re, im);

    C::from_parts(re, im)
}

/// `exp(ln2 * z)`, the real `ln2` and the product rounded to the native width.
pub(crate) fn exp2<C: Complex>(value: C) -> C {
    exp(value.scale_real(LN_2))
}

/// `exp(z) - 1`: c10's `expm1(x) cos(y) - 2 sin(y/2)^2 + i exp(x) sin(y)` in native arithmetic.
// Provenance: PyTorch 2.14.0 c10/util/complex_math.h::expm1 via expm1_native (BSD-3); see THIRD-PARTY-NOTICES.md.
pub(crate) fn expm1<C: Complex>(value: C) -> C {
    value.expm1_native()
}

/// The natural logarithm rounded to the native width.
// Provenance: FreeBSD 14.3.0 lib/msun/src/s_clog.c via log_pair (BSD-2-Clause).
pub(crate) fn log<C: Complex>(value: C) -> C {
    let (re, im) = value.parts();
    let (re, im) = log_pair(re, im);

    C::from_parts(re, im)
}

/// `log(z)` with each component divided by the real `ln2`, as LibTorch's vectorized `log2`.
// Provenance: PyTorch 2.14.0 aten/src/ATen/cpu/vec/vec256/vec256_complex_double.h::log2 (BSD-3); see THIRD-PARTY-NOTICES.md.
pub(crate) fn log2<C: Complex>(value: C) -> C {
    log(value).div_real(LN_2)
}

/// `log(z)` with each component divided by the real `ln10`, as libstdc++'s `log10`.
pub(crate) fn log10<C: Complex>(value: C) -> C {
    log(value).div_real(LN_10)
}

/// `log(1 + z)` as c10's CPU path: `log(u) * (z / (u - 1))` with `u = 1 + z`, so a small `z`
/// keeps its relative accuracy.
// Provenance: PyTorch 2.14.0 c10/util/complex_math.h::log1p CPU path (BSD-3); see THIRD-PARTY-NOTICES.md.
pub(crate) fn log1p<C: Complex>(value: C) -> C {
    let one = C::from_parts(1.0, 0.0);
    let shifted = value.add_real(1.0);

    if shifted == one {
        return value;
    }

    let logarithm = log(shifted);
    let remainder = shifted - one;

    if remainder == value {
        return logarithm;
    }

    logarithm * value.quotient(remainder)
}

/// `|z|`, the real value in the real component.
pub(crate) fn abs<C: Complex>(value: C) -> C {
    let (re, im) = value.parts();

    C::from_parts(re.hypot(im), 0.0)
}
