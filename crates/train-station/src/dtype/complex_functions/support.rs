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

//! Constants and scaled exponential products for native complex component arithmetic.

macro_rules! support_items {
    ($real:ident) => {
        const LN_2: $real = core::f64::consts::LN_2 as $real;
        const NAN: $real = $real::NAN;
        const INFINITY: $real = $real::INFINITY;
        const MIN_POSITIVE: $real = $real::MIN_POSITIVE;
        const MAX: $real = $real::MAX;
        const EPSILON: $real = $real::EPSILON;
        const PI: $real = core::f64::consts::PI as $real;
        const FRAC_PI_2: $real = core::f64::consts::FRAC_PI_2 as $real;
        const FRAC_PI_4: $real = core::f64::consts::FRAC_PI_4 as $real;
        const LARGE: $real = 1.0 / EPSILON;

        fn power_of_two(exponent: i32) -> $real {
            (2.0 as $real).powi(exponent)
        }

        /// `exp(magnitude) * (first, second) / 2` above the ordinary exponential range.
        /// A normal significand carries the trig factors before either exponent scale.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/k_exp.c and k_expf.c (BSD-2-Clause).
        fn half_exp_products(magnitude: $real, first: $real, second: $real) -> ($real, $real) {
            let overflow = ($real::MAX_EXP - $real::MIN_EXP + $real::MANTISSA_DIGITS as i32 + 1)
                as $real
                * LN_2;

            if magnitude >= overflow {
                let overflow_product = |factor: $real| {
                    if factor == 0.0 {
                        factor
                    } else {
                        INFINITY.copysign(factor)
                    }
                };
                return (overflow_product(first), overflow_product(second));
            }

            // These reductions keep exp(magnitude - k*ln2) normal throughout the range;
            // the FreeBSD constants minimize the error in exp(k*ln2) relative to 2^k.
            let (reduction, logarithm) = if $real::MANTISSA_DIGITS == 24 {
                (235, 162.889_587_4_f64 as $real)
            } else {
                (1799, 1_246.971_777_827_341_6_f64 as $real)
            };
            let reduced = (magnitude - logarithm).exp();
            let fraction_bits = $real::MANTISSA_DIGITS - 1;
            let fraction_mask = (1 << fraction_bits) - 1;
            let bits = reduced.to_bits();
            let significand =
                $real::from_bits((bits & fraction_mask) | ($real::MAX.to_bits() & !fraction_mask));
            let exponent =
                (bits >> fraction_bits) as i32 - 2 * ($real::MAX_EXP - 1) + reduction - 1;
            let first_scale = power_of_two(exponent / 2);
            let second_scale = power_of_two(exponent - exponent / 2);

            (
                ((first * significand) * first_scale) * second_scale,
                ((second * significand) * first_scale) * second_scale,
            )
        }
    };
}

pub(super) use support_items;
