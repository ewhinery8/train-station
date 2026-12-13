/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2007 David Schultz <das@FreeBSD.ORG>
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

//! Principal complex square root, with power-of-four scaling at the range boundaries.

macro_rules! sqrt_items {
    ($real:ident) => {
        /// Principal root, including the two sides of the negative real-axis cut.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/s_csqrt.c (BSD-2-Clause),
        // Algorithm 312 (CACM 10, October 1967); adapted to both native component widths.
        fn sqrt_pair(real: $real, imaginary: $real) -> ($real, $real) {
            if real == 0.0 && imaginary == 0.0 {
                return (0.0, imaginary);
            }
            if imaginary.is_infinite() {
                return (INFINITY, imaginary);
            }
            if real.is_nan() {
                return (NAN, NAN);
            }
            if real.is_infinite() {
                let finite_part = if imaginary.is_nan() { NAN } else { 0.0 };
                return if real.is_sign_negative() {
                    (finite_part, INFINITY.copysign(imaginary))
                } else {
                    (INFINITY, finite_part.copysign(imaginary))
                };
            }
            if imaginary.is_nan() {
                return (NAN, NAN);
            }

            sqrt_general(real, imaginary)
        }

        /// Algorithm 312: compute the noncancelling component, then recover its partner
        /// from `2 * root_real * root_imaginary = imaginary`.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/s_csqrt.c (BSD-2-Clause).
        fn sqrt_general(mut real: $real, mut imaginary: $real) -> ($real, $real) {
            let mut scale = 1.0;
            let threshold = MAX / (1.0 + (2.0 as $real).sqrt());

            if real.abs().max(imaginary.abs()) >= threshold {
                // Scaling both components by 1/4 halves the root; `scale` restores it.
                real *= 0.25;
                imaginary *= 0.25;
                scale = 2.0;
            } else if real.abs().max(imaginary.abs()) < MIN_POSITIVE {
                // An even exponent makes the inverse square-root scale exact.
                let shift = 2 * (($real::MANTISSA_DIGITS as i32 + 1) / 2);
                real *= power_of_two(shift);
                imaginary *= power_of_two(shift);
                scale = power_of_two(-shift / 2);
            }

            let larger_root = ((real.abs() + real.hypot(imaginary)) * 0.5).sqrt();
            let smaller_root = (scale * imaginary.abs()) / (2.0 * larger_root);
            let larger_root = scale * larger_root;

            if real >= 0.0 {
                (larger_root, smaller_root.copysign(imaginary))
            } else {
                (smaller_root, larger_root.copysign(imaginary))
            }
        }
    };
}

pub(super) use sqrt_items;
