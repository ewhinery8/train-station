//! Complex inverses from Hull–Fairgrieve–Tang and FreeBSD msun's branch-cut formulas.

// The special-value reductions and atanh formulas are adapted from FreeBSD 14.3.0
// lib/msun/src/catrig.c (BSD-2-Clause):
// https://github.com/freebsd/freebsd-src/blob/release/14.3.0/lib/msun/src/catrig.c
/*-
 * Copyright (c) 2012 Stephen Montgomery-Smith <stephen@FreeBSD.ORG>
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

/// The inverse pair functions over `$real`.
macro_rules! inverse_items {
    ($real:ident) => {
        /// `(Re asin, Re acos, Im asin)` of `x + i y` for finite `x, y >= 0` (Hull, Fairgrieve
        /// and Tang): `A = (R + S) / 2` with `R, S` the distances to `-1` and `1`, `B = x / A`.
        /// Every sum is of terms of one sign, so no component cancels; the small imaginary
        /// part is formed from `y` so its square does not underflow, and the real axis is
        /// exact.
        // Provenance: Hull-Fairgrieve-Tang (1997), DOI 10.1145/275323.275324, mathematical algorithm; see THIRD-PARTY-NOTICES.md.
        fn hull(x: $real, y: $real) -> ($real, $real, $real) {
            if x >= LARGE || y >= LARGE {
                let (big, small) = if x >= y { (x, y) } else { (y, x) };
                let ratio = small / big;
                let modulus = big.ln() + 0.5 * (ratio * ratio).ln_1p();

                return (x.atan2(y), y.atan2(x), modulus + LN_2);
            }

            if y == 0.0 {
                if x <= 1.0 {
                    return (x.asin(), x.acos(), 0.0);
                }
                let excess = x - 1.0;

                return (
                    FRAC_PI_2,
                    0.0,
                    (excess + (excess * (excess + 2.0)).sqrt()).ln_1p(),
                );
            }

            // At either branch point the leading term is sqrt(y); forming y/2 or y^2
            // would lose the smallest subnormal inputs before the square root.
            if x == 1.0 && y < EPSILON * EPSILON / 128.0 {
                let root = y.sqrt();
                return ((1.0 as $real).atan2(root), root.atan2(1.0), root);
            }

            let near = (x + 1.0).hypot(y);
            let far = (x - 1.0).hypot(y);
            let average = 0.5 * (near + far);
            let ratio = x / average;
            let sum = average + x;

            let (asin_real, acos_real) = if ratio <= 0.6417 {
                (ratio.asin(), ratio.acos())
            } else if x < 1.0 {
                let root = (0.5 * sum * (y * (y / (near + x + 1.0)) + (far + (1.0 - x)))).sqrt();
                (x.atan2(root), root.atan2(x))
            } else {
                let root =
                    y * (0.5 * sum * (1.0 / (near + x + 1.0) + 1.0 / (far + (x - 1.0)))).sqrt();
                (x.atan2(root), root.atan2(x))
            };

            let imaginary = if average > 1.5 {
                (average + ((average - 1.0) * (average + 1.0)).sqrt()).ln()
            } else if x < 1.0 {
                let scale = 0.5 * (1.0 / (near + x + 1.0) + 1.0 / (far + (1.0 - x)));
                let root = y * scale.sqrt();
                (root * root + root * (average + 1.0).sqrt()).ln_1p()
            } else {
                let excess = 0.5 * (y * (y / (near + x + 1.0)) + (far + (x - 1.0)));
                (excess + (excess * (average + 1.0)).sqrt()).ln_1p()
            };

            (asin_real, acos_real, imaginary)
        }

        /// `atan2(y, x)` for operands that are not NaN, at least one infinite. The angle is exact
        /// by Annex G, so it comes from constants: platform `atan2` implementations round it
        /// differently.
        fn infinite_atan2(y: $real, x: $real) -> $real {
            let angle = if x == INFINITY {
                if y.is_infinite() { FRAC_PI_4 } else { 0.0 }
            } else if x == -INFINITY {
                if y.is_infinite() { 3.0 * FRAC_PI_4 } else { PI }
            } else {
                FRAC_PI_2
            };

            angle.copysign(y)
        }

        /// Principal inverse hyperbolic sine, preserving the side of either imaginary cut.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/catrig.c::casinh (BSD-2-Clause, notice above).
        fn asinh_pair(re: $real, im: $real) -> ($real, $real) {
            if re.is_nan() || im.is_nan() {
                if re.is_infinite() {
                    return (re, NAN);
                }
                if im.is_infinite() {
                    // Annex G permits either sign here; retain the input real sign.
                    return (INFINITY.copysign(re), NAN);
                }

                return (NAN, if im == 0.0 { im } else { NAN });
            }
            if re.is_infinite() || im.is_infinite() {
                return (INFINITY.copysign(re), infinite_atan2(im, re.abs()));
            }
            if re.abs() < EPSILON.sqrt() / 2.0 && im.abs() < EPSILON.sqrt() / 2.0 {
                return (re, im);
            }

            let (asin_real, _, log_part) = hull(im.abs(), re.abs());

            (log_part.copysign(re), asin_real.copysign(im))
        }

        /// Inverse sine by swapping the components of the inverse hyperbolic sine.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/catrig.c::casin (BSD-2-Clause, notice above).
        fn asin_pair(re: $real, im: $real) -> ($real, $real) {
            let (real, imaginary) = asinh_pair(im, re);
            (imaginary, real)
        }

        /// Inverse cosine without subtracting nearly equal angles on the positive real cut.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/catrig.c::cacos (BSD-2-Clause, notice above).
        fn acos_pair(re: $real, im: $real) -> ($real, $real) {
            if re.is_nan() || im.is_nan() {
                if re.is_infinite() || im.is_infinite() {
                    return (NAN, -INFINITY.copysign(im));
                }

                return (if re == 0.0 { FRAC_PI_2 } else { NAN }, NAN);
            }
            if re.is_infinite() || im.is_infinite() {
                return (infinite_atan2(im.abs(), re), -INFINITY.copysign(im));
            }

            let (_, acos_real, imaginary) = hull(re.abs(), im.abs());
            let real = if re.is_sign_negative() {
                PI - acos_real
            } else {
                acos_real
            };

            (real, -imaginary.copysign(im))
        }

        /// Inverse hyperbolic cosine with nonnegative real part and the input cut side.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/catrig.c::cacosh (BSD-2-Clause, notice above).
        fn acosh_pair(re: $real, im: $real) -> ($real, $real) {
            let (real, imaginary) = acos_pair(re, im);

            if real.is_nan() {
                return (imaginary.abs(), NAN);
            }

            // LibTorch retains the finite angle of acos(0 + i NaN), including NaN's
            // input sign, when rotating onto the imaginary cut.
            (imaginary.abs(), real.copysign(im))
        }

        /// Inverse hyperbolic tangent from its `log1p` and factored `atan2` forms.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/catrig.c::catanh (BSD-2-Clause, notice above).
        fn atanh_pair(re: $real, im: $real) -> ($real, $real) {
            let x = re.abs();
            let y = im.abs();

            if im == 0.0 && x <= 1.0 {
                return (re.atanh(), im);
            }
            if re == 0.0 {
                let angle = if im.is_infinite() {
                    FRAC_PI_2.copysign(im)
                } else {
                    im.atan()
                };
                return (re, angle);
            }
            if re.is_nan() || im.is_nan() {
                if re.is_infinite() || im.is_infinite() {
                    return (
                        (0.0 as $real).copysign(re),
                        if im.is_nan() {
                            NAN
                        } else {
                            FRAC_PI_2.copysign(im)
                        },
                    );
                }

                return (NAN, NAN);
            }
            if x > LARGE || y > LARGE {
                let reciprocal_real = if re.is_infinite() || im.is_infinite() {
                    0.0
                } else if x >= y {
                    let ratio = y / x;
                    (1.0 / x) / (1.0 + ratio * ratio)
                } else {
                    let ratio = x / y;
                    (ratio / y) / (1.0 + ratio * ratio)
                };

                return (reciprocal_real.copysign(re), FRAC_PI_2.copysign(im));
            }
            if x < EPSILON.sqrt() / 2.0 && y < EPSILON.sqrt() / 2.0 {
                return (re, im);
            }

            let real = if x == 1.0 && y < EPSILON {
                0.5 * (LN_2 - y.ln())
            } else {
                let distance = (1.0 - x) * (1.0 - x) + y * y;
                (4.0 * x / distance).ln_1p() / 4.0
            };

            let angle = if x == 1.0 && y < EPSILON * EPSILON {
                // The correction to pi/2 is below its rounding threshold. Some atan2f
                // implementations lose an ULP when y/2 underflows at this branch point.
                FRAC_PI_2
            } else if x == 1.0 {
                (2.0 as $real).atan2(-y)
            } else if y < EPSILON {
                (2.0 * y).atan2((1.0 - x) * (1.0 + x))
            } else {
                (2.0 * y).atan2((1.0 - x) * (1.0 + x) - y * y)
            };

            (real.copysign(re), (0.5 * angle).copysign(im))
        }

        /// Inverse tangent by swapping the components of the inverse hyperbolic tangent.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/catrig.c::catan (BSD-2-Clause, notice above).
        fn atan_pair(re: $real, im: $real) -> ($real, $real) {
            let (real, imaginary) = atanh_pair(im, re);
            (imaginary, real)
        }
    };
}

pub(super) use inverse_items;
