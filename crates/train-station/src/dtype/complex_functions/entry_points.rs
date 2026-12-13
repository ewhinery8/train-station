//! The public entry points of one component width.

/// The thirteen entry points over `$real`; `$acos_from_asin` selects the C128 `acos` body.
macro_rules! entry_points {
    ($real:ident, $acos_from_asin:literal) => {
        /// `sqrt(re + i im)`.
        pub(in super::super) fn sqrt(re: $real, im: $real) -> ($real, $real) {
            sqrt_pair(re, im)
        }

        /// `sin(re + i im)`.
        pub(in super::super) fn sin(re: $real, im: $real) -> ($real, $real) {
            sin_pair(re, im)
        }

        /// `cos(re + i im) = cosh(-im + i re)`.
        pub(in super::super) fn cos(re: $real, im: $real) -> ($real, $real) {
            cosh_pair(-im, re)
        }

        /// `tan(re + i im)`.
        pub(in super::super) fn tan(re: $real, im: $real) -> ($real, $real) {
            tan_pair(re, im)
        }

        /// `asin(re + i im)`.
        pub(in super::super) fn asin(re: $real, im: $real) -> ($real, $real) {
            asin_pair(re, im)
        }

        /// `acos(re + i im)`. LibTorch's C128 vector body is `(pi/2, 0) - asin(z)` (its
        /// real part cancels near `z = 1` and its imaginary zero is always `+0`); its C64
        /// body is `cacos`.
        pub(in super::super) fn acos(re: $real, im: $real) -> ($real, $real) {
            if $acos_from_asin {
                let (real, imaginary) = asin_pair(re, im);
                return (FRAC_PI_2 - real, 0.0 - imaginary);
            }

            acos_pair(re, im)
        }

        /// `atan(re + i im)`.
        pub(in super::super) fn atan(re: $real, im: $real) -> ($real, $real) {
            atan_pair(re, im)
        }

        /// `sinh(re + i im)`.
        pub(in super::super) fn sinh(re: $real, im: $real) -> ($real, $real) {
            sinh_pair(re, im)
        }

        /// `cosh(re + i im)`.
        pub(in super::super) fn cosh(re: $real, im: $real) -> ($real, $real) {
            cosh_pair(re, im)
        }

        /// `tanh(re + i im)`.
        pub(in super::super) fn tanh(re: $real, im: $real) -> ($real, $real) {
            tanh_pair(re, im)
        }

        /// `asinh(re + i im)`.
        pub(in super::super) fn asinh(re: $real, im: $real) -> ($real, $real) {
            asinh_pair(re, im)
        }

        /// `acosh(re + i im)`.
        pub(in super::super) fn acosh(re: $real, im: $real) -> ($real, $real) {
            acosh_pair(re, im)
        }

        /// `atanh(re + i im)`.
        pub(in super::super) fn atanh(re: $real, im: $real) -> ($real, $real) {
            atanh_pair(re, im)
        }
    };
}

pub(super) use entry_points;
