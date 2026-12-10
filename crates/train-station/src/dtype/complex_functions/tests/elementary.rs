//! Independent algebraic and range controls for the permissive elementary implementations.

macro_rules! elementary_checks {
    ($module:ident, $real:ident, $width:ident, $large:expr, $factor:expr, $tail:expr) => {
        mod $module {
            use crate::dtype::complex_functions::$width;

            fn close(actual: $real, expected: $real, ulps: $real) {
                assert!(actual.is_finite() && expected.is_finite());
                assert!(
                    (actual - expected).abs() <= ulps * $real::EPSILON * expected.abs(),
                    "{actual:e} against {expected:e}"
                );
            }

            #[test]
            fn square_root_preserves_branch_sides_and_range_endpoints() {
                for sign in [-1.0, 1.0] {
                    let zero = (0.0 as $real).copysign(sign);
                    let positive = $width::sqrt(4.0, zero);
                    let negative = $width::sqrt(-4.0, zero);
                    assert_eq!(positive.0, 2.0);
                    assert_eq!(positive.1.to_bits(), zero.to_bits());
                    assert_eq!(negative.0.to_bits(), (0.0 as $real).to_bits());
                    assert_eq!(negative.1, (2.0 as $real).copysign(sign));
                    assert_eq!($width::sqrt(3.0, sign * 4.0), (2.0, sign));
                    assert_eq!($width::sqrt(-3.0, sign * 4.0), (1.0, sign * 2.0));
                }

                let tiny = $real::from_bits(1);
                let root = $width::sqrt(tiny, tiny);
                assert!(root.0 > 0.0 && root.1 > 0.0);
                close(root.1 / root.0, (2.0 as $real).sqrt() - 1.0, 8.0);

                let root = $width::sqrt($real::MAX, $real::MAX);
                let scale = $real::MAX.sqrt();
                let real = root.0 / scale;
                let imaginary = root.1 / scale;
                close(real * real - imaginary * imaginary, 1.0, 16.0);
                close(2.0 * real * imaginary, 1.0, 16.0);

                // A subnormal minor result must not round before the factor of two restores it.
                let minor = tiny * scale * 4.0;
                let root = $width::sqrt($real::MAX, minor);
                assert_eq!(root.1.to_bits(), (minor / (2.0 * scale)).to_bits());
            }

            #[test]
            fn exponential_products_keep_finite_components_beyond_scalar_overflow() {
                let magnitude: $real = $large;
                let factor: $real = $factor;
                let value = $width::sin(factor, magnitude);
                assert!(value.0.is_finite() && value.0 > 0.0);
                assert_eq!(value.1, $real::INFINITY);
                let expected = (magnitude + factor.ln() - core::f64::consts::LN_2 as $real).exp();
                close(value.0, expected, 1024.0);

                let zero = $width::sin(-0.0, magnitude);
                assert_eq!(zero.0.to_bits(), (-0.0 as $real).to_bits());
                assert_eq!(zero.1, $real::INFINITY);

                let value = $width::tanh($tail, 0.75);
                let (sine, cosine) = (0.75 as $real).sin_cos();
                assert_eq!(value.0, 1.0);
                close(
                    value.1,
                    4.0 * sine * cosine * (-2.0 as $real * $tail).exp(),
                    8.0,
                );
            }
        }
    };
}

elementary_checks!(single, f32, single, 150.0, 1.0e-30, 40.0);
elementary_checks!(double, f64, double, 1400.0, 1.0e-300, 350.0);
