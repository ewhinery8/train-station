use crate::dtype::{C64, C128, Complex};
use crate::ops::pow::kernels::complex::annex_product;

fn check_annex_recovery<C: Complex>(epsilon: f64) {
    let rounded = annex_product(
        C::from_parts(1.0 + epsilon, 1.0),
        C::from_parts(1.0 - epsilon, 1.0),
    );
    assert_eq!(rounded.parts(), (0.0, 2.0));

    for (left, right, expected_real) in [
        ((f64::INFINITY, f64::NAN), (2.0, 0.0), f64::INFINITY),
        ((f64::NAN, f64::INFINITY), (0.0, 2.0), f64::NEG_INFINITY),
        ((2.0, 0.0), (f64::NEG_INFINITY, f64::NAN), f64::NEG_INFINITY),
    ] {
        let result = annex_product(
            C::from_parts(left.0, left.1),
            C::from_parts(right.0, right.1),
        );
        assert_eq!(result.parts().0, expected_real);
        assert!(result.parts().1.is_nan());
    }

    let partial_nan = annex_product(C::from_parts(f64::INFINITY, 0.0), C::from_parts(0.0, 1.0));
    assert!(partial_nan.parts().0.is_nan());
    assert_eq!(partial_nan.parts().1, f64::INFINITY);
}

#[test]
fn permissive_annex_product_keeps_single_width_rounding_and_recovery() {
    check_annex_recovery::<C64>(f64::from(f32::EPSILON));
}

#[test]
fn permissive_annex_product_keeps_double_width_rounding_and_recovery() {
    check_annex_recovery::<C128>(f64::EPSILON);
}
