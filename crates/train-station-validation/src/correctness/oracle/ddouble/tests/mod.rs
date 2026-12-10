use super::{DoubleDouble, sum_dd};

#[test]
fn two_sum_recovers_small_addend() {
    let first = 1.0;
    let second = f64::EPSILON / 2.0;
    let sum = DoubleDouble::two_sum(first, second);

    assert_eq!(sum.value(), first + second);
    assert!(sum.lo().abs() > 0.0 || second == 0.0);
}

#[test]
fn sum_dd_matches_f64_on_tiny() {
    let values = [1.0f64, 2.0, 3.0, 4.0];

    assert_eq!(sum_dd(&values).value(), 10.0);
}
