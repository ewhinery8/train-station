//! Independent mathematical storage rounding; does not call TS/ATen conversion helpers.

pub(super) fn storage(value: f64, dtype: &str) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }

    let (precision, minimum) = if dtype == "f16" { (11, -24) } else { (8, -133) };
    // Source-bound finite values are normal F64 dyadics. All partial sums are
    // exactly F32-representable by the saved absolute-numerator proof.
    let exponent = ((value.abs().to_bits() >> 52) & 2047) as i32 - 1023;
    let quantum = 2.0f64.powi((exponent - precision + 1).max(minimum));
    (value / quantum).round_ties_even() * quantum
}

pub(super) fn same(expected: f64, actual: f64) -> bool {
    if expected.is_nan() {
        actual.is_nan()
    } else {
        actual == expected
    }
}
