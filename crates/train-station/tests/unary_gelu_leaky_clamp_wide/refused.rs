//! Bool, integer and complex dtypes stay refused.

use super::{
    BOOL_DTYPE, C64_DTYPE, C128_DTYPE, ErrorKind, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE,
    Tables, Tensor, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, table_f64,
};

/// Bool, every integer and both complex widths are refused (`Dtype`) by the functional and the
/// in-place forms of both operations, as LibTorch refuses Bool, unsigned and complex and (for
/// `gelu` and `leaky_relu`) every integer.
#[test]
fn integers_bool_and_complex_stay_refused() {
    for dtype in [
        &BOOL_DTYPE,
        &U8_DTYPE,
        &I8_DTYPE,
        &I16_DTYPE,
        &I32_DTYPE,
        &I64_DTYPE,
        &U16_DTYPE,
        &U32_DTYPE,
        &U64_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ] {
        let input = Tensor::from_slice(&[1.0f32, 2.0])
            .unwrap()
            .cast(dtype)
            .unwrap();

        for rows in tables!(table_f64).rows().into_iter().take(3) {
            let label = format!("{} {}", dtype.name(), rows.label);
            let Err(error) = (rows.apply)(&input) else {
                panic!("{label} accepted");
            };

            assert_eq!(error.kind(), ErrorKind::Dtype, "{label}");

            let mut target = input.clone();
            assert_eq!(
                (rows.apply_in_place)(&mut target).expect_err(&label).kind(),
                ErrorKind::Dtype,
                "{label} in place"
            );
        }
    }
}
