use crate::ops::linspace::{Linspace, LinspaceAttributes};
use crate::ops::shared::construction::Construct;
use crate::{
    C64, C64_DTYPE, C128, C128_DTYPE, ErrorKind, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor,
    TensorOptions, U8_DTYPE,
};

#[test]
fn integral_endpoints_convert_before_interpolation_and_interiors_truncate() {
    macro_rules! check {
        ($element:ty, $dtype:ident, $start:expr, $end:expr, $expected:expr) => {
            assert_eq!(
                Tensor::linspace_with($start, $end, 8, TensorOptions::new(&$dtype))
                    .unwrap()
                    .to_vec::<$element>()
                    .unwrap(),
                $expected
            );
        };
    }
    check!(i8, I8_DTYPE, -3.75, 3.25, [-3, -2, -1, 0, 0, 1, 2, 3]);
    check!(i16, I16_DTYPE, -3.75, 3.25, [-3, -2, -1, 0, 0, 1, 2, 3]);
    check!(i32, I32_DTYPE, -3.75, 3.25, [-3, -2, -1, 0, 0, 1, 2, 3]);
    check!(i64, I64_DTYPE, -3.75, 3.25, [-3, -2, -1, 0, 0, 1, 2, 3]);
    check!(u8, U8_DTYPE, 3.75, 9.25, [3, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn integer_conversion_checks_only_endpoints_the_count_uses() {
    for dtype in [&I8_DTYPE, &U8_DTYPE, &I16_DTYPE, &I32_DTYPE, &I64_DTYPE] {
        assert!(Tensor::linspace_with(f64::MAX, -f64::MAX, 0, TensorOptions::new(dtype)).is_ok());
        assert!(Tensor::linspace_with(3.5, f64::MAX, 1, TensorOptions::new(dtype)).is_ok());
        assert_eq!(
            Tensor::linspace_with(3.5, f64::MAX, 2, TensorOptions::new(dtype))
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Shape
        );
    }

    for (dtype, low, high) in [
        (&I8_DTYPE, -128.0, 128.0),
        (&U8_DTYPE, 0.0, 256.0),
        (&I16_DTYPE, -32768.0, 32768.0),
        (&I32_DTYPE, -2147483648.0, 2147483648.0),
        (&I64_DTYPE, -9223372036854775808.0, 9223372036854775808.0),
    ] {
        assert!(Tensor::linspace_with(low, 0.0, 2, TensorOptions::new(dtype)).is_ok());
        assert!(Tensor::linspace_with(high, 0.0, 2, TensorOptions::new(dtype)).is_err());
    }
}

#[test]
fn complex_interpolation_uses_component_precision_and_no_imaginary_payload() {
    let narrow = Tensor::linspace_with(-2.5, 5.5, 17, TensorOptions::new(&C64_DTYPE))
        .unwrap()
        .to_vec::<C64>()
        .unwrap();
    let wide = Tensor::linspace_with(-2.5, 5.5, 17, TensorOptions::new(&C128_DTYPE))
        .unwrap()
        .to_vec::<C128>()
        .unwrap();

    for index in 0..17 {
        let expected = -2.5 + index as f64 * 0.5;
        assert_eq!(narrow[index].re.to_bits(), (expected as f32).to_bits());
        assert_eq!(wide[index].re.to_bits(), expected.to_bits());
        assert_eq!(narrow[index].im.to_bits(), 0);
        assert_eq!(wide[index].im.to_bits(), 0);
    }

    let singleton = Tensor::linspace_with(-0.0, 1.0, 1, TensorOptions::new(&C64_DTYPE))
        .unwrap()
        .to_vec::<C64>()
        .unwrap();
    assert_eq!(singleton[0].re.to_bits(), (-0.0f32).to_bits());
}

#[test]
fn new_output_dtypes_replay_the_same_bytes_across_disjoint_partitions() {
    for dtype in [
        &I8_DTYPE,
        &U8_DTYPE,
        &I16_DTYPE,
        &I32_DTYPE,
        &I64_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ] {
        for count in [0, 1, 2, 17, 257] {
            let attributes = LinspaceAttributes {
                start: 0.0,
                end: 16.0,
                shape: [count],
                dtype,
            };
            let mut whole = vec![0u128; count];
            let mut split = vec![0u128; count];

            // SAFETY: exclusive aligned storage covers both complete output partitions.
            unsafe {
                Linspace::write(&attributes, whole.as_mut_ptr().cast(), (0, count)).unwrap();
                Linspace::write(&attributes, split.as_mut_ptr().cast(), (0, count / 2)).unwrap();
                Linspace::write(&attributes, split.as_mut_ptr().cast(), (count / 2, count))
                    .unwrap();
            }

            assert_eq!(whole, split, "{}/{count}", dtype.name());
        }
    }
}
