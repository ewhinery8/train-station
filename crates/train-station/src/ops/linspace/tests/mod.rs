pub(super) mod typed_tests;

use crate::ops::linspace::{Linspace, LinspaceAttributes};
use crate::ops::shared::construction::Construct;
use crate::{
    BF16_DTYPE, Bf16, C128, C128_DTYPE, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, I64_DTYPE, Tensor,
    TensorOptions,
};

#[test]
fn typed_interpolation_rounds_once_and_replays_across_partitions() {
    for dtype in [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE, &F32_DTYPE] {
        for count in [0, 1, 2, 17, 257] {
            let attributes = LinspaceAttributes {
                start: -0.0,
                end: 1.0,
                shape: [count],
                dtype,
            };
            let mut whole = vec![0u64; count];
            let mut split = vec![0u64; count];
            // SAFETY: exclusive aligned buffers cover the complete output partitions.
            unsafe {
                Linspace::write(&attributes, whole.as_mut_ptr().cast(), (0, count)).unwrap();
                Linspace::write(&attributes, split.as_mut_ptr().cast(), (0, count / 2)).unwrap();
                Linspace::write(&attributes, split.as_mut_ptr().cast(), (count / 2, count))
                    .unwrap();
            }

            assert_eq!(whole, split);
            let actual: Vec<_> = whole.into_iter().flat_map(u64::to_ne_bytes).collect();

            for index in 0..count {
                let value = if index == 0 {
                    -0.0
                } else {
                    index as f64 / count.saturating_sub(1).max(1) as f64
                };
                let expected = if dtype == &F64_DTYPE {
                    value.to_ne_bytes().to_vec()
                } else if dtype == &F16_DTYPE {
                    F16::from_f64(value).to_bits().to_ne_bytes().to_vec()
                } else if dtype == &BF16_DTYPE {
                    Bf16::from_f64(value).to_bits().to_ne_bytes().to_vec()
                } else {
                    (value as f32).to_ne_bytes().to_vec()
                };
                let width = dtype.element_stride();
                assert_eq!(&actual[index * width..(index + 1) * width], &expected);
            }
        }
    }
}

#[test]
fn f64_endpoints_retain_bits_before_output_rounding() {
    let start = 1.0 + 2.0f64.powi(-30);
    let end = start + 2.0f64.powi(-28);
    let expected = [start, start + 2.0f64.powi(-29), end];
    let real = Tensor::linspace_with(start, end, 3, TensorOptions::new(&F64_DTYPE))
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert_eq!(real, expected);

    let complex = Tensor::linspace_with(start, end, 3, TensorOptions::new(&C128_DTYPE))
        .unwrap()
        .to_vec::<C128>()
        .unwrap();

    for (actual, expected) in complex.into_iter().zip(expected) {
        assert_eq!(actual.re.to_bits(), expected.to_bits());
        assert_eq!(actual.im.to_bits(), 0);
    }

    let integer = Tensor::linspace_with(
        16_777_217.0,
        16_777_219.0,
        3,
        TensorOptions::new(&I64_DTYPE),
    )
    .unwrap()
    .to_vec::<i64>()
    .unwrap();
    assert_eq!(integer, [16_777_217, 16_777_218, 16_777_219]);

    // These values would double-round to the lower half value through F32.
    for (dtype, value) in [
        (&F16_DTYPE, 1.0 + 2.0f64.powi(-11) + 2.0f64.powi(-25)),
        (&BF16_DTYPE, 1.0 + 2.0f64.powi(-8) + 2.0f64.powi(-25)),
    ] {
        let tensor = Tensor::linspace_with(value, value, 1, TensorOptions::new(dtype)).unwrap();
        if dtype == &F16_DTYPE {
            assert_eq!(tensor.to_vec::<F16>().unwrap(), [F16::from_f64(value)]);
            assert_ne!(F16::from_f64(value), F16::from_f32(value as f32));
        } else {
            assert_eq!(tensor.to_vec::<Bf16>().unwrap(), [Bf16::from_f64(value)]);
            assert_ne!(Bf16::from_f64(value), Bf16::from_f32(value as f32));
        }
    }
}

#[test]
fn f64_interpolation_handles_empty_singleton_signed_zero_and_extreme_endpoints() {
    for (start, end) in [(-f64::MAX, f64::MAX), (f64::MAX, -f64::MAX)] {
        let options = TensorOptions::new(&F64_DTYPE);
        assert!(
            Tensor::linspace_with(start, end, 0, options)
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            Tensor::linspace_with(start, end, 1, options)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            [start]
        );
        assert_eq!(
            Tensor::linspace_with(start, end, 3, options)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            [start, 0.0, end]
        );
    }

    let singleton = Tensor::linspace_with(-0.0, 1.0, 1, TensorOptions::new(&F64_DTYPE))
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert_eq!(singleton[0].to_bits(), (-0.0f64).to_bits());
}

#[test]
fn operation_keys_distinguish_endpoint_bits_below_f32_precision() {
    let attributes = LinspaceAttributes {
        start: 1.0,
        end: 2.0,
        shape: [3],
        dtype: &F64_DTYPE,
    };
    for changed in [
        LinspaceAttributes {
            start: 1.0f64.next_up(),
            ..attributes
        },
        LinspaceAttributes {
            end: 2.0f64.next_up(),
            ..attributes
        },
    ] {
        assert_ne!(Linspace::key(&attributes), Linspace::key(&changed));
    }
}
