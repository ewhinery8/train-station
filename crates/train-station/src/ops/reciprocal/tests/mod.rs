pub(super) mod fusion;

use super::kernels::cpu::ReciprocalBody;
use crate::BackwardOptions;
use crate::ops::shared::bodies::UnaryBody;
use crate::ops::shared::drivers::fuse_unary_tile;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::tensor::Tensor;

#[test]
fn input_gradient_preserves_signed_zero_nonfinite_and_extent_limits() {
    for (seed, expected) in [
        (0.0f32, Some((-0.0f32).to_bits())),
        (-0.0, Some(0.0f32.to_bits())),
        (f32::INFINITY, Some(f32::NEG_INFINITY.to_bits())),
        (f32::NEG_INFINITY, Some(f32::INFINITY.to_bits())),
        (f32::NAN, None),
    ] {
        let input = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
        input
            .reciprocal()
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(seed).unwrap()),
                ..Default::default()
            })
            .unwrap();
        let actual = input.grad().unwrap().to_vec::<f32>().unwrap()[0];
        if let Some(bits) = expected {
            assert_eq!(actual.to_bits(), bits);
        } else {
            assert!(actual.is_nan());
        }
    }

    for (value, expected) in [
        (f32::INFINITY, (-0.0f32).to_bits()),
        (f32::MAX, (-0.0f32).to_bits()),
        (f32::MIN_POSITIVE, f32::NEG_INFINITY.to_bits()),
    ] {
        let input = Tensor::scalar(value).unwrap().requires_grad(true).unwrap();
        input.reciprocal().unwrap().backward().unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
            expected
        );
    }
}

#[test]
fn reciprocal_of_zero_is_infinity_in_direct_and_fused_tiles() {
    let input = [1.0f32, 2.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    assert_ne!(input.len() % 8, 0);

    // The operation is total (IEEE): `1/0` is `inf` and nothing fails.
    let direct = Tensor::from_slice(&input)
        .unwrap()
        .reciprocal()
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(direct[2], f32::INFINITY);

    let mut out = [42.0f32; 9];
    let body = ReciprocalBody;

    // SAFETY: input and out are exclusive stacks of length 9.
    unsafe {
        fuse_unary_tile::<_, _, F32x1>(
            body,
            Identity,
            input.as_ptr(),
            out.as_mut_ptr(),
            input.len(),
        )
    };

    assert_eq!(out, direct.as_slice());
}

#[test]
fn fusion_applies_both_bodies() {
    #[derive(Clone, Copy)]
    struct Double;
    impl UnaryBody for Double {
        fn apply<L: Lanes>(self, input: L) -> L {
            input.add(input)
        }
    }

    let input = [1.0f32, 2.0, 3.0];
    let mut out = [0.0f32; 3];

    // SAFETY: exclusive stacks of length 3.
    unsafe {
        fuse_unary_tile::<_, _, F32x1>(Double, Double, input.as_ptr(), out.as_mut_ptr(), 3);
    }

    assert_eq!(out, [4.0, 8.0, 12.0]);
}

#[derive(Clone, Copy)]
struct Identity;

impl UnaryBody for Identity {
    fn apply<L: Lanes>(self, input: L) -> L {
        input
    }
}

/// A Bool or an integer converts to F32 in the load (round to nearest even, infinity past the
/// F32 range) and the reciprocal of that value is the result, bit for bit, at every tail length.
#[test]
fn integer_and_bool_input_is_the_reciprocal_of_its_f32_rounding() {
    macro_rules! check {
        ($ty:ty, $values:expr) => {{
            let values: Vec<$ty> = $values;

            for length in 1..=values.len() {
                let input = Tensor::from_slice(&values[..length]).unwrap();
                let output = input.reciprocal().unwrap();
                assert_eq!(output.dtype().identity(), crate::F32_DTYPE.identity());
                let wanted: Vec<u32> = values[..length]
                    .iter()
                    .map(|&value| (1.0 / (value as f32)).to_bits())
                    .collect();
                let actual: Vec<u32> = output
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect();
                assert_eq!(actual, wanted, "{} length {length}", stringify!($ty));
            }
        }};
    }

    check!(i8, vec![0, 1, -1, 2, -128, 127, 3, -7, 100, 0, 5]);
    check!(u8, vec![0, 1, 255, 2, 128, 127, 3, 7, 100, 0, 5]);
    check!(i16, vec![0, 1, -1, i16::MIN, i16::MAX, 3, -7, 1000, 0, 9]);
    check!(u16, vec![0, 1, u16::MAX, 2, 32768, 3, 7, 1000, 0, 9]);
    check!(
        i32,
        vec![
            0,
            1,
            -1,
            i32::MIN,
            i32::MAX,
            16_777_217,
            -16_777_219,
            3,
            0,
            9,
            11
        ]
    );
    check!(
        u32,
        vec![0, 1, u32::MAX, 2, 16_777_217, 3, 7, 1000, 0, 9, 11]
    );
    check!(
        i64,
        vec![
            0,
            1,
            -1,
            i64::MIN,
            i64::MAX,
            (1 << 40) + 1,
            -(1 << 53) - 1,
            3,
            0,
            9
        ]
    );
    check!(
        u64,
        vec![0, 1, u64::MAX, 2, (1 << 63) + 1, 3, 7, 1 << 40, 0, 9]
    );
    check!(
        i128,
        vec![0, 1, -1, i128::MIN, i128::MAX, 3, -7, 1 << 100, 0, 9]
    );
    check!(
        u128,
        vec![0, 1, u128::MAX, 2, 1 << 127, 3, 7, 1 << 100, 0, 9]
    );

    let flags = [false, true, true, false, true, false, false, true, true];
    for length in 1..=flags.len() {
        let output = Tensor::from_bool_slice(&flags[..length])
            .unwrap()
            .reciprocal()
            .unwrap();
        let wanted: Vec<f32> = flags[..length]
            .iter()
            .map(|&flag| 1.0 / f32::from(u8::from(flag)))
            .collect();

        assert_eq!(output.dtype().identity(), crate::F32_DTYPE.identity());
        assert_eq!(
            output.to_vec::<f32>().unwrap(),
            wanted,
            "bool length {length}"
        );
    }
}
