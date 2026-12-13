use crate::dtype::{Bf16, Bool, C64, C128, F16};
use crate::ops::LogicalAnd;
use crate::runtime::{CPU_DEVICE, Runtime};
use crate::tensor::Tensor;

fn samples() -> [Tensor; 17] {
    macro_rules! integers {
        ($element:ty) => {
            Tensor::from_slice(&[0, 1, 0, <$element>::MAX, <$element>::MIN]).unwrap()
        };
    }
    [
        Tensor::from_bool_slice(&[false, true, false, true, false]).unwrap(),
        integers!(i8),
        integers!(u8),
        integers!(i16),
        integers!(u16),
        integers!(i32),
        integers!(u32),
        integers!(i64),
        integers!(u64),
        integers!(i128),
        integers!(u128),
        Tensor::from_slice(&[0.0f32, f32::NAN, -0.0, f32::from_bits(1), f32::NEG_INFINITY])
            .unwrap(),
        Tensor::from_slice(&[0.0f64, f64::NAN, -0.0, f64::from_bits(1), f64::NEG_INFINITY])
            .unwrap(),
        Tensor::from_slice(&[
            F16::from_bits(0),
            F16::from_bits(0x7c01),
            F16::from_bits(0x8000),
            F16::from_bits(1),
            F16::from_bits(0xfc00),
        ])
        .unwrap(),
        Tensor::from_slice(&[
            Bf16::from_bits(0),
            Bf16::from_bits(0x7f81),
            Bf16::from_bits(0x8000),
            Bf16::from_bits(1),
            Bf16::from_bits(0xff80),
        ])
        .unwrap(),
        Tensor::from_slice(&[
            C64::new(-0.0, 0.0),
            C64::new(0.0, 1.0),
            C64::new(0.0, -0.0),
            C64::new(f32::NAN, 0.0),
            C64::new(0.0, f32::INFINITY),
        ])
        .unwrap(),
        Tensor::from_slice(&[
            C128::new(-0.0, 0.0),
            C128::new(0.0, 1.0),
            C128::new(0.0, -0.0),
            C128::new(f64::NAN, 0.0),
            C128::new(0.0, f64::INFINITY),
        ])
        .unwrap(),
    ]
}

#[test]
fn every_dtype_pair_loads_truth_without_cast_operations() {
    let mut builder = Runtime::builder();
    for kind in crate::dtype::NumericKind::REGISTRATION {
        builder.register_dtype(*kind.dtype()).unwrap();
    }
    builder.register_device(CPU_DEVICE).unwrap();
    super::super::install_logical_and(&mut builder).unwrap();
    crate::ops::logical_or::install_logical_or(&mut builder).unwrap();
    crate::ops::logical_not::install_logical_not(&mut builder).unwrap();
    let runtime = builder.build().unwrap();

    runtime.enter(|| {
        let samples = samples();
        // The final integer lane is zero only for Bool and unsigned types.
        for (left_index, left) in samples.iter().enumerate() {
            let left_truth = [
                false,
                true,
                false,
                true,
                !matches!(left_index, 0 | 2 | 4 | 6 | 8 | 10),
            ];

            let not = left.logical_not().unwrap();
            assert!(not.track().is_none());
            assert_eq!(
                not.to_vec::<Bool>().unwrap(),
                left_truth.map(|value| Bool::from_bool(!value))
            );
            let empty = left.slice(0, crate::SliceRange::new(0, 0)).unwrap();
            assert!(
                empty
                    .logical_not()
                    .unwrap()
                    .to_vec::<Bool>()
                    .unwrap()
                    .is_empty()
            );

            for (right_index, right) in samples.iter().enumerate() {
                let right_truth = [
                    false,
                    true,
                    false,
                    true,
                    !matches!(right_index, 0 | 2 | 4 | 6 | 8 | 10),
                ];
                let expected_and: Vec<Bool> = left_truth
                    .iter()
                    .zip(right_truth)
                    .map(|(&left, right)| Bool::from_bool(left && right))
                    .collect();
                let expected_or: Vec<Bool> = left_truth
                    .iter()
                    .zip(right_truth)
                    .map(|(&left, right)| Bool::from_bool(left || right))
                    .collect();

                let and = left.apply_inputs(LogicalAnd, &[right]).unwrap();
                assert!(and.track().is_none());
                assert_eq!(
                    and.to_vec::<Bool>().unwrap(),
                    expected_and,
                    "{} & {}",
                    left.dtype().identity().name,
                    right.dtype().identity().name
                );
                assert_eq!(
                    left.logical_or(right).unwrap().to_vec::<Bool>().unwrap(),
                    expected_or
                );

                check_empty_and_scalar(left, right);
            }
        }
    });
}

fn check_empty_and_scalar(left: &Tensor, right: &Tensor) {
    let empty = left.slice(0, crate::SliceRange::new(0, 0)).unwrap();
    let left_scalar = left
        .slice(0, crate::SliceRange::new(0, 1))
        .unwrap()
        .reshape(&[])
        .unwrap();
    let scalar = right
        .slice(0, crate::SliceRange::new(1, 2))
        .unwrap()
        .reshape(&[])
        .unwrap();

    let scalar_not = left_scalar.logical_not().unwrap();
    assert_eq!(scalar_not.shape(), &[]);
    assert_eq!(scalar_not.to_vec::<Bool>().unwrap(), [Bool(1)]);

    let output = empty.logical_and(&scalar).unwrap();
    assert_eq!(output.shape(), &[0]);
    assert!(output.to_vec::<Bool>().unwrap().is_empty());

    assert!(
        empty
            .logical_or(&scalar)
            .unwrap()
            .to_vec::<Bool>()
            .unwrap()
            .is_empty()
    );

    let and = left_scalar.logical_and(&scalar).unwrap();
    let or = left_scalar.logical_or(&scalar).unwrap();

    assert_eq!(and.shape(), &[]);
    assert_eq!(or.shape(), &[]);
    assert_eq!(and.to_vec::<Bool>().unwrap(), [Bool(0)]);
    assert_eq!(or.to_vec::<Bool>().unwrap(), [Bool(1)]);
}

#[test]
fn mixed_dtype_mask_selects_values_without_a_gradient_edge() {
    let left = Tensor::from_slice(&[0.0f32, f32::NAN, -0.0, 1.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[1i128, 1, 0, 1]).unwrap();

    let mask = left.logical_and(&right).unwrap();
    assert!(mask.track().is_none());

    let values = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let other = Tensor::from_slice(&[-1.0f32, -2.0, -3.0, -4.0]).unwrap();

    assert_eq!(
        values
            .where_cond(&mask, &other)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [-1.0, 2.0, -3.0, 4.0]
    );
}
