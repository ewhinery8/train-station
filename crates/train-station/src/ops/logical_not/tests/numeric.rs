use crate::dtype::{Bf16, Bool, C128, F16};
use crate::ops::LogicalNot;
use crate::tensor::Tensor;

#[test]
fn half_truth_matches_numeric_zero_for_every_storage_pattern() {
    let half: Vec<F16> = (0..=u16::MAX).map(F16::from_bits).collect();
    let brain: Vec<Bf16> = (0..=u16::MAX).map(Bf16::from_bits).collect();
    let expected_half: Vec<Bool> = half
        .iter()
        .map(|value| Bool::from_bool(value.to_f32() == 0.0))
        .collect();
    let expected_brain: Vec<Bool> = brain
        .iter()
        .map(|value| Bool::from_bool(value.to_f32() == 0.0))
        .collect();

    assert_eq!(
        Tensor::from_slice(&half)
            .unwrap()
            .apply(LogicalNot)
            .unwrap()
            .to_vec::<Bool>()
            .unwrap(),
        expected_half
    );
    assert_eq!(
        Tensor::from_slice(&brain)
            .unwrap()
            .logical_not()
            .unwrap()
            .to_vec::<Bool>()
            .unwrap(),
        expected_brain
    );
}

#[test]
fn complex_component_grid_and_transpose_use_numeric_truth() {
    let components = [-0.0, 0.0, f64::from_bits(1), -1.0, f64::INFINITY, f64::NAN];
    let values: Vec<C128> = components
        .iter()
        .flat_map(|&real| components.map(|imaginary| C128::new(real, imaginary)))
        .collect();

    let input = Tensor::from_iter(values.iter().copied(), &[6, 6]).unwrap();
    let output = input.transpose(0, 1).unwrap().logical_not().unwrap();
    let expected: Vec<Bool> = (0..6)
        .flat_map(|column| (0..6).map(move |row| (row, column)))
        .map(|(row, column)| {
            Bool::from_bool(
                values[row * 6 + column].re == 0.0 && values[row * 6 + column].im == 0.0,
            )
        })
        .collect();

    assert_eq!(output.to_vec::<Bool>().unwrap(), expected);
}

#[test]
fn wide_integer_high_bits_and_scalar_shape_survive_truth_loads() {
    let signed = Tensor::from_slice(&[0i128, i128::MIN, 1 << 100, i128::MAX]).unwrap();
    let unsigned = Tensor::from_slice(&[0u128, u128::MAX, 1 << 127, 1]).unwrap();

    for input in [signed, unsigned] {
        assert_eq!(
            input.logical_not().unwrap().to_vec::<Bool>().unwrap(),
            [Bool(1), Bool(0), Bool(0), Bool(0)]
        );

        let empty = input.slice(0, crate::SliceRange::new(0, 0)).unwrap();
        assert!(
            empty
                .logical_not()
                .unwrap()
                .to_vec::<Bool>()
                .unwrap()
                .is_empty()
        );
    }

    let scalar = Tensor::scalar(-0.0f64).unwrap().logical_not().unwrap();
    assert_eq!(scalar.shape(), &[]);
    assert_eq!(scalar.to_vec::<Bool>().unwrap(), [Bool(1)]);
}
