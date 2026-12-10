//! Stack: new dimension, Bool and i64 inputs, per-input gradient selection and linear backward time.

pub(super) mod row;

use super::*;
use crate::dtype::Bool;

#[test]
fn stack_inserts_a_dimension_and_preserves_bool_and_i64() {
    let left = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let right = Tensor::from_slice(&[3.0f32, 4.0]).unwrap();
    let stacked = Tensor::stack(&[&left, &right], -1).unwrap();

    assert_eq!(stacked.shape(), &[2, 2]);
    assert_eq!(stacked.to_vec::<f32>().unwrap(), [1.0, 3.0, 2.0, 4.0]);

    let mismatched = Tensor::from_slice(&[1.0f32]).unwrap();
    assert!(matches!(
        Tensor::stack(&[&left, &mismatched], 0),
        Err(error) if error.kind() == ErrorKind::Shape
    ));

    let flags = [
        Tensor::from_bool_slice(&[true, false]).unwrap(),
        Tensor::from_bool_slice(&[false, true]).unwrap(),
    ];
    let bits = Tensor::stack(&[&flags[0], &flags[1]], 0).unwrap();
    assert_eq!(
        bits.to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0), Bool(0), Bool(1)]
    );

    let counts = [
        Tensor::from_slice(&[8i64, 9]).unwrap(),
        Tensor::from_slice(&[10i64, 11]).unwrap(),
    ];
    assert_eq!(
        Tensor::stack(&[&counts[0], &counts[1]], 0)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [8, 9, 10, 11]
    );
}

#[test]
fn empty_inputs_stack_to_a_new_axis() {
    let left = Tensor::zeros(&[0]).unwrap();
    let right = Tensor::zeros(&[0]).unwrap();
    let stacked = Tensor::stack(&[&left, &right], 0).unwrap();
    assert_eq!(stacked.shape(), &[2, 0]);

    let none: &[&Tensor] = &[];
    assert!(Tensor::stack(none, 0).is_err());
}

#[test]
fn stack_gradient_selects_each_input() {
    let left = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[3.0f32, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let loss = Tensor::stack(&[&left, &right], 0).unwrap().sum().unwrap();
    loss.backward().unwrap();

    assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), [1.0, 1.0]);
    assert_eq!(right.grad().unwrap().to_vec::<f32>().unwrap(), [1.0, 1.0]);
}

#[test]
fn stack_records_every_input_past_4096() {
    for count in [4095usize, 4096, 4097] {
        let empty = Tensor::zeros(&[0]).unwrap();
        let refs: Vec<&Tensor> = (0..count).map(|_| &empty).collect();

        assert_eq!(Tensor::stack(&refs, 0).unwrap().shape(), &[count, 0]);

        let inputs: Vec<Tensor> = (0..count)
            .map(|_| {
                Tensor::from_slice(&[1.0f32])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap()
            })
            .collect();
        let refs: Vec<&Tensor> = inputs.iter().collect();
        Tensor::stack(&refs, 0)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        assert!(
            inputs
                .iter()
                .all(|input| { input.grad().unwrap().to_vec::<f32>().unwrap() == [1.0] })
        );
    }

    let repeated = Tensor::from_slice(&[1.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let refs: Vec<&Tensor> = (0..4097).map(|_| &repeated).collect();
    Tensor::stack(&refs, 0)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(repeated.grad().unwrap().to_vec::<f32>().unwrap(), [4097.0]);
}

fn backward_seconds(count: usize) -> f64 {
    let inputs: Vec<Tensor> = (0..count)
        .map(|_| {
            Tensor::from_slice(&[1.0f32])
                .unwrap()
                .requires_grad(true)
                .unwrap()
        })
        .collect();
    let refs: Vec<&Tensor> = inputs.iter().collect();
    let loss = Tensor::stack(&refs, 0).unwrap().sum().unwrap();
    loss.eval().unwrap();

    let start = std::time::Instant::now();
    loss.backward().unwrap();

    start.elapsed().as_secs_f64()
}

#[test]
fn stack_backward_time_grows_linearly_with_the_input_count() {
    // 8x the inputs: the per-input work grows the time about 11x (measured, with the cache
    // misses of a larger graph) and a per-edge scan of the saves about 57x (measured before
    // the cursor). Best of seven removes scheduling noise; the bound sits between the two.
    let best = |count| {
        (0..7)
            .map(|_| backward_seconds(count))
            .fold(f64::MAX, f64::min)
    };

    let (small, large) = (best(1024), best(8192));

    assert!(
        large < small * 28.0,
        "backward of 8192 inputs took {large} s against {small} s for 1024: superlinear"
    );
}
