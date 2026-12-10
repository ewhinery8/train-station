//! Min VJP allocation calls must not grow with the element count.

use crate::tests::Arm;

use crate::gradtrack::BackwardOptions;
use crate::ops::shared::reduction::ReduceOptions;
use crate::tensor::Tensor;

#[test]
fn min_max_vjp_allocation_calls_do_not_grow_with_elements() {
    warm_backward(8);
    warm_backward(64);
    let small = backward_hits(8);
    let large = backward_hits(64);
    let delta = large.abs_diff(small);
    assert_eq!(
        small, large,
        "min VJP allocation calls: 8 elements {small}, 64 elements {large}, delta {delta}"
    );
}

fn warm_backward(elements: usize) {
    run_min_backward(elements);
}

fn backward_hits(elements: usize) -> usize {
    let arm = Arm::new();
    run_min_backward(elements);
    let hits = arm.hits();
    drop(arm);
    hits
}

fn run_min_backward(elements: usize) {
    let values: Vec<f32> = (0..elements).map(|index| (index % 5) as f32).collect();
    let input = Tensor::from_iter(values, &[2, elements / 2])
        .expect("input")
        .requires_grad(true)
        .expect("track");
    let reduced = input
        .min_dims(&ReduceOptions::new([0isize, 1], false))
        .expect("min");

    reduced
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(-1.0f32).expect("seed")),
            ..BackwardOptions::default()
        })
        .expect("backward");
}
