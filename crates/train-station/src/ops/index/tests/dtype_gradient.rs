use std::fmt::Debug;

use crate::BackwardOptions;
use crate::dtype::{Bf16, C64, C128, Element, F16};
use crate::ops::index::backward::built_gradients;
use crate::ops::index::tests::dtype::assert_elements;
use crate::ops::index::tests::{full, range, stepped};
use crate::tensor::Tensor;

fn tensor<T: Element>(values: &[T], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn backward<T: Element>(output: &Tensor, seed: &[T]) {
    output
        .backward_with(BackwardOptions {
            seed: Some(tensor(seed, output.shape())),
            retain: false,
        })
        .unwrap();
}

fn check_view<T: Element, K: Debug + Eq>(make: fn(f32, f32) -> T, bits: fn(T) -> K) {
    let zero = make(0.0, 0.0);
    let leaf = tensor(&[zero; 6], &[2, 3]).requires_grad(true).unwrap();

    let view = leaf
        .transpose(0, 1)
        .unwrap()
        .index(&[range(1, 3), stepped(-1)])
        .unwrap();

    let seeds = [
        make(1.0, -2.0),
        make(3.0, 4.0),
        make(-5.0, 6.0),
        make(7.0, -8.0),
    ];

    backward(&view, &seeds);

    assert_elements(
        &leaf.grad().unwrap(),
        &[zero, seeds[1], seeds[3], zero, seeds[0], seeds[2]],
        bits,
    );

    leaf.zero_grad().unwrap();
    let empty = leaf.index(&[range(1, 1)]).unwrap();
    backward::<T>(&empty, &[]);
    assert_elements(&leaf.grad().unwrap(), &[zero; 6], bits);
}

fn check_assignment<T: Element, K: Debug + Eq>(make: fn(f32, f32) -> T, bits: fn(T) -> K) {
    let zero = make(0.0, 0.0);
    let base = tensor(&[zero; 6], &[2, 3]).requires_grad(true).unwrap();
    let mut output = base.compact().unwrap();
    let value = tensor(&[make(8.0, 9.0), make(10.0, -11.0)], &[1, 1, 2])
        .requires_grad(true)
        .unwrap();

    output.set_index_(&[full(), range(1, 3)], &value).unwrap();

    let seeds = [
        make(1.0, -1.0),
        make(2.0, -2.0),
        make(3.0, -3.0),
        make(4.0, -4.0),
        make(5.0, -5.0),
        make(6.0, -6.0),
    ];

    let seed = tensor(
        &[
            zero, seeds[0], seeds[3], seeds[1], seeds[4], seeds[2], seeds[5], zero,
        ],
        &[8],
    )
    .index(&[range(1, 7)])
    .unwrap()
    .reshape(&[3, 2])
    .unwrap()
    .transpose(0, 1)
    .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_elements(
        &base.grad().unwrap(),
        &[seeds[0], zero, zero, seeds[3], zero, zero],
        bits,
    );

    let gradient = value.grad().unwrap();
    assert_eq!(gradient.shape(), &[1, 1, 2]);
    assert_elements(&gradient, &[make(7.0, -7.0), make(9.0, -9.0)], bits);

    // An empty selection leaves the base gradient intact but still returns a
    // correctly shaped, typed zero for a nonempty broadcast value.
    base.zero_grad().unwrap();
    let mut output = base.compact().unwrap();
    let value = tensor(&[make(8.0, 9.0)], &[1, 1])
        .requires_grad(true)
        .unwrap();

    output.set_index_(&[full(), range(1, 1)], &value).unwrap();
    backward(&output, &seeds);

    assert_elements(&base.grad().unwrap(), &seeds, bits);
    let gradient = value.grad().unwrap();
    assert_eq!(gradient.shape(), &[1, 1]);
    assert_elements(&gradient, &[zero], bits);
}

fn check_demand_and_copy<T: Element, K: Debug + Eq>(make: fn(f32, f32) -> T, bits: fn(T) -> K) {
    let zero = make(0.0, 0.0);
    let negative_zero = make(-0.0, -0.0);
    let value = tensor(&[zero; 2], &[2]).requires_grad(true).unwrap();
    let mut output = tensor(&[zero; 3], &[3]);

    output.set_index_(&[range(1, 3)], &value).unwrap();
    let before = built_gradients();
    backward(&output, &[make(1.0, 2.0), negative_zero, make(3.0, -4.0)]);

    assert_eq!(built_gradients(), (before.0, before.1 + 1));
    assert_elements(
        &value.grad().unwrap(),
        &[negative_zero, make(3.0, -4.0)],
        bits,
    );

    let base = tensor(&[zero; 3], &[3]).requires_grad(true).unwrap();
    let mut output = base.compact().unwrap();
    let value = tensor(&[zero; 2], &[2]);

    output.set_index_(&[range(1, 3)], &value).unwrap();
    let before = built_gradients();
    backward(&output, &[negative_zero; 3]);

    assert_eq!(built_gradients(), (before.0 + 1, before.1));
    assert_elements(&base.grad().unwrap(), &[negative_zero, zero, zero], bits);
}

fn check_gradients<T: Element, K: Debug + Eq>(make: fn(f32, f32) -> T, bits: fn(T) -> K) {
    check_view(make, bits);
    check_assignment(make, bits);
    check_demand_and_copy(make, bits);
}

fn check_singleton_axes<T: Element, K: Debug + Eq>(make: fn(f32, f32) -> T, bits: fn(T) -> K) {
    let zero = make(0.0, 0.0);
    let negative_zero = make(-0.0, -0.0);

    for (region, value_shape) in [
        (&[1][..], &[1][..]),
        (&[1][..], &[][..]),
        (&[1, 1][..], &[1][..]),
        (&[1, 2][..], &[2][..]),
        (&[2][..], &[1, 1, 2][..]),
    ] {
        let count = region.iter().product();
        let base = tensor(&vec![zero; count], region)
            .requires_grad(true)
            .unwrap();
        let value = tensor(&vec![zero; count], value_shape)
            .requires_grad(true)
            .unwrap();
        let mut output = base.compact().unwrap();
        let specs: Vec<_> = region.iter().map(|_| full()).collect();

        output.set_index_(&specs, &value).unwrap();
        backward(&output, &vec![negative_zero; count]);

        assert_elements(&base.grad().unwrap(), &vec![zero; count], bits);
        let gradient = value.grad().unwrap();
        assert_eq!(gradient.shape(), value_shape);
        assert_elements(&gradient, &vec![negative_zero; count], bits);
    }
}

#[test]
fn one_to_one_assignment_gradients_copy_seed_bits_across_singleton_axes() {
    check_singleton_axes(|real, _| real, f32::to_bits);
    check_singleton_axes(|real, _| f64::from(real), f64::to_bits);
    check_singleton_axes(|real, _| F16::from_f32(real), |value| value.0);
    check_singleton_axes(|real, _| Bf16::from_f32(real), |value| value.0);
    check_singleton_axes(C64::new, |value| (value.re.to_bits(), value.im.to_bits()));
    check_singleton_axes(
        |real, imaginary| C128::new(f64::from(real), f64::from(imaginary)),
        |value| (value.re.to_bits(), value.im.to_bits()),
    );
}

#[test]
fn all_differentiable_dtypes_use_typed_index_and_assignment_vjps() {
    check_gradients(|real, _| real, f32::to_bits);
    check_gradients(|real, _| f64::from(real), f64::to_bits);
    check_gradients(|real, _| F16::from_f32(real), |value| value.0);
    check_gradients(|real, _| Bf16::from_f32(real), |value| value.0);
    check_gradients(C64::new, |value| (value.re.to_bits(), value.im.to_bits()));
    check_gradients(
        |real, imaginary| C128::new(f64::from(real), f64::from(imaginary)),
        |value| (value.re.to_bits(), value.im.to_bits()),
    );
}
