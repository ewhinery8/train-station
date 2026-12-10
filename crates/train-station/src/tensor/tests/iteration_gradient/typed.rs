//! Seeded iteration derivatives in native real and complex precision.

use std::fmt::Debug;
use std::ops::Add;

use crate::dtype::{C64, C128, Element};
use crate::tensor::Tensor;
use crate::{BackwardOptions, GradientOptions};

trait Native: Element + Debug + Add<Output = Self> {
    fn sample(real: f64, imaginary: f64) -> Self;
    fn bits(self) -> (u64, u64);
}

impl Native for f64 {
    fn sample(real: f64, _: f64) -> Self {
        real
    }

    fn bits(self) -> (u64, u64) {
        (self.to_bits(), 0)
    }
}

impl Native for C64 {
    fn sample(real: f64, imaginary: f64) -> Self {
        Self::new(real as f32, imaginary as f32)
    }

    fn bits(self) -> (u64, u64) {
        (u64::from(self.re.to_bits()), u64::from(self.im.to_bits()))
    }
}

impl Native for C128 {
    fn sample(real: f64, imaginary: f64) -> Self {
        Self::new(real, imaginary)
    }

    fn bits(self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
}

fn constant<E: Element>(values: &[E], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn assert_values<E: Native>(tensor: &Tensor, expected: &[E]) {
    assert_eq!(tensor.dtype().identity(), E::descriptor().identity());
    let actual = tensor.to_vec::<E>().unwrap();
    assert_eq!(
        actual.into_iter().map(E::bits).collect::<Vec<_>>(),
        expected.iter().copied().map(E::bits).collect::<Vec<_>>()
    );
}

fn repeated_items<E: Native>() {
    let zero = E::sample(0.0, 0.0);
    let parent = constant(&[zero; 6], &[2, 3]).requires_grad(true).unwrap();
    let item = parent.iter_axis(-1).unwrap().nth(1).unwrap();
    let repeated = parent.iter_axis(1).unwrap().nth(1).unwrap();
    item.retain_grad().unwrap();
    repeated.retain_grad().unwrap();
    let output = Tensor::stack(&[&item, &item, &repeated], 0).unwrap();

    let seeds = [
        E::sample(1.0 + 2f64.powi(-35), -0.25),
        E::sample(-2.0, 0.5),
        E::sample(3.0, 1.25),
        E::sample(4.0, -2.5),
        E::sample(-5.0, 3.0),
        E::sample(6.0, -4.0),
    ];
    let seed = constant(&seeds, &[3, 2]);
    let item_expected = [seeds[0] + seeds[2], seeds[1] + seeds[3]];
    let expected = [
        zero,
        item_expected[0] + seeds[4],
        zero,
        zero,
        item_expected[1] + seeds[5],
        zero,
    ];

    let gradients = Tensor::gradients(
        &[&output],
        &[&parent, &item, &repeated],
        GradientOptions {
            seeds: Some(vec![seed.clone()]),
            create_graph: false,
        },
    )
    .unwrap();

    assert_values(gradients[0].as_ref().unwrap(), &expected);
    assert_values(gradients[1].as_ref().unwrap(), &item_expected);
    assert_values(gradients[2].as_ref().unwrap(), &seeds[4..]);
    assert!(parent.grad().is_none() && item.grad().is_none());

    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
        .unwrap();
    assert_values(&parent.grad().unwrap(), &expected);
    assert_values(&item.grad().unwrap(), &item_expected);
    assert_values(&repeated.grad().unwrap(), &seeds[4..]);

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_values(
        &parent.grad().unwrap(),
        &expected.map(|value| value + value),
    );
    assert_values(
        &item.grad().unwrap(),
        &item_expected.map(|value| value + value),
    );
}

#[test]
fn f64_repeated_items_preserve_seed_precision_requested_and_retained_gradients() {
    repeated_items::<f64>();
}

#[test]
fn c64_repeated_items_preserve_both_seed_components_and_retained_gradients() {
    repeated_items::<C64>();
}

#[test]
fn c128_repeated_items_preserve_component_precision_and_retained_gradients() {
    repeated_items::<C128>();
}

fn empty_axes<E: Native>() {
    let parent = constant::<E>(&[], &[2, 0, 3]).requires_grad(true).unwrap();
    assert_eq!(parent.iter().count(), 0);
    assert_eq!(parent.iter_axis(1).unwrap().count(), 0);

    let item = parent.iter_axis(2).unwrap().nth(1).unwrap();
    item.retain_grad().unwrap();
    assert_eq!(item.shape(), [2, 0]);

    for retain in [true, false] {
        item.backward_with(BackwardOptions {
            seed: Some(constant::<E>(&[], &[2, 0])),
            retain,
        })
        .unwrap();
        let gradient = parent.grad().unwrap();
        assert_eq!(gradient.shape(), [2, 0, 3]);
        assert_values::<E>(&gradient, &[]);
        assert_values::<E>(&item.grad().unwrap(), &[]);
    }
}

#[test]
fn f64_empty_axes_and_empty_item_gradients_keep_the_primal_dtype() {
    empty_axes::<f64>();
}

#[test]
fn complex_empty_axes_and_empty_item_gradients_keep_the_primal_dtype() {
    empty_axes::<C64>();
    empty_axes::<C128>();
}

fn strided_seed<E: Native>() {
    let zero = E::sample(0.0, 0.0);
    let parent = constant(&[zero; 8], &[2, 2, 2])
        .requires_grad(true)
        .unwrap();
    let row = parent.iter_axis(1).unwrap().nth(1).unwrap();

    let seeds = [
        E::sample(1.0 + 2f64.powi(-35), -0.25),
        E::sample(-2.0, 1.5),
        E::sample(3.0, -2.5),
        E::sample(4.0, 0.75),
    ];
    let seed = constant(&seeds, &[2, 2]).transpose(0, 1).unwrap();
    let repeated = parent.iter_axis(1).unwrap().nth(1).unwrap();

    let gradients = Tensor::gradients(
        &[&row, &repeated],
        &[&parent],
        GradientOptions {
            seeds: Some(vec![seed.clone(), seed.clone()]),
            create_graph: false,
        },
    )
    .unwrap();

    let expected = [
        zero, zero, seeds[0], seeds[2], zero, zero, seeds[1], seeds[3],
    ];
    assert_values(
        gradients[0].as_ref().unwrap(),
        &expected.map(|value| value + value),
    );

    row.backward_with(BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();
    assert_values(&parent.grad().unwrap(), &expected);
}

#[test]
fn f64_and_complex_axis_items_accept_noncontiguous_cotangents() {
    strided_seed::<f64>();
    strided_seed::<C64>();
    strided_seed::<C128>();
}

fn flat_item<E: Native>() {
    let zero = E::sample(0.0, 0.0);
    let seed = E::sample(-0.0, -0.0);
    let parent = constant(&[zero; 6], &[2, 3])
        .transpose(0, 1)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let item = parent.iter().nth(3).unwrap();

    item.backward_with(BackwardOptions {
        seed: Some(constant(&[seed], &[])),
        retain: false,
    })
    .unwrap();

    assert_values(
        &parent.grad().unwrap(),
        &[zero, zero, zero, seed, zero, zero],
    );
}

#[test]
fn f64_and_complex_flat_items_use_logical_positions_and_preserve_negative_zero() {
    flat_item::<f64>();
    flat_item::<C64>();
    flat_item::<C128>();
}
