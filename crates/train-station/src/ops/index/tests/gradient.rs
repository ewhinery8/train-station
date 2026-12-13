use super::super::IndexSpec;
use crate::BackwardOptions;
use crate::ops::Unfold;
use crate::tensor::Tensor;

use super::super::backward::built_gradients;
use crate::ops::index::tests::{carried, full, grad_bits, range, seeded, stepped, tracked};

#[test]
fn assignment_vjp_zeros_winners_and_sums_broadcasts() {
    let (base, mut result) = carried(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    let value = tracked(&[8.0, 9.0], &[2]);
    result.set_index_(&[range(1, 3)], &value).unwrap();
    seeded(&result, &[1.0, 2.0, 3.0, 4.0, 5.0]);

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 0.0, 4.0, 5.0]
    );
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 3.0]);

    let scalar = Tensor::scalar(3.0f32).unwrap().requires_grad(true).unwrap();
    let (base, mut result) = carried(&[1.0, 2.0, 3.0, 4.0], &[4]);
    result.set_index_(&[range(1, 4)], &scalar).unwrap();
    seeded(&result, &[1.0, 2.0, 3.0, 4.0]);

    assert_eq!(scalar.grad().unwrap().to_vec::<f32>().unwrap(), [9.0]);
    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 0.0, 0.0]
    );

    // A row broadcast down the columns of [:, 1:]: the value gradient sums rows.
    let (base, mut result) = carried(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let row = tracked(&[7.0, 8.0], &[2]);
    result.set_index_(&[full(), range(1, 3)], &row).unwrap();
    seeded(&result, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    assert_eq!(row.grad().unwrap().to_vec::<f32>().unwrap(), [7.0, 9.0]);
    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 0.0, 4.0, 0.0, 0.0]
    );
}

#[test]
fn assignment_vjp_survives_leading_size_one_value_axes() {
    // value [1] onto Index(2): the common `x[i] = tensor([v])`.
    let (base, mut result) = carried(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let value = tracked(&[9.0], &[1]);
    result.set_index_(&[IndexSpec::Index(2)], &value).unwrap();
    seeded(&result, &[1.0, 2.0, 3.0, 4.0]);

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 2.0, 0.0, 4.0]
    );
    assert_eq!(value.grad().unwrap().shape(), &[1]);
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [3.0]);

    // value [1, 1, 2] onto [1:3].
    let (base, mut result) = carried(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let value = tracked(&[8.0, 9.0], &[1, 1, 2]);
    result.set_index_(&[range(1, 3)], &value).unwrap();
    seeded(&result, &[1.0, 2.0, 3.0, 4.0]);

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 0.0, 4.0]
    );
    assert_eq!(value.grad().unwrap().shape(), &[1, 1, 2]);
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 3.0]);

    // value [1, 1] broadcast over [::-1] of three elements.
    let (base, mut result) = carried(&[1.0, 2.0, 3.0], &[3]);
    let value = tracked(&[5.0], &[1, 1]);
    result.set_index_(&[stepped(-1)], &value).unwrap();
    seeded(&result, &[1.0, 2.0, 4.0]);

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 0.0, 0.0]
    );
    assert_eq!(value.grad().unwrap().shape(), &[1, 1]);
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [7.0]);

    // A reversed region gives the value gradient in value order, not parent order.
    let (_base, mut result) = carried(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let value = tracked(&[8.0, 9.0], &[1, 2]);

    result
        .set_index_(
            &[IndexSpec::Slice {
                start: Some(3),
                end: Some(1),
                step: -1,
            }],
            &value,
        )
        .unwrap();

    assert_eq!(result.to_vec::<f32>().unwrap(), [1.0, 2.0, 9.0, 8.0]);
    seeded(&result, &[1.0, 2.0, 4.0, 8.0]);
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [8.0, 4.0]);
}

#[test]
fn offset_and_transposed_seeds_scatter_in_logical_order() {
    let leaf = tracked(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
    let transposed = leaf.transpose(0, 1).unwrap();
    let region = transposed.index(&[range(1, 3), stepped(-1)]).unwrap();
    assert_eq!(region.to_vec::<f32>().unwrap(), [4.0, 1.0, 5.0, 2.0]);
    seeded(&region, &[1.0, 2.0, 3.0, 4.0]);

    // Transposed (row, column) -> leaf (column, row): [4, 1, 5, 2] <- [1, 2, 3, 4].
    assert_eq!(
        leaf.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 2.0, 4.0, 0.0, 1.0, 3.0]
    );

    // A transposed cotangent is read through its own strides.
    leaf.zero_grad().unwrap();
    let region = leaf.index(&[IndexSpec::Index(1), range(0, 2)]).unwrap();
    let seed = Tensor::from_iter([3.0f32, 7.0], &[1, 2]).unwrap();
    let wide = seed.transpose(0, 1).unwrap().reshape(&[2]).unwrap();

    region
        .backward_with(BackwardOptions {
            seed: Some(wide),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        leaf.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 0.0, 0.0, 3.0, 7.0, 0.0]
    );
}

#[test]
fn negative_zero_cotangents_survive_both_gradients() {
    let negative = f32::to_bits(-0.0);
    let base = tracked(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let region = base.index(&[range(1, 3)]).unwrap();
    seeded(&region, &[-0.0, -0.0]);

    assert_eq!(grad_bits(&base), [0, negative, negative, 0]);

    let (base, mut result) = carried(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let value = tracked(&[8.0, 9.0], &[2]);
    result.set_index_(&[range(1, 3)], &value).unwrap();
    seeded(&result, &[-0.0; 4]);

    // Outside the region the base gradient is the cotangent, bit for bit; the
    // overwritten positions are +0. The value gradient is the region cotangent.
    assert_eq!(grad_bits(&base), [negative, 0, 0, negative]);
    assert_eq!(grad_bits(&value), [negative, negative]);
}

#[test]
fn demand_decides_which_gradient_is_built() {
    let zeros = Tensor::zeros(&[3, 4]).unwrap();
    let row = [IndexSpec::Index(1)];

    // Untracked base, tracked value: no base-sized buffer.
    let value = tracked(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let mut out = zeros.clone();

    out.set_index_(&row, &value).unwrap();
    let before = built_gradients();
    seeded(
        &out,
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    );

    assert_eq!(built_gradients(), (before.0, before.1 + 1));
    assert_eq!(
        value.grad().unwrap().to_vec::<f32>().unwrap(),
        [5.0, 6.0, 7.0, 8.0]
    );

    // Tracked base, untracked value: no value gradient.
    let (base, mut out) = carried(&[0.0; 12], &[3, 4]);

    out.set_index_(&row, &Tensor::zeros(&[4]).unwrap()).unwrap();
    let before = built_gradients();
    seeded(
        &out,
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    );

    assert_eq!(built_gradients(), (before.0 + 1, before.1));
    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [
            1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 9.0, 10.0, 11.0, 12.0
        ]
    );

    // Both tracked: both built.
    let (base, mut out) = carried(&[0.0; 12], &[3, 4]);
    let value = tracked(&[1.0, 2.0, 3.0, 4.0], &[4]);

    out.set_index_(&row, &value).unwrap();
    let before = built_gradients();
    seeded(
        &out,
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    );

    assert_eq!(built_gradients(), (before.0 + 1, before.1 + 1));
    assert_eq!(
        value.grad().unwrap().to_vec::<f32>().unwrap(),
        [5.0, 6.0, 7.0, 8.0]
    );
    assert_eq!(base.grad().unwrap().shape(), &[3, 4]);
}

#[test]
fn index_of_an_overlapping_unfold_scatters_add() {
    let base = tracked(&[0.0, 1.0, 2.0, 3.0, 4.0], &[5]);
    let windows = base.unfold(Unfold::new(0, 3, 1)).unwrap();
    let taken = windows.index(&[range(0, 2)]).unwrap();

    taken.sum().unwrap().backward().unwrap();

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 2.0, 2.0, 1.0, 0.0]
    );
}
