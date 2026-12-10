//! Gradients through iterator items and the collection shortcut: acceptance identities,
//! provenance, grad modes and retention.

mod typed;

use std::rc::Rc;

use crate::error::ErrorKind;
use crate::execution::Value;
use crate::gradtrack::{TrackRef, no_grad};
use crate::ops::Unfold;
use crate::tensor::{Tensor, TensorIteratorExt};
use crate::{BackwardOptions, GradientOptions};

pub(in super::super) fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

pub(in super::super) fn constant(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

pub(in super::super) fn ramp(count: usize) -> Vec<f32> {
    (1..=count).map(|value| value as f32).collect()
}

pub(in super::super) fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

pub(in super::super) fn grad(tensor: &Tensor) -> Vec<f32> {
    values(&tensor.grad().unwrap())
}

pub(in super::super) fn base_pointer(tensor: &Tensor) -> *const u8 {
    Value::realize(tensor.value()).unwrap().as_ptr()
}

/// Equal bit for bit, with every NaN equal to every other.
pub(in super::super) fn same_bits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(found, wanted)| {
            (found.is_nan() && wanted.is_nan()) || found.to_bits() == wanted.to_bits()
        })
}

pub(in super::super) fn weighted_sum(stacked: &Tensor, weights: &[f32]) -> Tensor {
    stacked
        .mul(&constant(weights, stacked.shape()))
        .unwrap()
        .sum()
        .unwrap()
}

#[test]
fn overlapping_windows() {
    let x = leaf(&ramp(5), &[5]);
    let windows = x.unfold(Unfold::new(0, 3, 1)).unwrap();
    let sums = windows
        .iter_axis(0)
        .unwrap()
        .map(|row| row.sum())
        .collect_tensor(0)
        .unwrap();
    assert_eq!(values(&sums), [6.0, 9.0, 12.0]);
    sums.sum().unwrap().backward().unwrap();
    assert_eq!(grad(&x), [1.0, 2.0, 3.0, 2.0, 1.0]);

    let y = leaf(&ramp(5), &[5]);
    let elements = y
        .unfold(Unfold::new(0, 3, 1))
        .unwrap()
        .iter()
        .collect_tensor(0);
    elements.unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(grad(&y), [1.0, 2.0, 3.0, 2.0, 1.0]);
}

#[test]
fn expanded_scalar_square_sum() {
    let x = Tensor::scalar(1.5f32).unwrap().requires_grad(true).unwrap();
    let total = x
        .expand(&[3])
        .unwrap()
        .iter()
        .map(|element| element.square())
        .collect_tensor(0)
        .unwrap()
        .sum()
        .unwrap();
    assert_eq!(values(&total), [6.75]);
    total.backward().unwrap();
    assert_eq!(grad(&x), [9.0]);
}

#[test]
fn reverse_filter_zero_scatter() {
    let weights = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let x = leaf(&ramp(6), &[6]);
    let flipped = x.iter().rev().collect_tensor(0).unwrap();
    weighted_sum(&flipped, &weights).backward().unwrap();
    assert_eq!(grad(&x), [60.0, 50.0, 40.0, 30.0, 20.0, 10.0]);

    let x = leaf(&ramp(6), &[6]);
    let even = x
        .iter()
        .enumerate()
        .filter(|(position, _)| position % 2 == 0)
        .map(|(_, element)| element)
        .collect_tensor(0)
        .unwrap();
    assert_eq!(values(&even), [1.0, 3.0, 5.0]);
    weighted_sum(&even, &weights[..3]).backward().unwrap();
    assert_eq!(grad(&x), [10.0, 0.0, 20.0, 0.0, 30.0, 0.0]);
    let omitted: Vec<u32> = grad(&x)
        .iter()
        .skip(1)
        .step_by(2)
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(omitted, [0, 0, 0], "omitted positions are exactly +0");

    let x = leaf(&ramp(6), &[6]);
    let tail = x.iter().rev().take(4).step_by(2).collect_tensor(0).unwrap();
    assert_eq!(values(&tail), [6.0, 4.0]);
    weighted_sum(&tail, &weights[..2]).backward().unwrap();
    assert_eq!(grad(&x), [0.0, 0.0, 0.0, 20.0, 0.0, 10.0]);

    // One item used twice adds both cotangents.
    let x = leaf(&ramp(3), &[3]);
    let once = x.iter().nth(1).unwrap();
    let twice = [once.clone(), x.iter().next().unwrap(), once]
        .into_iter()
        .collect_tensor(0)
        .unwrap();
    weighted_sum(&twice, &[1.0, 2.0, 4.0]).backward().unwrap();
    assert_eq!(grad(&x), [2.0, 5.0, 0.0]);
}

#[test]
fn full_in_order_collect_returns_the_source() {
    let weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = leaf(&ramp(6), &[2, 3]);
    let rebuilt = x.iter_axis(0).unwrap().collect_tensor(0).unwrap();
    assert_eq!(base_pointer(&rebuilt), base_pointer(&x));
    assert_eq!(rebuilt.layout(), x.layout());
    let (
        Some(TrackRef::Leaf { slot, generation }),
        Some(TrackRef::Leaf {
            slot: own,
            generation: own_generation,
        }),
    ) = (rebuilt.track(), x.track())
    else {
        panic!("the rebuilt tensor must be the leaf itself");
    };
    assert!(Rc::ptr_eq(slot, own) && generation == own_generation);
    weighted_sum(&rebuilt, &weights).backward().unwrap();
    assert_eq!(grad(&x), weights);

    // The same tensor through the other axis, and flattened through `iter`.
    let columns = x.iter_axis(1).unwrap().collect_tensor(-1).unwrap();
    assert_eq!(base_pointer(&columns), base_pointer(&x));
    let flat = x.iter().collect_tensor(0).unwrap();
    assert_eq!(flat.shape(), &[6]);
    assert_eq!(base_pointer(&flat), base_pointer(&x));

    let Some(TrackRef::Node { node, .. }) = flat.track() else {
        panic!("a reshaped source carries the reshape edge");
    };
    assert!(matches!(node.edges()[0].track_ref(), TrackRef::Leaf { .. }));
    x.zero_grad().unwrap();
    weighted_sum(&flat, &weights).backward().unwrap();
    assert_eq!(x.grad().unwrap().shape(), &[2, 3]);
    assert_eq!(grad(&x), weights);

    // Anything that is not the identity reconstruction is stacked, with its own gradient.
    let x = leaf(&ramp(6), &[2, 3]);
    let transposed = x.transpose(0, 1).unwrap().iter().collect_tensor(0).unwrap();
    assert_ne!(base_pointer(&transposed), base_pointer(&x));
    assert_eq!(values(&transposed), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    weighted_sum(&transposed, &weights).backward().unwrap();
    assert_eq!(grad(&x), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);

    let x = leaf(&ramp(6), &[2, 3]);
    let across = x.iter_axis(0).unwrap().collect_tensor(1).unwrap();
    assert_eq!(across.shape(), &[3, 2]);
    assert_ne!(base_pointer(&across), base_pointer(&x));
    weighted_sum(&across, &weights).backward().unwrap();
    assert_eq!(grad(&x), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);

    let x = leaf(&ramp(6), &[2, 3]);
    let reversed = x.iter_axis(0).unwrap().rev().collect_tensor(0).unwrap();
    assert_ne!(base_pointer(&reversed), base_pointer(&x));
    weighted_sum(&reversed, &weights).backward().unwrap();
    assert_eq!(grad(&x), [4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);

    let short = x.iter_axis(0).unwrap().take(1).collect_tensor(0).unwrap();
    assert_eq!(short.shape(), &[1, 3]);
}

#[test]
fn transformed_adjacent_sequences() {
    let weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let one = constant(&[1.0], &[]);
    let x = leaf(&ramp(6), &[6]);
    let scaled = x
        .iter()
        .map(|element| element.mul(&one))
        .collect_tensor(0)
        .unwrap();
    assert_ne!(base_pointer(&scaled), base_pointer(&x));
    weighted_sum(&scaled, &weights).backward().unwrap();
    assert_eq!(grad(&x), weights);

    let detached = x
        .iter()
        .map(|element| element.detach())
        .collect_tensor(0)
        .unwrap();
    assert!(detached.track().is_none());
    assert_eq!(values(&detached), ramp(6));

    // Equal values in an adjacent but permuted order, and two iterators over one tensor.
    let x = leaf(&ramp(6), &[6]);
    let items: Vec<Tensor> = x.iter().collect();
    let swapped = [1, 0, 3, 2, 5, 4].map(|at| items[at].clone());
    let swapped = swapped.into_iter().collect_tensor(0).unwrap();
    assert_eq!(values(&swapped), [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]);
    weighted_sum(&swapped, &weights).backward().unwrap();
    assert_eq!(grad(&x), [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]);

    // Positions line up, but the items come from two iterators: not one proven sequence.
    let x = leaf(&ramp(6), &[6]);
    let (left, right): (Vec<Tensor>, Vec<Tensor>) = (x.iter().collect(), x.iter().collect());
    let woven = (0..6).map(|at| if at % 2 == 0 { &left[at] } else { &right[at] });
    let woven = woven.cloned().collect_tensor(0).unwrap();
    assert_eq!(values(&woven), ramp(6));
    assert_ne!(base_pointer(&woven), base_pointer(&x));
    weighted_sum(&woven, &weights).backward().unwrap();
    assert_eq!(grad(&x), weights);

    // A derived tensor collects to its own edge, not to its input's.
    let x = leaf(&ramp(6), &[2, 3]);
    let derived = x.mul(&one).unwrap();
    let back = derived.iter_axis(0).unwrap().collect_tensor(0).unwrap();
    assert_eq!(base_pointer(&back), base_pointer(&derived));
    let (
        Some(TrackRef::Node { node, ordinal }),
        Some(TrackRef::Node {
            node: own,
            ordinal: own_ordinal,
        }),
    ) = (back.track(), derived.track())
    else {
        panic!("a derived source stays a node");
    };
    assert!(Rc::ptr_eq(node, own) && ordinal == own_ordinal);
    weighted_sum(&back, &weights).backward().unwrap();
    assert_eq!(grad(&x), weights);
}

#[test]
fn grad_mode_cases() {
    let x = leaf(&ramp(4), &[2, 2]);
    let quiet: Vec<Tensor> = {
        let _guard = no_grad();
        x.iter_axis(0).unwrap().collect()
    };
    assert!(quiet.iter().all(|item| item.track().is_none()));
    let stacked = quiet.into_iter().collect_tensor(0).unwrap();
    assert!(stacked.track().is_none());
    assert!(matches!(
        stacked.sum().unwrap().backward(),
        Err(error) if error.kind() == ErrorKind::Gradient
    ));
    assert!(x.grad().is_none());

    let recorded: Vec<Tensor> = x.iter_axis(0).unwrap().collect();
    let alias = {
        let _guard = no_grad();
        recorded.into_iter().collect_tensor(0).unwrap()
    };
    assert!(alias.track().is_none());
    assert_eq!(base_pointer(&alias), base_pointer(&x));
    assert_eq!(values(&alias), ramp(4));
}

#[test]
fn consumed_graph_falls_back() {
    let x = leaf(&ramp(6), &[2, 3]);
    let items: Vec<Tensor> = x.iter_axis(0).unwrap().collect();
    let refs: Vec<&Tensor> = items.iter().collect();

    Tensor::stack(&refs, 0)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let again = items.into_iter().collect_tensor(0).unwrap();
    assert_eq!(values(&again), ramp(6));
    assert_ne!(base_pointer(&again), base_pointer(&x));
}

#[test]
fn slab_gradient_with_noncompact_cotangent() {
    let weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = leaf(&ramp(6), &[2, 3]);

    // The stack's cotangent reaches each column as a strided `select` of the stacked gradient.
    let columns = x.iter_axis(1).unwrap().collect_tensor(0).unwrap();
    assert_eq!(columns.shape(), &[3, 2]);
    assert_ne!(base_pointer(&columns), base_pointer(&x));
    weighted_sum(&columns, &weights).backward().unwrap();
    assert_eq!(grad(&x), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);

    let x = leaf(&ramp(24), &[2, 3, 4]);
    let middle = x.iter_axis(1).unwrap().collect_tensor(2).unwrap();
    assert_eq!(middle.shape(), &[2, 4, 3]);
    let w = ramp(24);
    weighted_sum(&middle, &w).backward().unwrap();

    let mut expected = vec![0.0f32; 24];
    for outer in 0..2 {
        for middle in 0..3 {
            for inner in 0..4 {
                expected[(outer * 3 + middle) * 4 + inner] = w[(outer * 4 + inner) * 3 + middle];
            }
        }
    }

    assert_eq!(grad(&x), expected);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn functional_empty_slab_with_overflowing_outer_product() {
    let extent = 1usize << 32;

    for (shape, axis) in [([extent, extent, 1, 0], 2), ([extent, extent, 0, 1], 3)] {
        let parent = leaf(&[], &shape);
        let item = parent.iter_axis(axis).unwrap().next().unwrap();
        assert_eq!(item.shape(), &[extent, extent, 0]);
        let seed = constant(&[], item.shape());

        let wrong_shape = constant(&[], &[extent, 0]);
        let wrong_dtype = Tensor::from_iter(std::iter::empty::<f64>(), item.shape()).unwrap();
        for (seed, kind) in [
            (wrong_shape, ErrorKind::Shape),
            (wrong_dtype, ErrorKind::Dtype),
        ] {
            let error = Tensor::gradients(
                &[&item],
                &[&parent],
                GradientOptions {
                    seeds: Some(vec![seed.clone()]),
                    create_graph: false,
                },
            )
            .unwrap_err();
            assert_eq!(error.kind(), kind);
            assert_eq!(
                item.backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: true,
                })
                .unwrap_err()
                .kind(),
                kind
            );
            assert!(parent.grad().is_none());
        }

        let functional = Tensor::gradients(
            &[&item],
            &[&parent],
            GradientOptions {
                seeds: Some(vec![seed.clone()]),
                create_graph: false,
            },
        )
        .unwrap();
        let gradient = functional[0].as_ref().unwrap();
        assert_eq!(gradient.shape(), parent.shape());
        assert_eq!(gradient.dtype(), parent.dtype());
        assert_eq!(gradient.device(), parent.device());
        assert_eq!(gradient.numel(), 0);
        assert!(values(gradient).is_empty());
        assert!(parent.grad().is_none());

        item.backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();
        let gradient = parent.grad().unwrap();
        assert_eq!(gradient.shape(), parent.shape());
        assert_eq!(gradient.dtype(), parent.dtype());
        assert_eq!(gradient.device(), parent.device());
        assert_eq!(gradient.numel(), 0);
        assert!(values(&gradient).is_empty());
    }
}

#[test]
fn functional_nonempty_slab_preserves_scatter_geometry() {
    let parent = leaf(&ramp(12), &[2, 3, 2]);
    let item = parent.iter_axis(1).unwrap().nth(1).unwrap();
    let seed = constant(&[2.0, -3.0, 5.0, -7.0], &[2, 2]);
    let expected = [0.0, 0.0, 2.0, -3.0, 0.0, 0.0, 0.0, 0.0, 5.0, -7.0, 0.0, 0.0];

    let functional = Tensor::gradients(
        &[&item],
        &[&parent],
        GradientOptions {
            seeds: Some(vec![seed.clone()]),
            create_graph: false,
        },
    )
    .unwrap();
    let gradient = functional[0].as_ref().unwrap();
    assert_eq!(gradient.shape(), parent.shape());
    assert_eq!(gradient.dtype(), parent.dtype());
    assert_eq!(gradient.device(), parent.device());
    assert_eq!(values(gradient), expected);
    assert!(parent.grad().is_none());

    item.backward_with(BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();
    assert_eq!(grad(&parent), expected);
}

#[test]
fn retain_graph_and_retain_grad_with_items() {
    let weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = leaf(&ramp(6), &[2, 3]);
    let items: Vec<Tensor> = x.iter().collect();
    items[4].retain_grad().unwrap();
    let rows = x.iter_axis(0).unwrap().next().unwrap();
    rows.retain_grad().unwrap();
    let refs: Vec<&Tensor> = items.iter().collect();
    let loss = weighted_sum(&Tensor::stack(&refs, 0).unwrap(), &weights);

    let options = BackwardOptions {
        seed: None,
        retain: true,
    };
    loss.backward_with(options.clone()).unwrap();
    assert_eq!(grad(&x), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(values(&items[4].grad().unwrap()), [5.0]);
    loss.backward_with(options).unwrap();
    assert_eq!(grad(&x), [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
    // A retained cotangent accumulates over passes like a leaf gradient.
    assert_eq!(values(&items[4].grad().unwrap()), [10.0]);
    assert!(rows.grad().is_none());
    loss.backward().unwrap();
    assert_eq!(grad(&x), [3.0, 6.0, 9.0, 12.0, 15.0, 18.0]);
    assert_eq!(values(&items[4].grad().unwrap()), [15.0]);
    assert!(matches!(loss.backward(), Err(error) if error.kind() == ErrorKind::Gradient));
}

#[test]
fn identity_collect_preserves_observable_item_gradient() {
    let weights = [2.0, -3.0, 5.0, 7.0, -11.0, 13.0, 17.0, -19.0, 23.0];
    for family in 0..3 {
        let expected_item = match family {
            0 => vec![-11.0],
            1 => vec![7.0, -11.0, 13.0],
            _ => vec![-3.0, -11.0, -19.0],
        };
        for retention_before_collection in [None, Some(true), Some(false)] {
            let mut results = Vec::new();
            for explicit_stack in [true, false] {
                let parent = leaf(&ramp(9), &[3, 3]);
                let items: Vec<_> = match family {
                    0 => parent.iter().collect(),
                    _ => parent.iter_axis(family - 1).unwrap().collect(),
                };
                let middle = items.len() / 2;
                let mut escaped = None;
                let observed = items.into_iter().enumerate().map(|(index, item)| {
                    if index == middle {
                        if retention_before_collection == Some(true) {
                            item.retain_grad().unwrap();
                        }
                        escaped = Some(item.clone());
                    }
                    item
                });

                let axis = if family == 2 { 1 } else { 0 };
                let collected = if explicit_stack {
                    let items: Vec<_> = observed.collect();
                    Tensor::stack(&items.iter().collect::<Vec<_>>(), axis).unwrap()
                } else {
                    observed.collect_tensor(axis).unwrap()
                };

                let escaped = escaped.unwrap();
                if retention_before_collection == Some(false) {
                    escaped.retain_grad().unwrap();
                }

                let seed = constant(&weights, collected.shape());
                let functional = Tensor::gradients(
                    &[&collected],
                    &[&escaped, &parent],
                    GradientOptions {
                        seeds: Some(vec![seed.clone()]),
                        create_graph: false,
                    },
                )
                .unwrap();

                let functional: Vec<_> = functional
                    .iter()
                    .map(|item| values(item.as_ref().unwrap()))
                    .collect();
                assert_eq!(functional, [expected_item.clone(), weights.to_vec()]);
                assert!(parent.grad().is_none() && escaped.grad().is_none());

                let mut passes = Vec::new();
                for pass in 1..=2 {
                    collected
                        .backward_with(BackwardOptions {
                            seed: Some(seed.clone()),
                            retain: true,
                        })
                        .unwrap();
                    assert_eq!(grad(&parent), weights.map(|value| value * pass as f32));
                    if retention_before_collection.is_some() {
                        assert_eq!(
                            grad(&escaped),
                            expected_item
                                .iter()
                                .map(|value| value * pass as f32)
                                .collect::<Vec<_>>()
                        );
                    } else {
                        assert!(escaped.grad().is_none());
                    }
                    passes.push((grad(&parent), escaped.grad().map(|item| values(&item))));
                }
                results.push((functional, passes));
            }
            assert_eq!(results[0], results[1]);
        }
    }
}

#[test]
fn identity_collect_keeps_a_retained_item_without_an_escaped_handle() {
    let parent = leaf(&ramp(3), &[3]);
    let mut retained = None;
    let collected = parent
        .iter()
        .enumerate()
        .map(|(index, item)| {
            if index == 1 {
                item.retain_grad().unwrap();
                let Some(TrackRef::Node { node, .. }) = item.track() else {
                    panic!("tracked item");
                };
                retained = Some(Rc::downgrade(node));
            }
            item
        })
        .collect_tensor(0)
        .unwrap();

    collected
        .backward_with(BackwardOptions {
            seed: Some(constant(&[2.0, -3.0, 5.0], &[3])),
            retain: false,
        })
        .unwrap();
    let node = retained
        .unwrap()
        .upgrade()
        .expect("the stack keeps the item edge");
    assert_eq!(
        values(&Tensor::from_value(node.retained_value(0).unwrap())),
        [-3.0]
    );
    assert_eq!(grad(&parent), [2.0, -3.0, 5.0]);
}

#[test]
fn identity_collect_rechecks_previously_observed_consumed_items() {
    let mut failures = Vec::new();

    for explicit_stack in [true, false] {
        let parent = leaf(&ramp(3), &[3]);
        let mut previous: Option<Tensor> = None;

        let observed = parent.iter().enumerate().map(|(index, item)| {
            if index == 1 {
                previous = Some(item.clone());
            } else if index == 2 {
                previous.take().unwrap().backward().unwrap();
            }
            item
        });

        let collected = if explicit_stack {
            let items: Vec<_> = observed.collect();
            Tensor::stack(&items.iter().collect::<Vec<_>>(), 0).unwrap()
        } else {
            observed.collect_tensor(0).unwrap()
        };

        assert_eq!(values(&collected), ramp(3));
        assert_ne!(base_pointer(&collected), base_pointer(&parent));
        let error = collected
            .backward_with(BackwardOptions {
                seed: Some(constant(&[2.0, -3.0, 5.0], &[3])),
                retain: false,
            })
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Gradient);
        assert_eq!(grad(&parent), [0.0, 1.0, 0.0]);
        failures.push((error.kind(), error.message().to_owned()));
    }

    assert_eq!(failures[0], failures[1]);
}
