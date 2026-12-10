//! Requested-input saves and one-sided derivatives for the migrated ops.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use super::super::graph::TrackNode;
use super::super::{BackwardOptions, RequestedInputs, SaveSet, TrackRef};
use crate::error::ErrorKind;
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

fn node(tensor: &Tensor) -> Rc<TrackNode> {
    match tensor.track() {
        Some(TrackRef::Node { node, .. }) => Rc::clone(node),
        _ => unreachable!("recorded derivative node"),
    }
}

fn fingerprint(node: &TrackNode) -> u64 {
    let view = node.demand_save_identity();
    let mut hasher = DefaultHasher::new();
    view.identity().hash(&mut hasher);
    hasher.finish()
}

fn backward(output: &Tensor) {
    output.sum().unwrap().backward().unwrap();
}

#[test]
fn bitset_tail_is_recorded_only_for_requested_plans() {
    let bits = SaveSet::from_bits(40, u32::MAX);
    assert!(!bits.contains(32));
    assert!(!bits.recorded_edge(32, false));
    assert!(bits.recorded_edge(32, true));
    assert!(bits.recorded_edge(0, false));
    assert!(SaveSet::all(40).recorded_edge(32, false));
    assert!(!SaveSet::none(40).recorded_edge(32, true));
}

#[test]
fn ordinal_iterator_is_exact_and_fused() {
    let left = Tensor::scalar(1f32).unwrap().requires_grad(true).unwrap();
    let right = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
    let output = left.add(&right).unwrap();
    let recorded = node(&output);
    let demand = RequestedInputs::from_edges(recorded.edges());
    assert_eq!(demand.len(), 2);
    assert!(!demand.is_empty());
    assert!(demand.contains(0) && demand.contains(1));
    assert!(!demand.contains(32));
    let mut ordinals = demand.ordinals();
    assert_eq!(ordinals.len(), 2);
    assert_eq!(ordinals.next(), Some(0));
    assert_eq!(ordinals.len(), 1);
    assert_eq!(ordinals.next(), Some(1));
    assert_eq!(ordinals.next(), None);
    assert_eq!(ordinals.next(), None);
}

#[test]
fn untracked_inputs_record_no_node() {
    let output = Tensor::scalar(1f32)
        .unwrap()
        .add(&Tensor::scalar(2f32).unwrap())
        .unwrap();
    assert!(output.track().is_none());
    assert_eq!(output.backward().unwrap_err().kind(), ErrorKind::Gradient);
}

#[test]
fn one_sided_add_sub_mul_and_div_match_the_tracked_side() {
    let left = Tensor::from_slice(&[2f32, 3.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[4f32, 5.]).unwrap();
    backward(&left.add(&right).unwrap());
    assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), [1., 1.]);
    assert!(right.grad().is_none());

    let left = Tensor::from_slice(&[2f32, 3.]).unwrap();
    let right = Tensor::from_slice(&[4f32, 5.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    backward(&left.sub(&right).unwrap());
    assert_eq!(right.grad().unwrap().to_vec::<f32>().unwrap(), [-1., -1.]);

    let left = Tensor::from_slice(&[2f32, 3.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[4f32, 5.]).unwrap();
    backward(&left.mul(&right).unwrap());
    assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), [4., 5.]);

    let left = Tensor::from_slice(&[4f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[2f32]).unwrap();
    backward(&left.div(&right).unwrap());
    assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), [0.5]);

    let left = Tensor::from_slice(&[4f32]).unwrap();
    let right = Tensor::from_slice(&[2f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    backward(&left.div(&right).unwrap());
    assert_eq!(right.grad().unwrap().to_vec::<f32>().unwrap(), [-1.]);
}

#[test]
fn duplicate_operand_and_diamond_keep_both_contributions() {
    let value = Tensor::from_slice(&[3f32, -1.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    backward(&value.mul(&value).unwrap());
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [6., -2.]);

    let value = Tensor::from_slice(&[2f32, 3.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let left = Tensor::from_slice(&[4f32, 5.]).unwrap();
    let right = Tensor::from_slice(&[6f32, 7.]).unwrap();
    let mixed = value
        .mul(&left)
        .unwrap()
        .add(&value.mul(&right).unwrap())
        .unwrap();
    backward(&mixed);
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [10., 12.]);
}

#[test]
fn nonfinite_products_are_not_pruned() {
    let value = Tensor::from_slice(&[0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let scale = Tensor::from_slice(&[f32::INFINITY])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    value
        .mul(&scale)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[1f32]).unwrap()),
            retain: false,
        })
        .unwrap();
    assert!(value.grad().unwrap().to_vec::<f32>().unwrap()[0].is_infinite());
    assert_eq!(
        scale.grad().unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
        0f32.to_bits()
    );
}

#[test]
fn broadcast_and_empty_one_sided_shapes_match_inputs() {
    let value = Tensor::from_iter([2f32, 3.], &[2, 1])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let scale = Tensor::from_slice(&[4f32, 5., 6.]).unwrap();
    backward(&value.mul(&scale).unwrap());
    assert_eq!(value.grad().unwrap().shape(), &[2, 1]);
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [15., 15.]);

    let empty = Tensor::zeros(&[0, 3]).unwrap().requires_grad(true).unwrap();
    let ones = Tensor::ones(&[1, 3]).unwrap();
    backward(&empty.add(&ones).unwrap());
    assert_eq!(empty.grad().unwrap().shape(), &[0, 3]);
    assert!(empty.grad().unwrap().to_vec::<f32>().unwrap().is_empty());
}

#[test]
fn scalar_broadcast_div_keeps_both_sides() {
    let left = Tensor::scalar(6f32).unwrap().requires_grad(true).unwrap();
    let right = Tensor::from_iter([2f32, 3., 4., 5., 6., 1.], &[2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = left.div(&right).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::ones(&[2, 3]).unwrap()),
            retain: false,
        })
        .unwrap();
    let values = [2f32, 3., 4., 5., 6., 1.];
    let right_grad = right.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(right_grad.len(), values.len());
    for (actual, divisor) in right_grad.iter().zip(values) {
        let expected = -((6f32 / divisor) / divisor);
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    let left_grad = left.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(left_grad.len(), 1);
    let mut expected = 0f32;
    for divisor in values {
        expected += 1f32 / divisor;
    }
    assert!((left_grad[0] - expected).abs() <= expected.abs() * 1e-6);
}

#[test]
fn right_only_sub_and_div_keep_negative_zero() {
    let left = Tensor::from_slice(&[1f32]).unwrap();
    let right = Tensor::from_slice(&[2f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    left.sub(&right)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[0f32]).unwrap()),
            retain: false,
        })
        .unwrap();
    assert_eq!(
        right.grad().unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
        (-0f32).to_bits()
    );

    let dividend = Tensor::from_slice(&[0f32]).unwrap();
    let divisor = Tensor::from_slice(&[1f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    dividend
        .div(&divisor)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[1f32]).unwrap()),
            retain: false,
        })
        .unwrap();
    assert_eq!(
        divisor.grad().unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
        (-0f32).to_bits()
    );
}

#[test]
fn one_sided_matmul_matches_the_two_sided_component() {
    let vector = Tensor::from_slice(&[1f32, 2., 3.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let matrix = Tensor::from_iter([1f32, 2., 3., 4., 5., 6.], &[3, 2]).unwrap();
    backward(&vector.matmul(&matrix).unwrap());
    assert_eq!(
        vector.grad().unwrap().to_vec::<f32>().unwrap(),
        [3., 7., 11.]
    );
    assert!(matrix.grad().is_none());

    let vector = Tensor::from_slice(&[1f32, 2., 3.]).unwrap();
    let matrix = Tensor::from_iter([1f32, 2., 3., 4., 5., 6.], &[3, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    backward(&vector.matmul(&matrix).unwrap());
    assert_eq!(
        matrix.grad().unwrap().to_vec::<f32>().unwrap(),
        [1., 1., 2., 2., 3., 3.]
    );

    let left = Tensor::from_iter((0..6).map(|value| value as f32), &[1, 2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_iter((0..12).map(|value| value as f32), &[2, 3, 2]).unwrap();
    backward(&left.matmul(&right).unwrap());
    assert_eq!(
        left.grad().unwrap().to_vec::<f32>().unwrap(),
        [14., 22., 30., 14., 22., 30.]
    );

    let vector = Tensor::from_slice(&[1f32, 2., 3.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_iter((1..13).map(|value| value as f32), &[2, 3, 2]).unwrap();
    let output = vector.matmul(&right).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_iter([1f32, 2., 3., 4.], &[2, 2]).unwrap()),
            retain: false,
        })
        .unwrap();
    assert_eq!(
        vector.grad().unwrap().to_vec::<f32>().unwrap(),
        [58., 78., 98.]
    );

    let empty = Tensor::zeros(&[0, 2]).unwrap().requires_grad(true).unwrap();
    let other = Tensor::zeros(&[2, 3]).unwrap();
    let output = empty.matmul(&other).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::zeros(&[0, 3]).unwrap()),
            retain: false,
        })
        .unwrap();
    assert_eq!(empty.grad().unwrap().shape(), &[0, 2]);
}

#[test]
fn demand_identity_distinguishes_one_sided_from_both() {
    let left = Tensor::scalar(1f32).unwrap().requires_grad(true).unwrap();
    let right = Tensor::scalar(2f32).unwrap();
    let one = node(&left.mul(&right).unwrap());
    let both_left = Tensor::scalar(1f32).unwrap().requires_grad(true).unwrap();
    let both_right = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
    let both = node(&both_left.mul(&both_right).unwrap());
    assert_ne!(fingerprint(&one), fingerprint(&both));
    assert_ne!(
        one.demand_save_identity().identity(),
        both.demand_save_identity().identity()
    );
    assert_eq!(one.saved_payload_bytes(), 4);
    assert_eq!(both.saved_payload_bytes(), 8);
}

#[test]
fn constant_payload_lifetime_follows_the_requested_save() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let left = Tensor::from_slice(&[2f32, 3., 4., 5.])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_slice(&[6f32, 7., 8., 9.]).unwrap();
        let weak = Rc::downgrade(right.value());
        let added = left.add(&right).unwrap();
        added.eval().unwrap();
        let live_with_right = runtime.memory_stats().requested_live_bytes();
        let cached_before = runtime.memory_stats().cached_charge();
        drop(right);
        assert!(weak.upgrade().is_none());
        assert!(runtime.memory_stats().requested_live_bytes() < live_with_right);
        assert!(runtime.memory_stats().cached_charge() >= cached_before);
        drop(added);

        let left = Tensor::from_slice(&[2f32, 3., 4., 5.])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_slice(&[6f32, 7., 8., 9.]).unwrap();
        let weak = Rc::downgrade(right.value());
        let product = left.mul(&right).unwrap();
        product.eval().unwrap();
        assert_eq!(node(&product).saved_payload_bytes(), 16);
        drop(right);
        assert!(weak.upgrade().is_some());
        product.sum().unwrap().backward().unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(
            left.grad().unwrap().to_vec::<f32>().unwrap(),
            [6., 7., 8., 9.]
        );
    });
}

#[test]
fn snapshot_of_a_needed_constant_ignores_later_host_writes() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let mut scale = Tensor::from_slice(&[4f32]).unwrap();
        let value = Tensor::from_slice(&[2f32])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let product = value.mul(&scale).unwrap();
        product.eval().unwrap();
        {
            let _guard = super::super::no_grad();
            scale.host_write::<f32, _>(|buf| buf[0] = 9.).unwrap();
        }
        assert_eq!(scale.to_vec::<f32>().unwrap(), [9.]);
        backward(&product);
        assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [4.]);
    });
}

#[test]
fn retained_one_sided_repeat_then_consumed_history_stays_consumed() {
    let value = Tensor::scalar(3f32).unwrap().requires_grad(true).unwrap();
    let scale = Tensor::scalar(4f32).unwrap();
    let loss = value.mul(&scale).unwrap().sum().unwrap();
    loss.backward_with(BackwardOptions {
        seed: None,
        retain: true,
    })
    .unwrap();
    value.zero_grad().unwrap();
    loss.backward().unwrap();
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [4.]);
    assert_eq!(loss.backward().unwrap_err().kind(), ErrorKind::Gradient);
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [4.]);
}

#[test]
fn one_requested_product_does_not_launch_the_other() {
    let runtime = Runtime::builder()
        .dispatch_trace_limit(32)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let left = Tensor::from_slice(&[2f32, 3., 4., 5.])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_slice(&[6f32, 7., 8., 9.]).unwrap();
        let loss = left.mul(&right).unwrap().sum().unwrap();
        loss.eval().unwrap();
        runtime.clear_selected_paths();
        loss.backward().unwrap();
        let pointwise = runtime
            .selected_paths()
            .iter()
            .filter(|path| path.name == "adjoint_pointwise_cpu")
            .count();
        assert_eq!(pointwise, 1);

        let left = Tensor::from_iter([1f32, 2., 3., 4.], &[2, 2])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_iter([1f32, 0., 0., 1.], &[2, 2]).unwrap();
        let output = left.matmul(&right).unwrap();
        output.eval().unwrap();
        runtime.clear_selected_paths();
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter([1f32, 0., 0., 1.], &[2, 2]).unwrap()),
                retain: false,
            })
            .unwrap();
        let products = runtime
            .selected_paths()
            .iter()
            .filter(|path| path.name.starts_with("matmul"))
            .count();
        assert_eq!(products, 1);

        let left = Tensor::from_iter([1f32, 2., 3., 4.], &[2, 2])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_iter([1f32, 0., 0., 1.], &[2, 2])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = left.matmul(&right).unwrap();
        output.eval().unwrap();
        runtime.clear_selected_paths();
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter([1f32, 0., 0., 1.], &[2, 2]).unwrap()),
                retain: false,
            })
            .unwrap();
        let products = runtime
            .selected_paths()
            .iter()
            .filter(|path| path.name.starts_with("matmul"))
            .count();
        assert_eq!(products, 2);
    });
}
