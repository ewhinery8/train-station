//! Critical GradTrack contracts.

pub(super) mod adjoint_memory;
pub(super) mod deferred_tests;
pub(super) mod extension;
pub(super) mod higher_tests;
pub(super) mod requested_tests;
pub(super) mod saved_input;
pub(super) mod sum_to_map;
pub(super) mod work_tests;

use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use super::graph::{Coupler, TrackNode};
use super::{
    BackwardOptions, DifferentiationVTable, SaveRequirements, SaveSet, SavedAttributes, SavedValue,
    TrackRef,
};
use crate::consist::Consist;
use crate::error::ErrorKind;
use crate::gradtrack::differentiation::VjpFn;
use crate::layout::Layout;
use crate::tensor::Tensor;

#[test]
fn diamond_meet_adds_both_legs() {
    let x = Tensor::from_slice(&[2.0f32, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    x.add(&x).unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 2.0]);
}

#[test]
fn vector_matmul_broadcast_reduction() {
    let vector = Tensor::from_slice(&[1.0f32, 2.0, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let matrix = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    vector
        .matmul(&matrix)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(
        vector.grad().unwrap().to_vec::<f32>().unwrap(),
        [3.0, 7.0, 11.0]
    );
    assert_eq!(
        matrix.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    );
}

#[test]
fn batched_matmul_broadcast_reduction() {
    let left = Tensor::from_iter((0..6).map(|value| value as f32), &[1, 2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_iter((0..12).map(|value| value as f32), &[2, 3, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    left.matmul(&right)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    let left_grad = left.grad().unwrap().to_vec::<f32>().unwrap();
    let right_grad = right.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(left_grad, [14.0, 22.0, 30.0, 14.0, 22.0, 30.0]);
    assert_eq!(
        right_grad,
        [3.0, 3.0, 5.0, 5.0, 7.0, 7.0, 3.0, 3.0, 5.0, 5.0, 7.0, 7.0]
    );
}

#[test]
fn retain_keeps_history_set_out_consumes_it() {
    let x = Tensor::from_slice(&[1.5f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let loss = x.square().unwrap().sum().unwrap();

    loss.backward_with(BackwardOptions {
        seed: None,
        retain: true,
    })
    .unwrap();

    assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [3.0]);

    x.zero_grad().unwrap();
    loss.backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [3.0]);

    let consumed = x.square().unwrap().sum().unwrap();
    consumed.backward().unwrap();
    assert_eq!(consumed.backward().unwrap_err().kind(), ErrorKind::Gradient);
}

#[test]
fn bad_order_publishes_no_cars() {
    let leaf = Tensor::scalar(4.0f32).unwrap().requires_grad(true).unwrap();
    let mut loss = leaf.clone();
    attach(&leaf, &mut loss, fail_vjp);

    assert_eq!(loss.backward().unwrap_err().kind(), ErrorKind::Gradient);
    assert!(leaf.grad().is_none());

    let mut panic_loss = leaf.clone();
    attach(&leaf, &mut panic_loss, panic_vjp);

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = panic_loss.backward();
    }));

    assert!(panicked.is_err());
    assert!(leaf.grad().is_none());

    crate::gradtrack::tests::adjoint_memory::panic_after_admission_publishes_nothing();
}

#[test]
fn air_brake_kicks_a_nested_backhaul() {
    let leaf = Tensor::scalar(1.0f32).unwrap().requires_grad(true).unwrap();
    let mut loss = leaf.square().unwrap().sum().unwrap();
    NEST.with(|cell| cell.replace(Some(loss.clone())));
    attach(&leaf, &mut loss, nested_vjp);

    assert_eq!(loss.backward().unwrap_err().kind(), ErrorKind::Gradient);
    assert!(leaf.grad().is_none());

    NEST.with(|cell| cell.replace(None));
}

#[test]
fn drag_of_100000_does_not_climb_the_stack() {
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            let x = Tensor::scalar(1.0f32).unwrap().requires_grad(true).unwrap();
            let zero = Tensor::scalar(0.0f32).unwrap();
            let mut y = x.clone();

            for _ in 0..100_000 {
                y = y.add(&zero).unwrap();
            }

            y.backward().unwrap();
            assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [1.0]);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn set_out_drops_saves_while_loss_lives() {
    let x = Tensor::from_slice(&[2.0f32, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let mid = x.add(&x).unwrap();
    let y = mid.mul(&mid).unwrap();
    let loss = y.sum().unwrap();

    let weak_mid = Rc::downgrade(mid.value());
    drop(mid);
    drop(y);
    assert!(weak_mid.upgrade().is_some());

    loss.backward().unwrap();
    assert!(weak_mid.upgrade().is_none());
    assert_eq!(loss.to_vec::<f32>().unwrap(), [52.0]);

    let mid = x.add(&x).unwrap();
    let y = mid.mul(&mid).unwrap();
    let loss = y.sum().unwrap();
    loss.eval().unwrap();
    let weak_mid = Rc::downgrade(mid.value());
    drop(mid);
    drop(y);

    loss.backward_with(BackwardOptions {
        seed: None,
        retain: true,
    })
    .unwrap();

    assert!(weak_mid.upgrade().is_some());
}

pub(super) fn attach(parent: &Tensor, output: &mut Tensor, vjp: VjpFn) {
    let track = parent.track().expect("parent is tracked");

    let node = TrackNode::new(
        (
            Consist::One([Coupler::from_ref(track, 0)]),
            Consist::Empty,
            1,
        ),
        (
            Box::leak(Box::new(DifferentiationVTable {
                save: SaveRequirements::new(SaveSet::none(1), SaveSet::none(1)),
                edges: SaveSet::all(1),
                vjp,
                can_defer: || false,
                higher: None,
                requested_save: None,
                requested_vjp: None,
            })),
            SavedAttributes::Unit,
        ),
        std::slice::from_ref(output),
    );

    output.set_track(Some(TrackRef::Node { node, ordinal: 0 }));
}

pub(super) fn fail_vjp(
    _attributes: &dyn std::any::Any,
    _saved: &[SavedValue],
    _cotangents: &[Tensor],
) -> Result<Vec<Tensor>, crate::error::TensorError> {
    Err(crate::error::TensorError::new(
        ErrorKind::Gradient,
        "intentional vjp failure",
    ))
}

fn panic_vjp(
    _attributes: &dyn std::any::Any,
    _saved: &[SavedValue],
    _cotangents: &[Tensor],
) -> Result<Vec<Tensor>, crate::error::TensorError> {
    panic!("intentional vjp panic");
}

fn nested_vjp(
    _attributes: &dyn std::any::Any,
    _saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, crate::error::TensorError> {
    NEST.with(|cell| cell.borrow().as_ref().expect("nested root").backward())?;
    Ok(vec![cotangents[0].detach()])
}

thread_local! {
    static NEST: std::cell::RefCell<Option<Tensor>> = const { std::cell::RefCell::new(None) };
}

#[test]
fn vector_batched_matmul_restores_inner_axis() {
    let left = Tensor::from_slice(&[1f32, 2., 3.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_iter((1..13).map(|value| value as f32), &[2, 3, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = left.matmul(&right).unwrap();
    let seed = Tensor::from_iter([1f32, 2., 3., 4.], &[2, 2]).unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    // LibTorch 2.14 CPU oracle with a nonuniform explicit seed.
    assert_eq!(
        left.grad().unwrap().to_vec::<f32>().unwrap(),
        [58., 78., 98.]
    );
    assert_eq!(
        right.grad().unwrap().to_vec::<f32>().unwrap(),
        [1., 2., 2., 4., 3., 6., 3., 4., 6., 8., 9., 12.]
    );
}

#[test]
fn equal_layout_views_still_have_distinct_adjoints() {
    let leaf = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
    let expanded = leaf.expand(&[2, 2]).unwrap();
    expanded.retain_grad().unwrap();
    let transposed = expanded.transpose(0, 1).unwrap();
    let seed = Tensor::from_iter([1f32, 2., 3., 4.], &[2, 2]).unwrap();

    transposed
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        expanded.grad().unwrap().to_vec::<f32>().unwrap(),
        [1., 3., 2., 4.]
    );
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [10.]);
}

#[test]
fn leaf_mutation_rejects_before_evaluation() {
    let source = Tensor::scalar(3f32).unwrap();
    let mut leaf = source.square().unwrap().requires_grad(true).unwrap();
    let other = source.square().unwrap();

    assert_eq!(leaf.add_(&other).unwrap_err().kind(), ErrorKind::Gradient);
    assert!(!leaf.value().is_ready());
    assert!(!other.value().is_ready());
    assert_eq!(leaf.fill_(0.).unwrap_err().kind(), ErrorKind::Gradient);
    assert!(!leaf.value().is_ready());
}

#[test]
fn leaf_seed_is_ready_and_owner_checked_before_publication() {
    let leaf = Tensor::scalar(3f32).unwrap().requires_grad(true).unwrap();
    let seed = Tensor::scalar(2f32).unwrap().square().unwrap();

    leaf.backward_with(BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();

    assert!(leaf.grad().unwrap().value().is_ready());
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [4.]);

    let foreign = leaf
        .value()
        .runtime()
        .fork()
        .enter(|| Tensor::scalar(1f32).unwrap());

    assert_eq!(
        leaf.backward_with(BackwardOptions {
            seed: Some(foreign),
            retain: false
        })
        .unwrap_err()
        .kind(),
        ErrorKind::Execution
    );
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [4.]);
}

#[test]
fn retained_pass_shares_saves_and_consumed_history_stays_consumed() {
    let leaf = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
    let output = leaf.square().unwrap();

    let TrackRef::Node { node, .. } = output.track().unwrap() else {
        unreachable!()
    };

    let first = node.pick_up(true).unwrap();
    let second = node.pick_up(true).unwrap();
    assert!(std::ptr::eq(first.values(), second.values()));
    drop((first, second));

    output.backward().unwrap();
    assert_eq!(
        output
            .backward_with(BackwardOptions {
                seed: None,
                retain: true
            })
            .unwrap_err()
            .kind(),
        ErrorKind::Gradient
    );
}

#[test]
fn save_masks_and_origins_do_not_truncate_large_arities() {
    assert!(SaveSet::all(300).contains(299));
    assert!(!SaveSet::from_bits(300, u32::MAX).contains(32));
    assert_eq!(super::SavedOrigin::input(100_000).ordinal(), 100_000);
}

#[test]
fn common_arity_lists_stay_inline() {
    assert!(size_of::<Layout>() <= 256);
    assert!(size_of::<Tensor>() < size_of::<Layout>());
    assert!(size_of::<TrackNode>() <= 512);
    assert!(size_of::<Consist<Coupler>>() <= 256);

    let empty = Consist::<u8>::from_vec(Vec::new());
    let one = Consist::from_vec(vec![1u8]);
    let two = Consist::from_vec(vec![1u8, 2]);
    let three = Consist::from_vec(vec![1u8, 2, 3]);
    let four = Consist::from_vec(vec![1u8, 2, 3, 4]);

    assert!(matches!(empty, Consist::Empty));
    assert!(matches!(one, Consist::One(_)));
    assert!(matches!(two, Consist::Two(_)));
    assert!(matches!(three, Consist::Three(_)));
    assert!(matches!(four, Consist::Four(_)));
    assert!(matches!(
        Consist::from_vec(vec![1u8, 2, 3, 4, 5]),
        Consist::DoubleOver(_)
    ));

    let leaf = Tensor::scalar(1.0f32).unwrap().requires_grad(true).unwrap();
    let binary = leaf.add(&leaf).unwrap();
    let TrackRef::Node { node, .. } = binary.track().unwrap() else {
        unreachable!()
    };
    assert_eq!(node.edges().len(), 2);
    assert!(node.edges_are_inline());
    assert_eq!(node.saved_len(), 2);

    let unary = leaf.square().unwrap();
    let TrackRef::Node { node, .. } = unary.track().unwrap() else {
        unreachable!()
    };
    assert_eq!(node.edges().len(), 1);
    assert!(node.edges_are_inline());
    assert_eq!(node.saved_len(), 1);

    let viewed = leaf.reshape(&[1]).unwrap();
    let TrackRef::Node { node, .. } = viewed.track().unwrap() else {
        unreachable!()
    };
    assert_eq!(node.edges().len(), 1);
    assert!(node.edges_are_inline());
    assert_eq!(node.saved_len(), 1);

    let weight = leaf.reshape(&[1, 1]).unwrap();
    let ternary = viewed.linear(&weight, Some(&viewed)).unwrap();
    let TrackRef::Node { node, .. } = ternary.track().unwrap() else {
        unreachable!()
    };
    assert_eq!(node.edges().len(), 3);
    assert!(node.edges_are_inline());
}

#[test]
fn blue_flag_blocks_the_host_write() {
    use super::no_grad;

    let mut leaf = Tensor::from_slice(&[1.0f32, 2.0, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let reader = leaf.host_read::<f32>().unwrap();
    let snapshot = reader.as_slice().to_vec();
    let base = leaf.clone();
    let viewed = leaf.reshape(&[3]).unwrap();

    let gen_before = match leaf.track().unwrap() {
        TrackRef::Leaf { generation, .. } => *generation,
        TrackRef::Node { .. } => unreachable!(),
    };

    let _guard = no_grad();

    let TrackRef::Leaf { slot, .. } = leaf.track().unwrap() else {
        unreachable!()
    };

    slot.publish(Rc::clone(leaf.value()));
    assert!(slot.grad_value().is_some());

    assert_eq!(
        leaf.try_write::<f32, _>(|_| ()).unwrap_err().kind(),
        ErrorKind::Allocation
    );
    assert!(Rc::ptr_eq(leaf.grad().unwrap().value(), base.value()));

    assert_eq!(
        match leaf.track().unwrap() {
            TrackRef::Leaf { generation, .. } => *generation,
            TrackRef::Node { .. } => unreachable!(),
        },
        gen_before
    );

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        leaf.host_write::<f32, _>(|buf| {
            buf[0] = 9.0;
            panic!("blue flag must still bump");
        })
        .unwrap();
    }));
    assert!(panicked.is_err());

    let gen_after = match leaf.track().unwrap() {
        TrackRef::Leaf { generation, .. } => *generation,
        TrackRef::Node { .. } => unreachable!(),
    };

    assert_eq!(gen_after, gen_before + 1);

    let TrackRef::Leaf { slot, .. } = leaf.track().unwrap() else {
        unreachable!()
    };
    assert!(Rc::ptr_eq(&slot.grad_value().unwrap(), base.value()));
    assert_eq!(reader.as_slice(), snapshot.as_slice());
    assert_eq!(base.to_vec::<f32>().unwrap(), snapshot);
    assert_eq!(viewed.to_vec::<f32>().unwrap(), snapshot);
    assert_eq!(leaf.to_vec::<f32>().unwrap()[0], 9.0);

    drop(reader);
    leaf.try_write::<f32, _>(|buf| {
        buf[1] = 8.0;
    })
    .unwrap();

    assert_eq!(leaf.to_vec::<f32>().unwrap(), vec![9.0, 8.0, 3.0]);
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), snapshot);
    leaf.zero_grad().unwrap();
    assert!(leaf.grad().is_none());
}

#[test]
fn host_read_view_and_save_keep_old_bytes_during_host_write() {
    use super::no_grad;

    let mut leaf = Tensor::from_slice(&[4.0f32, 5.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let reader = leaf.host_read::<f32>().unwrap();
    let view = leaf.reshape(&[2]).unwrap();
    let saved = view.clone();
    let _guard = no_grad();

    leaf.host_write::<f32, _>(|buf| {
        buf.fill(0.0);
    })
    .unwrap();

    assert_eq!(reader.as_slice(), &[4.0, 5.0]);
    assert_eq!(view.to_vec::<f32>().unwrap(), vec![4.0, 5.0]);
    assert_eq!(saved.to_vec::<f32>().unwrap(), vec![4.0, 5.0]);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), vec![0.0, 0.0]);
}
