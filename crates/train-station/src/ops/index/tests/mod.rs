pub(super) mod dtype;
pub(super) mod dtype_gradient;
pub(super) mod gradient;
pub(super) mod runtime_mask;

use super::IndexSpec;
use crate::BackwardOptions;
use crate::error::ErrorKind;
use crate::execution::Value;
use crate::gradtrack::{TrackRef, no_grad};
use crate::layout::SliceRange;
use crate::tensor::Tensor;
use crate::tests::Arm;

pub(super) fn full() -> IndexSpec {
    IndexSpec::Slice {
        start: None,
        end: None,
        step: 1,
    }
}

pub(super) fn stepped(step: i64) -> IndexSpec {
    IndexSpec::Slice {
        start: None,
        end: None,
        step,
    }
}

pub(super) fn range(start: i64, end: i64) -> IndexSpec {
    IndexSpec::Slice {
        start: Some(start),
        end: Some(end),
        step: 1,
    }
}

pub(super) fn generation(tensor: &Tensor) -> u64 {
    match tensor.track() {
        Some(TrackRef::Leaf { generation, .. }) => *generation,
        _ => panic!("expected a leaf"),
    }
}

pub(super) fn tracked(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

pub(super) fn seeded(output: &Tensor, seed: &[f32]) {
    let seed = Tensor::from_iter(seed.iter().copied(), output.shape()).unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();
}

pub(super) fn grad_bits(tensor: &Tensor) -> Vec<u32> {
    let grad = tensor.grad().unwrap();
    grad.to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// A tracked non-leaf copy of `values`, so `set_index_` may rebind it.
pub(super) fn carried(values: &[f32], shape: &[usize]) -> (Tensor, Tensor) {
    let leaf = tracked(values, shape);
    let copy = leaf.add(&Tensor::zeros(shape).unwrap()).unwrap();
    (leaf, copy)
}

#[test]
fn negative_step_reverses_and_scatters() {
    let base = tracked(&[0.0, 1.0, 2.0, 3.0, 4.0], &[5]);
    let view = base.index(&[stepped(-1)]).unwrap();

    assert_eq!(view.shape(), &[5]);
    assert_eq!(view.layout().byte_strides(), &[-4]);
    assert_eq!(view.to_vec::<f32>().unwrap(), [4.0, 3.0, 2.0, 1.0, 0.0]);
    assert_eq!(
        Value::realize(base.value()).unwrap().as_ptr(),
        Value::realize(view.value()).unwrap().as_ptr()
    );

    // A reversed gradient map would turn this into [5, 4, 3, 2, 1].
    seeded(&view, &[1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [5.0, 4.0, 3.0, 2.0, 1.0]
    );

    base.zero_grad().unwrap();
    let stepped_two = base.index(&[stepped(-2)]).unwrap();
    assert_eq!(stepped_two.to_vec::<f32>().unwrap(), [4.0, 2.0, 0.0]);
    seeded(&stepped_two, &[10.0, 20.0, 30.0]);
    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [30.0, 0.0, 20.0, 0.0, 10.0]
    );
}

#[test]
fn ellipsis_newaxis_and_empty_slice() {
    let base = Tensor::from_iter((0..24).map(|value| value as f32), &[2, 3, 4]).unwrap();
    let tail = base
        .index(&[IndexSpec::Ellipsis, IndexSpec::Index(-1)])
        .unwrap();
    assert_eq!(tail.shape(), &[2, 3]);
    assert_eq!(tail.to_vec::<f32>().unwrap()[1], 7.0);
    assert_eq!(tail.to_vec::<f32>().unwrap()[3], 15.0);

    let inserted = base.index(&[full(), IndexSpec::NewAxis, full()]).unwrap();
    assert_eq!(inserted.shape(), &[2, 1, 3, 4]);

    let empty = base.index(&[range(1, 1)]).unwrap();
    assert_eq!(empty.shape(), &[0, 3, 4]);
    assert!(empty.to_vec::<f32>().unwrap().is_empty());

    let scalar = Tensor::from_slice(&[7.0f32, 8.0, 9.0])
        .unwrap()
        .index(&[IndexSpec::Index(-2)])
        .unwrap();
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.to_vec::<f32>().unwrap(), [8.0]);
}

#[test]
fn a_huge_step_on_a_short_axis_keeps_one_element() {
    let base = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let one = base.index(&[stepped(i64::MAX)]).unwrap();
    assert_eq!(one.shape(), &[1]);
    assert_eq!(one.to_vec::<f32>().unwrap(), [1.0]);

    let last = base
        .index(&[IndexSpec::Slice {
            start: None,
            end: None,
            step: i64::MIN + 1,
        }])
        .unwrap();
    assert_eq!(last.to_vec::<f32>().unwrap(), [3.0]);

    let two = base.index(&[stepped(2)]).unwrap();
    assert_eq!(two.to_vec::<f32>().unwrap(), [1.0, 3.0]);
}

#[test]
fn rejected_specs_do_not_realize_a_deferred_input() {
    let left = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let right = Tensor::from_slice(&[10.0f32, 20.0, 30.0, 40.0]).unwrap();
    let pending = left.add(&right).unwrap();
    assert!(!pending.value().is_ready());

    assert!(matches!(
        pending.index(&[IndexSpec::Index(4)]),
        Err(error) if error.kind() == ErrorKind::Index
    ));
    assert!(matches!(
        pending.index(&[IndexSpec::Ellipsis, IndexSpec::Ellipsis]),
        Err(error) if error.kind() == ErrorKind::Index
    ));
    assert!(matches!(
        pending.index(&[stepped(0)]),
        Err(error) if error.kind() == ErrorKind::Index
    ));
    assert!(
        !pending.value().is_ready(),
        "a rejected spec realized the input"
    );

    let view = pending.index(&[stepped(-1)]).unwrap();
    assert!(
        !pending.value().is_ready(),
        "forming a view realized the input"
    );
    assert_eq!(view.to_vec::<f32>().unwrap(), [44.0, 33.0, 22.0, 11.0]);
}

#[test]
fn set_index_keeps_aliases_and_a_failed_update() {
    let mut base = tracked(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let alias = base.clone();
    let old = Value::realize(alias.value()).unwrap().as_ptr();
    let generation_before = generation(&base);
    let mismatch = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();

    assert!(matches!(
        base.set_index_(&[full()], &mismatch),
        Err(error) if error.kind() == ErrorKind::Shape
    ));

    let wrong_dtype = Tensor::from_slice(&[1i64, 2, 3, 4]).unwrap();
    assert!(matches!(
        base.set_index_(&[full()], &wrong_dtype),
        Err(error) if error.kind() == ErrorKind::Dtype
    ));

    assert_eq!(generation(&base), generation_before);
    assert_eq!(Value::realize(alias.value()).unwrap().as_ptr(), old);
    assert_eq!(base.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

    let _guard = no_grad();
    let value = Tensor::from_slice(&[8.0f32, 9.0]).unwrap();

    base.set_index_(&[range(1, 3)], &value).unwrap();

    assert_eq!(base.to_vec::<f32>().unwrap(), [1.0, 8.0, 9.0, 4.0]);
    assert_eq!(alias.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_ne!(Value::realize(base.value()).unwrap().as_ptr(), old);
    assert!(generation(&base) > generation_before);
}

#[test]
fn negative_step_assignment_and_broadcast() {
    let _guard = no_grad();
    let mut base = Tensor::from_slice(&[0.0f32, 1.0, 2.0, 3.0]).unwrap();
    let alias = base.clone();
    let value = Tensor::from_slice(&[10.0f32, 20.0, 30.0, 40.0]).unwrap();

    base.set_index_(&[stepped(-1)], &value).unwrap();

    assert_eq!(base.to_vec::<f32>().unwrap(), [40.0, 30.0, 20.0, 10.0]);
    assert_eq!(alias.to_vec::<f32>().unwrap(), [0.0, 1.0, 2.0, 3.0]);

    let mut grid = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let row = Tensor::from_slice(&[7.0f32, 8.0]).unwrap();

    grid.set_index_(&[full(), range(1, 3)], &row).unwrap();

    assert_eq!(
        grid.to_vec::<f32>().unwrap(),
        [1.0, 7.0, 8.0, 4.0, 7.0, 8.0]
    );
}

#[test]
fn offset_and_transposed_bases_keep_logical_order() {
    let _guard = no_grad();
    let line = Tensor::from_slice(&[0.0f32, 10.0, 20.0, 30.0, 40.0, 50.0]).unwrap();
    let mut window = line.slice(0, SliceRange::new(1, 5)).unwrap();
    assert_eq!(window.layout().byte_offset(), 4);

    window
        .set_index_(&[stepped(-2)], &Tensor::from_slice(&[7.0f32, 8.0]).unwrap())
        .unwrap();

    assert_eq!(window.to_vec::<f32>().unwrap(), [10.0, 8.0, 30.0, 7.0]);
    assert_eq!(
        line.to_vec::<f32>().unwrap(),
        [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    );

    let matrix = Tensor::from_iter([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]).unwrap();
    let mut flipped = matrix.transpose(0, 1).unwrap();
    let patch = Tensor::from_iter([-1.0f32, -2.0, -3.0, -4.0], &[2, 2]).unwrap();

    flipped
        .set_index_(&[range(1, 3), stepped(-1)], &patch)
        .unwrap();

    // Logical rows of the transpose: [0, 3], [-2, -1], [-4, -3].
    assert_eq!(
        flipped.to_vec::<f32>().unwrap(),
        [0.0, 3.0, -2.0, -1.0, -4.0, -3.0]
    );
    assert_eq!(
        matrix.to_vec::<f32>().unwrap(),
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    );
}

#[test]
fn untracked_index_allocates_nothing_at_inline_rank() {
    let base = Tensor::zeros(&[2, 3, 4, 5]).unwrap();
    let specs = [
        IndexSpec::Index(-1),
        IndexSpec::NewAxis,
        IndexSpec::Ellipsis,
        range(1, 4),
        stepped(-2),
    ];

    for _ in 0..3 {
        std::hint::black_box(base.index(&specs).unwrap());
    }

    let probe = Arm::new();
    for _ in 0..16 {
        std::hint::black_box(base.index(&specs).unwrap());
    }

    let hits = probe.hits();
    drop(probe);
    assert_eq!(hits, 0, "an untracked index view allocated");

    // The neighbors the view is compared with.
    let probe = Arm::new();
    for _ in 0..16 {
        std::hint::black_box(base.slice(1, SliceRange::new(1, 3)).unwrap());
    }
    assert_eq!(probe.hits(), 0);
}

#[test]
fn tracked_index_costs_one_save_more_than_slice() {
    let base = tracked(&[0.0; 64], &[8, 8]);
    let specs = [IndexSpec::Index(1), range(2, 6)];

    let warm = |view: &dyn Fn() -> Tensor| {
        for _ in 0..3 {
            std::hint::black_box(view());
        }

        let probe = Arm::new();
        for _ in 0..16 {
            std::hint::black_box(view());
        }

        probe.hits() / 16
    };

    let index_calls = warm(&|| base.index(&specs).unwrap());
    let slice_calls = warm(&|| base.slice(1, SliceRange::new(2, 6)).unwrap());

    // The index map is one boxed slice beside the save the slice also keeps.
    assert!(
        index_calls <= slice_calls + 1,
        "tracked index {index_calls} against slice {slice_calls}"
    );
}

#[test]
fn bool_and_i64_keep_their_widths() {
    let flags = Tensor::from_bool_slice(&[true, false, true, false]).unwrap();
    let taken = flags.index(&[stepped(-1)]).unwrap();

    assert_eq!(
        taken.to_vec::<crate::Bool>().unwrap(),
        [false, true, false, true].map(crate::Bool::from_bool)
    );

    let _guard = no_grad();
    let mut ints = Tensor::from_slice(&[10i64, 20, 30]).unwrap();
    ints.set_index_(
        &[IndexSpec::Index(-1)],
        &Tensor::from_slice(&[7i64]).unwrap(),
    )
    .unwrap();

    assert_eq!(ints.to_vec::<i64>().unwrap(), [10, 20, 7]);

    let mut wide = Tensor::from_slice(&[1i64, 2, 3, 4]).unwrap();
    wide.set_index_(
        &[stepped(2)],
        &Tensor::from_slice(&[i64::MAX, i64::MIN]).unwrap(),
    )
    .unwrap();

    assert_eq!(wide.to_vec::<i64>().unwrap(), [i64::MAX, 2, i64::MIN, 4]);

    let mut bits = Tensor::from_bool_slice(&[false, false, false]).unwrap();
    bits.set_index_(&[range(1, 3)], &Tensor::from_bool_slice(&[true]).unwrap())
        .unwrap();

    assert_eq!(
        bits.to_vec::<crate::Bool>().unwrap(),
        [false, true, true].map(crate::Bool::from_bool)
    );
}

#[test]
fn ranks_past_the_inline_cap_spill_and_agree_with_a_naive_walk() {
    // 18 axes of 2: the axis list, the result shape and the odometer spill.
    let rank = 18usize;
    let shape = vec![2usize; rank];
    let numel = 1usize << rank;
    let values: Vec<f32> = (0..numel).map(|value| value as f32).collect();
    let specs: Vec<IndexSpec> = (0..rank)
        .map(|axis| if axis % 2 == 0 { stepped(-1) } else { full() })
        .collect();

    // Axis 0 is the most significant bit; every even axis reversed flips its bit.
    let mask: usize = (0..rank)
        .filter(|axis| axis % 2 == 0)
        .map(|axis| 1usize << (rank - 1 - axis))
        .sum();
    let expected: Vec<f32> = (0..numel).map(|value| (value ^ mask) as f32).collect();

    let leaf = tracked(&values, &shape);
    let view = leaf.index(&specs).unwrap();
    assert_eq!(view.to_vec::<f32>().unwrap(), expected);
    seeded(&view, &values);
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), expected);

    let mut target = Tensor::zeros(&shape).unwrap();
    target
        .set_index_(
            &specs,
            &Tensor::from_iter(values.iter().copied(), &shape).unwrap(),
        )
        .unwrap();
    assert_eq!(target.to_vec::<f32>().unwrap(), expected);

    let many_new_axes = vec![IndexSpec::NewAxis; 20];
    let widened = leaf
        .index(&[many_new_axes, vec![IndexSpec::Ellipsis]].concat())
        .unwrap();
    assert_eq!(widened.rank(), 20 + rank);
    assert_eq!(widened.numel(), numel);
}

#[test]
fn a_scalar_target_assigns_through_an_empty_index() {
    let _guard = no_grad();
    let mut scalar = Tensor::scalar(1.0f32).unwrap();
    scalar
        .set_index_(&[], &Tensor::scalar(5.0f32).unwrap())
        .unwrap();

    assert_eq!(scalar.to_vec::<f32>().unwrap(), [5.0]);

    scalar
        .set_index_(
            &[IndexSpec::Ellipsis],
            &Tensor::from_slice(&[7.0f32]).unwrap(),
        )
        .unwrap();

    assert_eq!(scalar.to_vec::<f32>().unwrap(), [7.0]);
    assert_eq!(scalar.index(&[]).unwrap().to_vec::<f32>().unwrap(), [7.0]);
}

#[test]
fn strided_region_tiles_match_logical_assignment() {
    let mut grid = Tensor::zeros(&[10, 8]).unwrap();
    let column: Vec<f32> = (0..10).map(|value| value as f32 + 1.0).collect();
    grid.set_index_(
        &[full(), IndexSpec::Index(3)],
        &Tensor::from_iter(column.iter().copied(), &[10]).unwrap(),
    )
    .unwrap();

    let values = grid.to_vec::<f32>().unwrap();
    for row in 0..10 {
        for column_index in 0..8 {
            let expected = if column_index == 3 { column[row] } else { 0.0 };
            assert_eq!(values[row * 8 + column_index], expected);
        }
    }

    let mut square = Tensor::zeros(&[8, 8]).unwrap();
    let source = Tensor::from_iter((0..64).map(|value| value as f32), &[8, 8]).unwrap();
    square
        .set_index_(&[full(), full()], &source.transpose(0, 1).unwrap())
        .unwrap();

    let written = square.to_vec::<f32>().unwrap();
    for row in 0..8 {
        for column_index in 0..8 {
            assert_eq!(
                written[row * 8 + column_index],
                (column_index * 8 + row) as f32
            );
        }
    }

    let mut line = Tensor::zeros(&[10]).unwrap();
    line.set_index_(&[full()], &Tensor::from_slice(&[-0.0f32]).unwrap())
        .unwrap();

    let bits: Vec<u32> = line
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(bits, vec![(-0.0f32).to_bits(); 10]);

    let leaf = tracked(&[0.0; 64], &[8, 8]);
    let view = leaf.index(&[full(), full()]).unwrap();
    view.backward_with(BackwardOptions {
        seed: Some(source.transpose(0, 1).unwrap()),
        retain: false,
    })
    .unwrap();

    let gradient = leaf.grad().unwrap().to_vec::<f32>().unwrap();
    for row in 0..8 {
        for column_index in 0..8 {
            assert_eq!(
                gradient[row * 8 + column_index],
                (column_index * 8 + row) as f32
            );
        }
    }
}
