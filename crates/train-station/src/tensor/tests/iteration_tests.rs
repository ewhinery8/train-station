//! Forward behaviour of `iter`, `iter_axis` and `collect_tensor`: order, storage sharing,
//! laziness, iterator contracts, errors and metadata cost.

use std::cell::Cell;

use crate::dtype::Bool;
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::ops::IndexSpec;
use crate::tensor::{Tensor, TensorIteratorExt};
use crate::tests::Arm;

fn ramp(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    Tensor::from_iter((0..count).map(|value| value as f32), shape).unwrap()
}

fn tracked_ramp(shape: &[usize]) -> Tensor {
    ramp(shape).requires_grad(true).unwrap()
}

fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

fn base_pointer(tensor: &Tensor) -> *const u8 {
    Value::realize(tensor.value()).unwrap().as_ptr()
}

fn reversed() -> IndexSpec {
    IndexSpec::Slice {
        start: None,
        end: None,
        step: -1,
    }
}

#[test]
fn iter_order_and_storage() {
    let base = ramp(&[2, 3]);
    let transposed = base.transpose(0, 1).unwrap();
    let expected = [0.0, 3.0, 1.0, 4.0, 2.0, 5.0];
    let items: Vec<Tensor> = transposed.iter().collect();
    assert_eq!(items.len(), 6);
    for (item, expected) in items.iter().zip(expected) {
        assert_eq!(item.shape(), &[] as &[usize]);
        assert_eq!(values(item), [expected]);
        assert_eq!(base_pointer(item), base_pointer(&transposed));
    }

    // Negative strides, zero strides and a size-1 axis follow the same logical order.
    let flipped = base.index(&[reversed(), reversed()]).unwrap();
    let flipped_items: Vec<f32> = flipped.iter().map(|item| values(&item)[0]).collect();
    assert_eq!(flipped_items, [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]);
    let broadcast = Tensor::from_slice(&[7.0f32, 8.0])
        .unwrap()
        .unsqueeze(1)
        .unwrap()
        .expand(&[2, 3])
        .unwrap();
    let broadcast_items: Vec<f32> = broadcast.iter().map(|item| values(&item)[0]).collect();
    assert_eq!(broadcast_items, [7.0, 7.0, 7.0, 8.0, 8.0, 8.0]);

    // Axis items are `select` views.
    let columns: Vec<Vec<f32>> = transposed
        .iter_axis(-1)
        .unwrap()
        .map(|item| values(&item))
        .collect();
    assert_eq!(columns, [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]);
    for item in transposed.iter_axis(0).unwrap() {
        assert_eq!(base_pointer(&item), base_pointer(&transposed));
    }

    // Rank 0 yields itself once and has no axis.
    let scalar = Tensor::scalar(3.0f32).unwrap();
    let only: Vec<Tensor> = scalar.iter().collect();
    assert_eq!(only.len(), 1);
    assert_eq!(values(&only[0]), [3.0]);
    for axis in [0isize, -1] {
        assert!(matches!(
            scalar.iter_axis(axis),
            Err(error) if error.kind() == ErrorKind::Index
        ));
    }
    for axis in [2isize, -3] {
        assert!(matches!(
            base.iter_axis(axis),
            Err(error) if error.kind() == ErrorKind::Index
        ));
    }
}

#[test]
fn items_have_the_layouts_of_the_views_they_stand_for() {
    let base = ramp(&[2, 3, 4]);
    let reversed = base.index(&[reversed(), reversed(), reversed()]).unwrap();
    let broadcast = ramp(&[3, 1]).expand(&[2, 3, 4]).unwrap();
    let owners = [
        base.clone(),
        base.permute(&[2, 0, 1]).unwrap(),
        reversed,
        broadcast,
        base.slice(2, crate::layout::SliceRange::new(1, 3)).unwrap(),
        Tensor::zeros(&[3, 0]).unwrap(),
    ];

    for owner in &owners {
        for dim in 0..owner.rank() {
            let items: Vec<Tensor> = owner.iter_axis(dim as isize).unwrap().collect();
            assert_eq!(items.len(), owner.shape()[dim]);
            for (index, item) in items.iter().enumerate() {
                let selected = owner.select(dim as isize, index as i64).unwrap();
                assert_eq!(item.layout(), selected.layout(), "dim {dim} item {index}");
            }
        }
    }

    // Element items are the rank-0 layout at the element's offset.
    let flipped = owners[2].iter().next().unwrap();
    let corner = owners[2].index(&[IndexSpec::Index(0); 3]).unwrap();
    assert_eq!(flipped.layout(), corner.layout());
    let last = owners[3].iter().next_back().unwrap();
    let selected = owners[3].index(&[IndexSpec::Index(-1); 3]).unwrap();
    assert_eq!(last.layout(), selected.layout());
}

#[test]
fn exact_size_fused_double_ended() {
    let owner = ramp(&[2, 3]);
    let mut iterator = owner.iter();
    assert_eq!(iterator.len(), 6);
    assert_eq!(iterator.size_hint(), (6, Some(6)));
    assert_eq!(values(&iterator.next().unwrap()), [0.0]);
    assert_eq!(values(&iterator.next_back().unwrap()), [5.0]);
    assert_eq!(iterator.len(), 4);
    assert_eq!(values(&iterator.nth(1).unwrap()), [2.0]);
    assert_eq!(iterator.len(), 2);
    assert_eq!(values(&iterator.nth_back(1).unwrap()), [3.0]);
    assert_eq!(iterator.len(), 0);
    assert!(iterator.next().is_none() && iterator.next_back().is_none());
    assert!(iterator.next().is_none() && iterator.nth_back(3).is_none());
    assert_eq!(iterator.len(), 0);

    // Alternating ends cover every item once.
    let mut iterator = owner.iter();
    let mut seen = Vec::new();
    while let Some(item) = iterator.next() {
        seen.push(values(&item)[0]);
        if let Some(item) = iterator.next_back() {
            seen.push(values(&item)[0]);
        }
    }
    assert_eq!(seen, [0.0, 5.0, 1.0, 4.0, 2.0, 3.0]);

    // Reverse order, count and last, over a strided and a negative-stride owner.
    let transposed = owner.transpose(0, 1).unwrap();
    let backward: Vec<f32> = transposed
        .iter()
        .rev()
        .map(|item| values(&item)[0])
        .collect();
    assert_eq!(backward, [5.0, 2.0, 4.0, 1.0, 3.0, 0.0]);
    assert_eq!(transposed.iter().count(), 6);
    assert_eq!(values(&transposed.iter().last().unwrap()), [5.0]);
    let flipped = owner.index(&[reversed(), reversed()]).unwrap();
    let backward: Vec<f32> = flipped.iter().rev().map(|item| values(&item)[0]).collect();
    assert_eq!(backward, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

    // A skipping `nth` lands on the same item a stepwise walk does, on every layout.
    for layout in [&owner, &transposed, &flipped] {
        let stepwise: Vec<f32> = layout.iter().map(|item| values(&item)[0]).collect();
        for skip in 0..6 {
            let mut iterator = layout.iter();
            assert_eq!(values(&iterator.nth(skip).unwrap())[0], stepwise[skip]);
            assert_eq!(iterator.len(), 5 - skip);
            let mut iterator = layout.iter();
            assert_eq!(
                values(&iterator.nth_back(skip).unwrap())[0],
                stepwise[5 - skip]
            );
        }
    }

    // Axis iterator contracts.
    let mut axis = transposed.iter_axis(1).unwrap();
    assert_eq!(axis.len(), 2);
    assert_eq!(values(&axis.next_back().unwrap()), [3.0, 4.0, 5.0]);
    assert_eq!(values(&axis.next().unwrap()), [0.0, 1.0, 2.0]);
    assert!(axis.next().is_none() && axis.next_back().is_none() && axis.next().is_none());
    assert_eq!(
        owner.iter_axis(1).unwrap().nth(2).map(|item| values(&item)),
        Some(vec![2.0, 5.0])
    );
    assert_eq!(
        owner
            .iter_axis(1)
            .unwrap()
            .nth_back(2)
            .map(|item| values(&item)),
        Some(vec![0.0, 3.0])
    );
    assert_eq!(owner.iter_axis(1).unwrap().count(), 3);
    assert_eq!(
        values(&owner.iter_axis(1).unwrap().last().unwrap()),
        [2.0, 5.0]
    );

    // Empty cases.
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(empty.iter().len(), 0);
    assert!(empty.iter().next().is_none() && empty.iter().next_back().is_none());
    assert_eq!(empty.iter_axis(0).unwrap().len(), 0);
    let hollow: Vec<Tensor> = empty.iter_axis(1).unwrap().collect();
    assert_eq!(hollow.len(), 3);
    assert!(hollow.iter().all(|item| item.shape() == [0]));
    let mut cloned = owner.iter();
    cloned.next();
    let twin = cloned.clone();
    assert_eq!(cloned.len(), twin.len());
    assert_eq!(
        values(&twin.last().unwrap()),
        values(&cloned.last().unwrap())
    );
}

#[test]
fn empty_axis_iteration_never_evaluates_a_deferred_owner() {
    for tracked in [false, true] {
        let owner = Tensor::zeros(&[0, 3])
            .unwrap()
            .requires_grad(tracked)
            .unwrap()
            .square()
            .unwrap();
        assert!(!owner.value().is_ready());

        let mut items = owner.iter_axis(0).unwrap();
        assert_eq!(items.len(), 0);
        assert!(items.next().is_none());
        assert!(items.next_back().is_none());
        assert!(matches!(
            items.collect_tensor(0),
            Err(error) if error.kind() == ErrorKind::Shape
        ));
        assert!(matches!(
            owner.iter_axis(2),
            Err(error) if error.kind() == ErrorKind::Index
        ));

        let slabs: Vec<Tensor> = owner.iter_axis(-1).unwrap().collect();
        assert_eq!(slabs.len(), 3);
        assert!(slabs.iter().all(|slab| slab.shape() == [0]));
        assert!(slabs.iter().all(|slab| !slab.value().is_ready()));
        assert!(!owner.value().is_ready());
    }
}

#[test]
fn empty_axis_iteration_preserves_tracking_admission() {
    let admitted = Tensor::from_iter(std::iter::empty::<f64>(), &[0, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    assert_eq!(admitted.iter_axis(0).unwrap().len(), 0);
    assert!(matches!(admitted.iter_axis(2), Err(error) if error.kind() == ErrorKind::Index));

    let owner = Tensor::from_iter(std::iter::empty::<crate::C64>(), &[0, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    assert_eq!(owner.iter_axis(0).unwrap().len(), 0);
    assert!(matches!(
        owner.iter_axis(2),
        Err(error) if error.kind() == ErrorKind::Index
    ));

    let _guard = crate::gradtrack::no_grad();
    assert_eq!(owner.iter_axis(0).unwrap().len(), 0);
    assert!(matches!(
        owner.iter_axis(2),
        Err(error) if error.kind() == ErrorKind::Index
    ));
}

#[test]
fn never_evaluates_and_is_constant_time() {
    let huge = isize::MAX as usize / 4 + 1;
    let owner = Tensor::scalar(1.0f32)
        .unwrap()
        .expand(&[huge])
        .unwrap()
        .contiguous()
        .unwrap();

    assert!(!owner.value().is_ready());
    let mut iterator = owner.iter();
    assert_eq!(iterator.len(), huge);
    let first = iterator.next().unwrap();
    let sixth = iterator.nth(5).unwrap();
    let last = iterator.next_back().unwrap();
    let pair: Vec<Tensor> = iterator.by_ref().take(2).collect();
    assert_eq!(pair.len(), 2);
    assert_eq!(iterator.len(), huge - 10);
    assert_eq!(iterator.count(), huge - 10);
    assert!(!owner.value().is_ready());

    for item in [&first, &sixth, &last, &pair[0]] {
        assert!(!item.value().is_ready());
        assert!(matches!(item.eval(), Err(error) if error.kind() == ErrorKind::Allocation));
    }

    // A moderate deferred copy stays deferred through iteration and the zero-copy collect.
    let leaf = tracked_ramp(&[2, 3]);
    let copy = leaf.transpose(0, 1).unwrap().contiguous().unwrap();
    assert!(!copy.value().is_ready());
    let items: Vec<Tensor> = copy.iter_axis(0).unwrap().collect();
    assert!(items.iter().all(|item| !item.value().is_ready()));
    let rebuilt = items.into_iter().collect_tensor(0).unwrap();
    assert!(!copy.value().is_ready() && !rebuilt.value().is_ready());
    assert_eq!(values(&rebuilt), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    assert!(copy.value().is_ready());
}

#[test]
fn collect_item_kinds() {
    let owner = ramp(&[2, 3]);
    let rows = owner.iter_axis(0).unwrap().collect_tensor(0).unwrap();
    assert_eq!(rows.shape(), &[2, 3]);
    assert_eq!(values(&rows), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

    for axis in [1isize, -1] {
        let columns = owner.iter_axis(0).unwrap().collect_tensor(axis).unwrap();
        assert_eq!(columns.shape(), &[3, 2]);
        assert_eq!(values(&columns), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    let squares = owner
        .iter()
        .map(|element| element.square())
        .collect_tensor(-1)
        .unwrap();
    assert_eq!(squares.shape(), &[6]);
    assert_eq!(values(&squares), [0.0, 1.0, 4.0, 9.0, 16.0, 25.0]);
    let plain = owner.iter().rev().collect_tensor(0).unwrap();
    assert_eq!(values(&plain), [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]);

    // Bool and I64 collect through the same alias and stack.
    let flags = Tensor::from_bool_slice(&[true, false, true]).unwrap();
    let again = flags.iter().collect_tensor(0).unwrap();
    assert_eq!(again.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0), Bool(1)]);
    let counts = Tensor::from_iter([7i64, 8, 9, 10], &[2, 2]).unwrap();
    let swapped = counts.iter_axis(1).unwrap().collect_tensor(0).unwrap();
    assert_eq!(swapped.to_vec::<i64>().unwrap(), [7, 9, 8, 10]);

    // The first Err ends the pull and comes back unchanged.
    let pulls = Cell::new(0usize);
    let source = owner.iter().next().unwrap();
    let outcome = (0..5)
        .map(|index| {
            pulls.set(pulls.get() + 1);
            if index == 2 {
                Err(TensorError::new(ErrorKind::Execution, "third item failed"))
            } else {
                Ok(source.clone())
            }
        })
        .collect_tensor(0);
    let error = outcome.err().unwrap();
    assert_eq!(
        (error.kind(), error.message()),
        (ErrorKind::Execution, "third item failed")
    );
    assert_eq!(pulls.get(), 3);
}

#[test]
fn collect_errors() {
    let none = std::iter::empty::<Tensor>().collect_tensor(0);
    assert!(matches!(none, Err(error) if error.kind() == ErrorKind::Shape));
    let hollow = Tensor::zeros(&[0, 3]).unwrap().iter().collect_tensor(0);
    assert!(matches!(hollow, Err(error) if error.kind() == ErrorKind::Shape));
    let short = ramp(&[2]);
    let long = ramp(&[3]);
    let ragged = [short.clone(), long].into_iter().collect_tensor(0);
    assert!(matches!(ragged, Err(error) if error.kind() == ErrorKind::Shape));

    let counts = Tensor::from_slice(&[1i64, 2]).unwrap();
    let mixed = [short.clone(), counts]
        .into_iter()
        .collect_tensor(0)
        .unwrap();
    assert_eq!(mixed.dtype(), &crate::F32_DTYPE);
    assert_eq!(mixed.shape(), &[2, 2]);
    assert_eq!(values(&mixed), [0.0, 1.0, 1.0, 2.0]);

    let owner = ramp(&[2, 3]);
    for axis in [2isize, -3] {
        assert!(matches!(
            owner.iter_axis(0).unwrap().collect_tensor(axis),
            Err(error) if error.kind() == ErrorKind::Index
        ));
    }

    assert!(matches!(
        owner.iter().collect_tensor(1),
        Err(error) if error.kind() == ErrorKind::Index
    ));
}

/// Allocation calls of 16 warm calls of `make`, each result dropped at once.
fn warm_calls(mut make: impl FnMut() -> Tensor) -> usize {
    for _ in 0..3 {
        std::hint::black_box(make());
    }

    let probe = Arm::new();
    for _ in 0..16 {
        std::hint::black_box(make());
    }
    probe.hits()
}

#[test]
fn item_allocation_costs() {
    let owner = ramp(&[4, 32]);
    let mut iterator = owner.iter();
    assert_eq!(
        warm_calls(|| iterator.next().unwrap()),
        0,
        "a ready untracked item allocated"
    );

    let mut axis = owner.iter_axis(1).unwrap();
    assert_eq!(
        warm_calls(|| axis.next().unwrap()),
        0,
        "a ready untracked slab allocated"
    );

    // A tracked item is one node and one save over the shared parent layout, where the tracked
    // `slice` view it replaces also clones a layout into its save.
    let leaf = tracked_ramp(&[4, 32]);
    let slices = warm_calls(|| leaf.slice(1, crate::layout::SliceRange::new(2, 6)).unwrap());
    let mut iterator = leaf.iter();
    let items = warm_calls(|| iterator.next().unwrap());
    let mut axis = leaf.iter_axis(1).unwrap();
    let slabs = warm_calls(|| axis.next().unwrap());
    assert!(
        items + 16 <= slices,
        "tracked items {items} against slices {slices} per 16"
    );
    assert!(
        slabs + 16 <= slices,
        "tracked slabs {slabs} against slices {slices} per 16"
    );

    // A deferred owner adds the alias's execution record: one allocation per untracked item.
    let deferred = ramp(&[4, 32])
        .transpose(0, 1)
        .unwrap()
        .contiguous()
        .unwrap();
    let mut iterator = deferred.iter();
    assert_eq!(warm_calls(|| iterator.next().unwrap()), 16);
}

#[test]
fn dropped_owner_iterator_and_items() {
    let owner = ramp(&[2, 3]);
    let mut iterator = owner.iter();
    let items: Vec<Tensor> = iterator.by_ref().take(4).collect();
    let rows: Vec<Tensor> = owner.iter_axis(0).unwrap().collect();

    drop((owner, iterator));
    assert_eq!(
        items.iter().map(|item| values(item)[0]).collect::<Vec<_>>(),
        [0.0, 1.0, 2.0, 3.0]
    );
    assert_eq!(values(&rows[1]), [3.0, 4.0, 5.0]);

    // A deferred owner is kept alive by its items and evaluated on demand.
    let deferred = ramp(&[2, 3]).transpose(0, 1).unwrap().contiguous().unwrap();
    let items: Vec<Tensor> = deferred.iter().collect();
    drop(deferred);
    assert_eq!(
        items.iter().map(|item| values(item)[0]).collect::<Vec<_>>(),
        [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );

    // A tracked leaf stays readable through a clone after the owner and iterator are gone.
    let leaf = tracked_ramp(&[3]);
    let keeper = leaf.clone();
    let items: Vec<Tensor> = leaf.iter().collect();
    drop(leaf);

    let mut total = items[0].clone();
    for item in &items[1..] {
        total = total.add(item).unwrap();
    }

    total.backward().unwrap();
    assert_eq!(values(&keeper.grad().unwrap()), [1.0, 1.0, 1.0]);
}
