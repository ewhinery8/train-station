pub(super) mod tracked;

use crate::error::ErrorKind;
use crate::layout::SliceRange;
use crate::tensor::Tensor;

#[test]
fn reshape_numel_mismatch_errors() {
    let tensor = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).expect("base");
    match tensor.reshape(&[5]) {
        Err(error) => assert_eq!(error.kind(), ErrorKind::Shape),
        Ok(_) => panic!("numel mismatch"),
    }
}

#[test]
fn contiguous_after_transpose_matches_logical_row_major() {
    let tensor = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).expect("base");
    let transposed = tensor.transpose(0, 1).expect("transpose");
    assert_eq!(transposed.shape(), &[3, 2]);
    assert_eq!(
        transposed.to_vec::<f32>().expect("strided to_vec"),
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    let packed = transposed.contiguous().expect("contiguous");
    assert!(packed.layout().is_contiguous());
    assert_eq!(
        packed.to_vec::<f32>().expect("packed to_vec"),
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    match transposed.flatten(0, -1) {
        Err(error) => assert_eq!(error.kind(), ErrorKind::Layout),
        Ok(_) => panic!("transpose is not compact"),
    }
}

#[test]
fn view_of_deferred_source_does_not_realize() {
    let tensor = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).expect("base");
    let packed = tensor
        .transpose(0, 1)
        .expect("transpose")
        .contiguous()
        .expect("copy");

    assert!(!packed.value().is_ready());
    let viewed = packed.reshape(&[6]).expect("reshape deferred compact");
    assert!(!packed.value().is_ready());
    assert!(!viewed.value().is_ready());
    assert_eq!(
        viewed.to_vec::<f32>().expect("realize through view"),
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
    assert!(packed.value().is_ready());
}

#[test]
fn flatten_validation_and_alias_creation_do_not_realize() {
    let source = Tensor::zeros(&[2, 3, 4]).unwrap();
    let deferred = source.transpose(0, 1).unwrap().contiguous().unwrap();

    assert!(matches!(deferred.flatten(3, -1), Err(error) if error.kind() == ErrorKind::Index));
    assert!(matches!(deferred.flatten(2, 0), Err(error) if error.kind() == ErrorKind::Shape));

    let alias = deferred.flatten(1, -1).unwrap();
    let unchanged = deferred.flatten(1, 1).unwrap();
    let strided = deferred.transpose(0, 1).unwrap();
    assert!(matches!(strided.flatten(0, -1), Err(error) if error.kind() == ErrorKind::Layout));

    for tensor in [&deferred, &alias, &unchanged, &strided] {
        assert!(!tensor.value().is_ready());
    }
}

#[test]
fn empty_and_broadcast_views_keep_scalar_starts() {
    let empty = Tensor::zeros(&[0, 3]).expect("empty");
    let sliced = empty.slice(1, SliceRange::new(1, 1)).expect("empty slice");
    assert_eq!(sliced.numel(), 0);
    assert_eq!(sliced.layout().byte_offset(), 0);
    assert_eq!(sliced.layout().address_span(), None);

    let scalar = Tensor::scalar(2.0f32).expect("scalar");
    let expanded = scalar.expand(&[2, 3]).expect("expand scalar");
    assert_eq!(expanded.shape(), &[2, 3]);
    assert_eq!(expanded.layout().byte_offset(), 0);
    assert_eq!(expanded.layout().address_span(), Some((0, 4)));
    assert_eq!(
        expanded.to_vec::<f32>().expect("broadcast gather"),
        [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    );
}

#[test]
fn failed_copy_releases_dependent_view_inputs() {
    let scalar = Tensor::scalar(1.0f32).unwrap();
    let expanded = scalar.expand(&[isize::MAX as usize / 4 + 1]).unwrap();
    let copy = expanded.contiguous().unwrap();
    let weak_copy = std::rc::Rc::downgrade(copy.value());
    let viewed = copy.unsqueeze(-1).unwrap();

    drop(copy);
    assert!(matches!(viewed.eval(), Err(error) if error.kind() == ErrorKind::Allocation));
    assert!(weak_copy.upgrade().is_none());
    assert!(matches!(viewed.eval(), Err(error) if error.kind() == ErrorKind::Allocation));
}

#[test]
fn composed_views_preserve_logical_order_and_host_read_contract() {
    let base = Tensor::from_iter((0..12).map(|value| value as f32), &[3, 4]).unwrap();
    let viewed = base
        .slice(-1, SliceRange::new(1, 3))
        .unwrap()
        .unsqueeze(1)
        .unwrap()
        .expand(&[3, 2, 2])
        .unwrap()
        .permute(&[1, -1, 0])
        .unwrap();
    let expected = [1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0];

    assert_eq!(viewed.to_vec::<f32>().unwrap(), expected);
    assert!(matches!(viewed.host_read::<f32>(), Err(error) if error.kind() == ErrorKind::Layout));

    let packed = viewed.contiguous().unwrap();
    let read = packed.host_read::<f32>().unwrap();
    drop((base, viewed, packed));
    assert_eq!(read.as_slice(), expected);
}

#[test]
fn permutation_handles_heap_axes_and_rejects_normalized_duplicates() {
    let base = Tensor::from_iter(
        (0..6).map(|value| value as f32),
        &[1, 1, 1, 1, 1, 1, 1, 2, 3],
    )
    .unwrap();
    let viewed = base.permute(&[8, 7, 6, 5, 4, 3, 2, 1, 0]).unwrap();

    assert_eq!(
        viewed.to_vec::<f32>().unwrap(),
        [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );
    assert!(
        matches!(base.permute(&[8,7,6,5,4,3,2,1,-1]), Err(error) if error.kind() == ErrorKind::Index)
    );

    let scalar = Tensor::scalar(7.0f32).unwrap();
    assert_eq!(
        scalar
            .unsqueeze(-1)
            .unwrap()
            .squeeze(Some(0))
            .unwrap()
            .rank(),
        0
    );
    assert_eq!(
        scalar.transpose(-1, 0).unwrap().to_vec::<f32>().unwrap(),
        [7.0]
    );
    assert!(
        scalar
            .expand(&[0, 3])
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn long_deferred_view_chains_realize_and_drop_iteratively() {
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            for realize in [false, true] {
                let base = Tensor::from_iter([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]).unwrap();
                let mut view = base.transpose(0, 1).unwrap().contiguous().unwrap();
                let original = std::rc::Rc::downgrade(view.value());

                for _ in 0..100_000 {
                    view = view.transpose(0, 1).unwrap();
                }

                assert!(original.upgrade().is_none());
                if realize {
                    assert_eq!(
                        view.to_vec::<f32>().unwrap(),
                        [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
                    );
                    assert!(original.upgrade().is_none());
                }

                drop(view);
                assert!(original.upgrade().is_none());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn rejected_host_read_does_not_execute_a_deferred_copy() {
    let base = Tensor::from_iter([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]).unwrap();
    let copy = base.transpose(0, 1).unwrap().contiguous().unwrap();
    let view = copy.transpose(0, 1).unwrap();

    assert!(matches!(view.host_read::<f32>(), Err(error) if error.kind() == ErrorKind::Layout));
    assert!(!copy.value().is_ready());
    assert!(!view.value().is_ready());
}

#[test]
fn exhaustive_small_view_compositions_match_value_reference() {
    for rows in 0..=3 {
        for columns in 0..=3 {
            let values: Vec<_> = (0..rows * columns).map(|value| value as f32).collect();
            let base = Tensor::from_iter(values.iter().copied(), &[rows, columns]).unwrap();

            for variant in 0..3 {
                let (view, shape, expected) = if variant == 0 {
                    (base.clone(), [rows, columns], values.clone())
                } else {
                    let transposed = base.transpose(-1, 0).unwrap();
                    let view = if variant == 2 {
                        transposed.contiguous().unwrap()
                    } else {
                        transposed
                    };
                    let values = &values;
                    let expected = (0..columns)
                        .flat_map(|column| (0..rows).map(move |row| values[row * columns + column]))
                        .collect::<Vec<_>>();
                    (view, [columns, rows], expected)
                };

                for axis in 0..2 {
                    for start in 0..=shape[axis] {
                        for end in start..=shape[axis] {
                            let sliced = view
                                .slice(axis as isize - 2, SliceRange::new(start, end))
                                .unwrap();

                            let mut sliced_shape = shape;
                            sliced_shape[axis] = end - start;
                            let mut sliced_values = Vec::new();

                            for row in 0..sliced_shape[0] {
                                for column in 0..sliced_shape[1] {
                                    let source_row = row + if axis == 0 { start } else { 0 };
                                    let source_column = column + if axis == 1 { start } else { 0 };
                                    sliced_values
                                        .push(expected[source_row * shape[1] + source_column]);
                                }
                            }

                            assert_view_values(&sliced, &sliced_shape, &sliced_values);
                            let composed = sliced
                                .unsqueeze(0)
                                .unwrap()
                                .expand(&[2, sliced_shape[0], sliced_shape[1]])
                                .unwrap()
                                .permute(&[-1, 0, 1])
                                .unwrap();

                            let mut composed_values = Vec::new();
                            for column in 0..sliced_shape[1] {
                                for _ in 0..2 {
                                    for row in 0..sliced_shape[0] {
                                        composed_values
                                            .push(sliced_values[row * sliced_shape[1] + column]);
                                    }
                                }
                            }

                            assert_view_values(
                                &composed,
                                &[sliced_shape[1], 2, sliced_shape[0]],
                                &composed_values,
                            );
                        }
                    }
                }

                for axis in 0..=2 {
                    let inserted = view.unsqueeze(axis as isize - 3).unwrap();
                    let restored = inserted.squeeze(Some(axis as isize)).unwrap();
                    assert_view_values(&restored, &shape, &expected);
                }
            }
        }
    }
}

fn assert_view_values(view: &Tensor, shape: &[usize], expected: &[f32]) {
    assert_eq!(view.shape(), shape);
    assert_eq!(view.to_vec::<f32>().unwrap(), expected);
    assert_eq!(
        view.contiguous()
            .unwrap()
            .host_read::<f32>()
            .unwrap()
            .as_slice(),
        expected
    );

    if view.layout().is_contiguous() {
        assert_eq!(
            view.flatten(0, -1).unwrap().to_vec::<f32>().unwrap(),
            expected
        );
    }
}

#[test]
fn invalid_view_metadata_errors_without_realizing_source() {
    let base = Tensor::from_iter([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]).unwrap();
    let deferred = base.transpose(0, 1).unwrap().contiguous().unwrap();

    for (result, kind) in [
        (deferred.transpose(isize::MIN, 0), ErrorKind::Index),
        (deferred.transpose(0, isize::MAX), ErrorKind::Index),
        (deferred.permute(&[0]), ErrorKind::Shape),
        (deferred.permute(&[0, -2]), ErrorKind::Index),
        (deferred.unsqueeze(isize::MIN), ErrorKind::Index),
        (deferred.squeeze(Some(2)), ErrorKind::Index),
        (deferred.slice(0, SliceRange::new(2, 1)), ErrorKind::Index),
        (deferred.narrow(0, 0, usize::MAX), ErrorKind::Index),
        (deferred.expand(&[2]), ErrorKind::Shape),
        (deferred.expand(&[4, 2]), ErrorKind::Shape),
        (deferred.reshape(&[usize::MAX, 2]), ErrorKind::Layout),
    ] {
        assert!(matches!(result, Err(error) if error.kind() == kind));
    }

    assert!(!deferred.value().is_ready());
}
