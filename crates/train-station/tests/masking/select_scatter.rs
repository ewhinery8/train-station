use crate::common::*;

const TEN: [usize; 10] = [2; 10];
const TEN_ODD: [usize; 10] = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2];
const TEN_EVEN: [usize; 10] = [2, 1, 2, 1, 2, 1, 2, 1, 2, 1];

/// (value shape, mask shape) pairs: equal, either side expanding, scalars, empties, heap rank.
fn select_cases() -> Vec<(Vec<usize>, Vec<usize>)> {
    let pairs: [(&[usize], &[usize]); 11] = [
        (&[2, 3], &[2, 3]),
        (&[2, 3], &[3]),
        (&[3], &[2, 3]),
        (&[2, 1], &[1, 3]),
        (&[], &[5]),
        (&[5], &[]),
        (&[], &[]),
        (&[0, 3], &[3]),
        (&[2, 0], &[1]),
        (&TEN_ODD, &TEN_EVEN),
        (&TEN, &TEN_ODD),
    ];
    pairs
        .iter()
        .map(|(value, mask)| (value.to_vec(), mask.to_vec()))
        .collect()
}

#[test]
fn masked_select_matches_the_definition_for_every_dtype_and_shape_pair() {
    for dtype in ALL {
        for (value_shape, mask_shape) in select_cases() {
            let value = typed(3, &value_shape, dtype);
            let (_, maps) = broadcast(&[&value_shape, &mask_shape]);
            for density in [0, 3, 8] {
                let bytes = pattern(count(&mask_shape), density);
                let selected = value.masked_select(&mask(&bytes, &mask_shape)).unwrap();
                let source = as_f32(&value);

                let want: Vec<f32> = (0..maps[0].len())
                    .filter(|&at| bytes[maps[1][at]] != 0)
                    .map(|at| source[maps[0][at]])
                    .collect();

                assert_eq!(selected.shape(), [want.len()]);
                assert!(is(selected.dtype(), dtype));
                assert_eq!(
                    as_f32(&selected),
                    want,
                    "{:?} {value_shape:?} {mask_shape:?} {density}",
                    dtype.identity()
                );
            }
        }
    }
}

#[test]
fn masked_select_accepts_every_value_dtype_and_refuses_non_bool_masks_before_evaluating() {
    let good_mask = mask(&[1, 0], &[2]);
    for dtype in ALL {
        let value = typed(1, &[2], dtype);
        let selected = value.masked_select(&good_mask).unwrap();
        assert!(is(selected.dtype(), dtype));
        assert_eq!(as_f32(&selected), [as_f32(&value)[0]]);

        let source = floats(&[1.0, 2.0], &[2]);
        let bad_mask = typed(1, &[2], dtype);
        if is(dtype, &BOOL_DTYPE) {
            source.masked_select(&bad_mask).unwrap();
        } else {
            assert_eq!(kind(source.masked_select(&bad_mask)), ErrorKind::Dtype);
        }
    }

    let value = floats(&[1.0, 2.0, 3.0], &[3]);
    assert_eq!(kind(value.masked_select(&good_mask)), ErrorKind::Shape);
    let deferred = floats(&[1.0; 3], &[3]).add(&value).unwrap();
    assert_eq!(kind(deferred.masked_select(&good_mask)), ErrorKind::Shape);
}

#[test]
fn a_non_boolean_mask_byte_cannot_be_built_and_all_false_gives_an_empty_vector() {
    // The documented "nonzero byte is true" is unreachable through the public API: a Bool
    // tensor holds only bytes 0 and 1, and its constructor refuses anything else.
    for byte in [2u8, 255] {
        assert_eq!(
            kind(Tensor::from_iter([Bool(byte)], &[1])),
            ErrorKind::Dtype
        );
    }

    let value = floats(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let none = value.masked_select(&mask(&[0; 4], &[4])).unwrap();
    assert_eq!(none.shape(), [0]);
    assert!(none.to_vec::<f32>().unwrap().is_empty());
    let all = value.masked_select(&mask(&[1; 4], &[4])).unwrap();
    assert_eq!(all.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

    let mut target = floats(&[0.0; 4], &[4]);
    let source = floats(&[7.0, 8.0, 9.0, 10.0], &[4]);
    target
        .masked_scatter_(&mask(&[1, 0, 1, 1], &[4]), &source)
        .unwrap();

    assert_eq!(target.to_vec::<f32>().unwrap(), [7.0, 0.0, 8.0, 9.0]);
}

/// (target shape, mask shape): the mask broadcasts up to the target, which never expands.
fn scatter_cases() -> Vec<(Vec<usize>, Vec<usize>)> {
    let pairs: [(&[usize], &[usize]); 9] = [
        (&[2, 3], &[2, 3]),
        (&[2, 3], &[3]),
        (&[2, 3], &[2, 1]),
        (&[2, 3], &[]),
        (&[], &[]),
        (&[0, 3], &[3]),
        (&[4], &[1]),
        (&TEN, &TEN_ODD),
        (&TEN, &TEN_EVEN),
    ];
    pairs
        .iter()
        .map(|(target, mask)| (target.to_vec(), mask.to_vec()))
        .collect()
}

/// The definition: true positions, in the target's row-major order, take the source in order.
fn scattered(target: &[f32], written: &[bool], source: &[f32]) -> Vec<f32> {
    let mut next = 0;
    target
        .iter()
        .enumerate()
        .map(|(at, &old)| {
            if written[at] {
                next += 1;
                source[next - 1]
            } else {
                old
            }
        })
        .collect()
}

#[test]
fn masked_scatter_matches_the_definition_for_every_dtype_shape_and_oversized_source() {
    for dtype in ALL {
        for (target_shape, mask_shape) in scatter_cases() {
            let (_, maps) = broadcast(&[&target_shape, &mask_shape]);
            for density in [0, 3, 8] {
                let bytes = pattern(count(&mask_shape), density);
                let needed = (0..maps[0].len())
                    .filter(|&at| bytes[maps[1][at]] != 0)
                    .count();
                for extra in [0, 5] {
                    let mut target = typed(1, &target_shape, dtype);
                    let source = typed(2, &[needed + extra], dtype);
                    let old = as_f32(&target);
                    let written: Vec<bool> = maps[1].iter().map(|&at| bytes[at] != 0).collect();
                    let want = scattered(&old, &written, &as_f32(&source));

                    target
                        .masked_scatter_(&mask(&bytes, &mask_shape), &source)
                        .unwrap();

                    assert_eq!(target.shape(), target_shape);
                    assert!(is(target.dtype(), dtype));
                    assert_eq!(
                        as_f32(&target),
                        want,
                        "{:?} {target_shape:?} {mask_shape:?} {density} {extra}",
                        dtype.identity()
                    );
                }
            }
        }
    }
}

#[test]
fn a_transposed_source_is_consumed_in_its_logical_order() {
    let base = floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let source = base.transpose(0, 1).unwrap();
    let mut target = floats(&[0.0; 6], &[2, 3]);

    target
        .masked_scatter_(&mask(&[1, 1, 0, 0, 1, 1], &[2, 3]), &source)
        .unwrap();

    // Logical source order is 1, 4, 2, 5, 3, 6.
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [1.0, 4.0, 0.0, 0.0, 2.0, 5.0]
    );
}

#[test]
fn masked_scatter_refuses_by_kind_and_keeps_the_handle_and_its_alias() {
    let mut target = floats(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let alias = target.clone();
    let all = mask(&[1; 4], &[2, 2]);
    let source = floats(&[9.0; 4], &[4]);

    for dtype in ALL {
        let bad_mask = typed(1, &[2, 2], dtype);
        let bad_source = typed(1, &[4], dtype);
        if !is(dtype, &BOOL_DTYPE) {
            assert_eq!(
                kind(target.masked_scatter_(&bad_mask, &source)),
                ErrorKind::Dtype
            );
        }
        if !is(dtype, &F32_DTYPE) {
            assert_eq!(
                kind(target.masked_scatter_(&all, &bad_source)),
                ErrorKind::Dtype
            );
        }
    }

    assert_eq!(
        kind(target.masked_scatter_(&all, &floats(&[9.0; 3], &[3]))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(target.masked_scatter_(&mask(&[1; 8], &[2, 2, 2]), &floats(&[9.0; 8], &[8]))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(target.masked_scatter_(&mask(&[1; 3], &[3]), &source)),
        ErrorKind::Shape
    );
    assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

    // A successful call rebinds the handle; the earlier alias keeps its bytes.
    target.masked_scatter_(&all, &source).unwrap();
    assert_eq!(target.to_vec::<f32>().unwrap(), [9.0; 4]);
    assert_eq!(alias.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

    // A wide target consumes a source of its own dtype and preserves its earlier alias.
    let mut wide = typed(1, &[2, 2], &F64_DTYPE);
    let wide_alias = wide.clone();
    let before = wide.to_vec::<f64>().unwrap();
    let wide_source = typed(2, &[4], &F64_DTYPE);
    wide.masked_scatter_(&all, &wide_source).unwrap();
    assert_eq!(
        wide.to_vec::<f64>().unwrap(),
        wide_source.to_vec::<f64>().unwrap()
    );
    assert_eq!(wide_alias.to_vec::<f64>().unwrap(), before);
}
