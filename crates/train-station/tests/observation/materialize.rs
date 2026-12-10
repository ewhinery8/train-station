use std::fmt::Debug;

use crate::common::*;
use crate::each_dtype;

const WIDE: [usize; 10] = [2, 3, 1, 2, 1, 1, 2, 1, 1, 2];
const REVERSED: [isize; 10] = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

/// A view of a base tensor with the F32 reference of its logical row-major values.
struct Case {
    name: &'static str,
    view: Tensor,
    shape: Vec<usize>,
    values: Vec<f32>,
}

fn cases(dtype: &Dtype) -> Vec<Case> {
    let (matrix, matrix_values) = base(&[3, 4], dtype);
    let (row, row_values) = base(&[1, 4], dtype);
    let (wide, wide_values) = base(&WIDE, dtype);
    let columns: Vec<f32> = (0..3)
        .flat_map(|row_at| (1..3).map(move |column| (row_at, column)))
        .map(|(row_at, column)| matrix_values[row_at * 4 + column])
        .collect();

    vec![
        Case {
            name: "transpose",
            view: matrix.transpose(0, 1).unwrap(),
            shape: vec![4, 3],
            values: permuted(&matrix_values, &[3, 4], &[1, 0]),
        },
        Case {
            name: "expand",
            view: row.expand(&[3, 4]).unwrap(),
            shape: vec![3, 4],
            values: (0..3).flat_map(|_| row_values.clone()).collect(),
        },
        Case {
            name: "inner narrow",
            view: matrix.narrow(1, 1, 2).unwrap(),
            shape: vec![3, 2],
            values: columns,
        },
        Case {
            name: "rank 10 reversed",
            view: wide.permute(&REVERSED).unwrap(),
            shape: REVERSED.iter().map(|&dim| WIDE[dim as usize]).collect(),
            values: permuted(&wide_values, &WIDE, &[9, 8, 7, 6, 5, 4, 3, 2, 1, 0]),
        },
    ]
}

fn check_dtype<T: Element + PartialEq + Debug>(dtype: &Dtype) {
    for case in cases(dtype) {
        let want = expected::<T>(&case.values, &case.shape, dtype);
        let label = format!("{:?} {}", dtype.identity(), case.name);
        assert!(!case.view.layout().is_contiguous(), "{label}");

        // Both materializers preserve the logical order and encoded dtype of every built-in.
        assert_values::<T>(&case.view, &want, &label);

        let packed = case.view.contiguous().unwrap();
        assert_eq!(packed.shape(), case.shape, "{label}");
        assert!(packed.layout().is_contiguous(), "{label}");
        assert_values::<T>(&packed, &want, &label);
        assert_eq!(packed.host_read::<T>().unwrap().as_slice(), want, "{label}");

        let compact = case.view.compact().unwrap();
        assert_eq!(compact.dtype(), dtype, "{label}");
        assert_eq!(compact.shape(), case.shape, "{label}");
        assert_values::<T>(&compact, &want, &label);
        assert!(compact.layout().is_contiguous(), "{label}");
    }
}

#[test]
fn contiguous_and_compact_match_the_logical_order_for_all_dtypes_and_view_kinds() {
    each_dtype!(check_dtype);
}

fn check_alias<T: Element + PartialEq + Debug>(dtype: &Dtype) {
    let (packed, values) = base(&[3, 4], dtype);
    let want = expected::<T>(&values, &[3, 4], dtype);
    let label = format!("{:?}", dtype.identity());

    // A compact source is returned as the same handle: same storage, no copy.
    let same = packed.contiguous().unwrap();
    assert_eq!(address::<T>(&same), address::<T>(&packed), "{label}");

    // An outer window stays compact and aliases the base at its offset.
    let window = packed.narrow(0, 1, 2).unwrap();
    assert!(window.layout().is_contiguous(), "{label}");
    assert_eq!(
        address::<T>(&window.contiguous().unwrap()),
        address::<T>(&packed) + 4 * dtype.width(),
        "{label}"
    );
    assert_eq!(
        window.host_read::<T>().unwrap().as_slice(),
        &want[4..],
        "{label}"
    );

    // A strided view materializes into new storage.
    let view = packed.transpose(0, 1).unwrap();
    let strided = view.contiguous().unwrap();
    assert_ne!(address::<T>(&strided), address::<T>(&packed), "{label}");

    if is_host(dtype) {
        let copy = packed.compact().unwrap();
        assert_ne!(address::<T>(&copy), address::<T>(&packed), "{label}");
        assert_values::<T>(&copy, &want, &label);
    }
}

#[test]
fn compact_sources_alias_while_strided_views_and_compact_copies_get_new_storage() {
    each_dtype!(check_alias);
}

fn check_empty_and_scalar<T: Element + PartialEq + Debug>(dtype: &Dtype) {
    let label = format!("{:?}", dtype.identity());

    for shape in [&[0usize, 3][..], &[2, 0, 3], &[1, 0]] {
        let (tensor, _) = base(shape, dtype);
        let view = tensor.transpose(0, shape.len() as isize - 1).unwrap();
        let packed = view.contiguous().unwrap();
        assert_eq!(packed.shape(), view.shape(), "{label} {shape:?}");
        assert!(packed.to_vec::<T>().unwrap().is_empty(), "{label}");
        if is_host(dtype) {
            let compact = view.compact().unwrap();
            assert_eq!(compact.shape(), view.shape(), "{label}");
            assert!(compact.to_vec::<T>().unwrap().is_empty(), "{label}");
        }
    }

    let (scalar, values) = base(&[], dtype);
    let want = expected::<T>(&values, &[], dtype);
    assert_values::<T>(&scalar.contiguous().unwrap(), &want, &label);

    if is_host(dtype) {
        assert_values::<T>(&scalar.compact().unwrap(), &want, &label);
        assert_ne!(
            address::<T>(&scalar.compact().unwrap()),
            address::<T>(&scalar),
            "{label}"
        );
    }

    let wide_scalar = scalar.unsqueeze(0).unwrap().expand(&[3]).unwrap();
    let want_expanded = [want[0]; 3];
    assert_values::<T>(&wide_scalar, &want_expanded, &label);
    assert_values::<T>(&wide_scalar.contiguous().unwrap(), &want_expanded, &label);
}

#[test]
fn empty_rank_zero_and_expanded_scalar_materialize_for_all_dtypes() {
    each_dtype!(check_empty_and_scalar);
}

#[test]
fn a_materialized_copy_is_a_snapshot_of_the_source_when_the_source_is_refilled() {
    let mut source = Tensor::from_iter((0..6).map(|at| at as f32), &[2, 3]).unwrap();
    let packed = source.transpose(0, 1).unwrap().contiguous().unwrap();
    let compact = source.transpose(0, 1).unwrap().compact().unwrap();
    let alias = source.transpose(0, 1).unwrap();

    source.fill_(9.0).unwrap();
    let old = [0.0, 3.0, 1.0, 4.0, 2.0, 5.0];

    assert_eq!(packed.to_vec::<f32>().unwrap(), old);
    assert_eq!(compact.to_vec::<f32>().unwrap(), old);
    assert_eq!(alias.to_vec::<f32>().unwrap(), old);
    assert_eq!(source.to_vec::<f32>().unwrap(), [9.0; 6]);
}

#[test]
fn contiguous_and_compact_route_distinct_weights_back_through_strided_and_expanded_views() {
    for materialize in [
        Tensor::contiguous as fn(&Tensor) -> Result<Tensor, train_station::TensorError>,
        Tensor::compact,
    ] {
        let source = Tensor::from_iter((0..12).map(|at| at as f32), &[3, 4])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let weights = Tensor::from_iter((1..=12).map(|at| at as f32), &[4, 3]).unwrap();

        materialize(&source.transpose(0, 1).unwrap())
            .unwrap()
            .mul(&weights)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        // Output [c][r] carries weight 3c + r + 1; the source slot [r][c] receives it.
        let want: Vec<f32> = (0..12).map(|at| (at % 4 * 3 + at / 4 + 1) as f32).collect();
        assert_eq!(source.grad().unwrap().to_vec::<f32>().unwrap(), want);

        let row = Tensor::from_iter([1.0f32, 2.0, 3.0], &[1, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let spread = row.expand(&[4, 3]).unwrap();

        materialize(&spread)
            .unwrap()
            .mul(&weights)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        // Every replica of a column adds its weight: columns sum 1+4+7+10, 2+5+8+11, 3+6+9+12.
        assert_eq!(
            row.grad().unwrap().to_vec::<f32>().unwrap(),
            [22.0, 26.0, 30.0]
        );
    }
}
