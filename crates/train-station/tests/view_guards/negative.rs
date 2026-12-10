//! Negative-step views: composition, materialization, assignment and gradients.
use crate::common::*;

fn check_reversed<T: train_station::Element + PartialEq + std::fmt::Debug>(dtype: &Dtype) {
    let label = format!("{:?}", dtype.identity());
    let base = make(&[3, 4], dtype);
    let values = base.to_vec::<T>().unwrap();
    let at = |row: usize, column: usize| values[row * 4 + column];
    let reversed = base.index(&reverse(2)).unwrap();
    let want: Vec<T> = (0..3)
        .rev()
        .flat_map(|row| (0..4).rev().map(move |column| (row, column)))
        .map(|(row, column)| at(row, column))
        .collect();

    assert_eq!(reversed.shape(), [3, 4], "{label}");
    assert!(
        reversed
            .layout()
            .byte_strides()
            .iter()
            .all(|&stride| stride < 0),
        "{label}"
    );
    assert_eq!(reversed.to_vec::<T>().unwrap(), want, "{label}");

    // A negative-stride map is observed only by gathering.
    assert_eq!(
        kind(reversed.host_read::<T>()),
        ErrorKind::Layout,
        "{label}"
    );

    let packed = reversed.contiguous().unwrap();
    assert!(packed.layout().is_contiguous(), "{label}");
    assert_eq!(packed.host_read::<T>().unwrap().as_slice(), want, "{label}");
    let base_address = base.host_read::<T>().unwrap().as_slice().as_ptr() as usize;
    let packed_address = packed.host_read::<T>().unwrap().as_slice().as_ptr() as usize;
    assert_ne!(base_address, packed_address, "{label}");
    let compact = reversed.compact().unwrap();
    assert_eq!(
        compact.host_read::<T>().unwrap().as_slice(),
        want,
        "{label}"
    );

    // The reshape family needs a compact source.
    assert_eq!(kind(reversed.reshape(&[12])), ErrorKind::Layout, "{label}");
    assert_eq!(kind(reversed.flatten(0, -1)), ErrorKind::Layout, "{label}");
    assert_eq!(
        packed.reshape(&[12]).unwrap().to_vec::<T>().unwrap(),
        want,
        "{label}"
    );

    // Views of a reversed view read the same coordinates.
    let transposed = reversed.transpose(0, 1).unwrap();
    let want_transposed: Vec<T> = (0..4)
        .flat_map(|column| (0..3).map(move |row| (row, column)))
        .map(|(row, column)| at(2 - row, 3 - column))
        .collect();
    assert_eq!(
        transposed.to_vec::<T>().unwrap(),
        want_transposed,
        "{label}"
    );
    let narrowed = reversed.narrow(1, 1, 2).unwrap();
    let want_narrowed: Vec<T> = (0..3)
        .flat_map(|row| (1..3).map(move |column| (row, column)))
        .map(|(row, column)| at(2 - row, 3 - column))
        .collect();
    assert_eq!(narrowed.to_vec::<T>().unwrap(), want_narrowed, "{label}");
    let selected = reversed.select(0, 0).unwrap();
    assert_eq!(
        selected.to_vec::<T>().unwrap(),
        (0..4).map(|column| at(2, 3 - column)).collect::<Vec<T>>(),
        "{label}"
    );

    // Reversing twice restores the logical order.
    let twice = reversed.index(&reverse(2)).unwrap();
    assert_eq!(twice.to_vec::<T>().unwrap(), values, "{label}");

    // Iteration and axis iteration follow the logical order.
    let items: Vec<T> = reversed
        .iter()
        .map(|item| item.to_vec::<T>().unwrap()[0])
        .collect();
    assert_eq!(items, want, "{label}");
    for (row, item) in reversed.iter_axis(0).unwrap().enumerate() {
        assert_eq!(
            item.to_vec::<T>().unwrap(),
            (0..4)
                .map(|column| at(2 - row, 3 - column))
                .collect::<Vec<T>>(),
            "{label}"
        );
    }

    // An expanded reversed row repeats it.
    let row = make(&[1, 4], dtype);
    let row_values = row.to_vec::<T>().unwrap();
    let wide = row.index(&reverse(2)).unwrap().expand(&[3, 4]).unwrap();
    let want_wide: Vec<T> = (0..3)
        .flat_map(|_| (0..4).rev().map(|column| row_values[column]))
        .collect();
    assert_eq!(wide.to_vec::<T>().unwrap(), want_wide, "{label}");

    // An empty reversed selection keeps its shape.
    let empty = base
        .index(&[
            IndexSpec::Slice {
                start: Some(0),
                end: Some(2),
                step: -1,
            },
            IndexSpec::Ellipsis,
        ])
        .unwrap();
    assert_eq!(empty.shape(), [0, 4], "{label}");
    assert!(empty.to_vec::<T>().unwrap().is_empty(), "{label}");
}

#[test]
fn reversed_views_of_every_dtype_compose_with_the_view_family_and_materialization() {
    check_reversed::<f32>(&F32_DTYPE);
    check_reversed::<f64>(&F64_DTYPE);
    check_reversed::<train_station::F16>(&F16_DTYPE);
    check_reversed::<train_station::Bf16>(&BF16_DTYPE);
    check_reversed::<train_station::C64>(&C64_DTYPE);
    check_reversed::<train_station::C128>(&C128_DTYPE);
    check_reversed::<train_station::Bool>(&BOOL_DTYPE);
    check_reversed::<i8>(&I8_DTYPE);
    check_reversed::<i16>(&I16_DTYPE);
    check_reversed::<i32>(&I32_DTYPE);
    check_reversed::<i64>(&I64_DTYPE);
    check_reversed::<i128>(&I128_DTYPE);
    check_reversed::<u8>(&U8_DTYPE);
    check_reversed::<u16>(&U16_DTYPE);
    check_reversed::<u32>(&U32_DTYPE);
    check_reversed::<u64>(&U64_DTYPE);
    check_reversed::<u128>(&U128_DTYPE);
}

#[test]
fn reversed_views_feed_joins_selections_and_scatter_in_logical_order() {
    let base = make(&[3, 4], &I64_DTYPE);
    let values = base.to_vec::<i64>().unwrap();
    let reversed = base.index(&reverse(2)).unwrap();
    let logical: Vec<i64> = values.iter().rev().copied().collect();

    let joined = Tensor::concatenate(&[&reversed, &base], 0).unwrap();
    let mut want = logical.clone();
    want.extend(&values);
    assert_eq!(joined.to_vec::<i64>().unwrap(), want);

    let stacked = Tensor::stack(&[&reversed, &reversed], 0).unwrap();
    assert_eq!(stacked.shape(), [2, 3, 4]);
    assert_eq!(&stacked.to_vec::<i64>().unwrap()[12..], logical);

    // The index is a reversed view as well.
    let order = Tensor::from_iter([0i64, 1, 2], &[3]).unwrap();
    let backwards = order.index(&reverse(1)).unwrap();
    let rows = base.index_select(0, &backwards).unwrap();
    assert_eq!(
        rows.to_vec::<i64>().unwrap(),
        [&values[8..], &values[4..8], &values[..4]].concat()
    );

    let table = reversed.index_select(1, &order.narrow(0, 0, 2).unwrap());
    assert_eq!(
        table.unwrap().to_vec::<i64>().unwrap(),
        (0..3)
            .flat_map(|row| [values[(2 - row) * 4 + 3], values[(2 - row) * 4 + 2]])
            .collect::<Vec<i64>>()
    );

    let gather_index = Tensor::from_iter([0i64, 0, 1, 2, 3, 3, 1, 0, 2, 2, 0, 0], &[3, 4]).unwrap();
    let gathered = reversed
        .gather(1, &gather_index.index(&reverse(2)).unwrap())
        .unwrap();

    let source = reversed.to_vec::<i64>().unwrap();
    let index = gather_index
        .index(&reverse(2))
        .unwrap()
        .to_vec::<i64>()
        .unwrap();
    let want_gather: Vec<i64> = index
        .iter()
        .enumerate()
        .map(|(at, &column)| source[(at / 4) * 4 + column as usize])
        .collect();

    assert_eq!(gathered.to_vec::<i64>().unwrap(), want_gather);

    let mask = Tensor::from_bool_slice(&[true, false, true, true]).unwrap();
    let picked = reversed
        .masked_select(&mask.index(&reverse(1)).unwrap())
        .unwrap();
    let mask_values = [true, true, false, true];
    let want_picked: Vec<i64> = source
        .iter()
        .enumerate()
        .filter(|(at, _)| mask_values[at % 4])
        .map(|(_, &value)| value)
        .collect();
    assert_eq!(picked.to_vec::<i64>().unwrap(), want_picked);
}

#[test]
fn assignment_through_a_negative_step_lands_on_the_reversed_positions() {
    let mut target = make(&[2, 4], &I64_DTYPE);
    let alias = target.clone();
    let before = target.to_vec::<i64>().unwrap();
    let value = Tensor::from_iter([100i64, 101, 102, 103], &[4]).unwrap();

    target
        .set_index_(
            &[
                IndexSpec::Index(1),
                IndexSpec::Slice {
                    start: None,
                    end: None,
                    step: -1,
                },
            ],
            &value,
        )
        .unwrap();

    let mut want = before.clone();
    want[4..].copy_from_slice(&[103, 102, 101, 100]);
    assert_eq!(target.to_vec::<i64>().unwrap(), want);

    // An earlier handle keeps the previous allocation's bytes.
    assert_eq!(alias.to_vec::<i64>().unwrap(), before);

    // A strided negative selection with a step of two.
    let mut sparse = make(&[1, 5], &I64_DTYPE);
    let pair = Tensor::from_iter([7i64, 8], &[2]).unwrap();
    let old = sparse.to_vec::<i64>().unwrap();

    sparse
        .set_index_(
            &[
                IndexSpec::Index(0),
                IndexSpec::Slice {
                    start: None,
                    end: Some(0),
                    step: -2,
                },
            ],
            &pair,
        )
        .unwrap();

    assert_eq!(
        sparse.to_vec::<i64>().unwrap(),
        [old[0], old[1], 8, old[3], 7]
    );
}

#[test]
fn gradients_route_through_negative_step_chains_by_the_logical_map() {
    let base = Tensor::from_iter((0..12).map(|at| at as f32 * 0.5 + 1.0), &[3, 4])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let chain = base
        .index(&reverse(2))
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .narrow(1, 1, 2)
        .unwrap();
    assert_eq!(chain.shape(), [4, 2]);

    // chain[i][j] = base[2 - (j + 1)][3 - i]
    let map: Vec<usize> = (0..4)
        .flat_map(|i| (0..2).map(move |j| (2 - (j + 1)) * 4 + (3 - i)))
        .collect();
    let source = base.to_vec::<f32>().unwrap();
    assert_eq!(
        chain.to_vec::<f32>().unwrap(),
        map.iter().map(|&at| source[at]).collect::<Vec<_>>()
    );

    let weights = Tensor::from_iter((0..8).map(|at| (at + 1) as f32), &[4, 2]).unwrap();
    chain
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let mut want = vec![0.0f32; 12];
    for (position, &at) in map.iter().enumerate() {
        want[at] += (position + 1) as f32;
    }

    assert_eq!(base.grad().unwrap().to_vec::<f32>().unwrap(), want);

    // A reversed row, expanded: every replica adds into the one source slot.
    let row = Tensor::from_iter([1.0f32, 2.0, 3.0], &[1, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let wide = row.index(&reverse(2)).unwrap().expand(&[2, 3]).unwrap();
    let weights = Tensor::from_iter([1.0f32, 2.0, 3.0, 10.0, 20.0, 30.0], &[2, 3]).unwrap();

    wide.mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(
        row.grad().unwrap().to_vec::<f32>().unwrap(),
        [33.0, 22.0, 11.0]
    );

    // Unfolding a reversed vector overlaps its windows and accumulates by position.
    let line = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[4])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let windows = line
        .index(&reverse(1))
        .unwrap()
        .unfold(Unfold::new(0, 2, 1))
        .unwrap();
    assert_eq!(
        windows.to_vec::<f32>().unwrap(),
        [4.0, 3.0, 3.0, 2.0, 2.0, 1.0]
    );
    windows.sum().unwrap().backward().unwrap();
    assert_eq!(
        line.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 2.0, 2.0, 1.0]
    );
}

#[test]
fn tracked_typed_negative_step_views_preserve_nonuniform_cotangents() {
    check_reversed_gradient(&F64_DTYPE, (0..6).map(|at| at as f64 + 0.25).collect());
    check_reversed_gradient(
        &F16_DTYPE,
        (0..6)
            .map(|at| train_station::F16::from_f32(at as f32 + 0.25))
            .collect(),
    );
    check_reversed_gradient(
        &BF16_DTYPE,
        (0..6)
            .map(|at| train_station::Bf16::from_f32(at as f32 + 0.25))
            .collect(),
    );
    check_reversed_gradient(
        &C64_DTYPE,
        (0..6)
            .map(|at| train_station::C64::new(0.0, at as f32 + 0.25))
            .collect(),
    );
    check_reversed_gradient(
        &C128_DTYPE,
        (0..6)
            .map(|at| train_station::C128::new(at as f64 + 0.25, -(at as f64)))
            .collect(),
    );
}

fn check_reversed_gradient<T: train_station::Element + PartialEq + std::fmt::Debug>(
    dtype: &Dtype,
    seed: Vec<T>,
) {
    let source = tracked(&[2, 3], dtype);
    let reversed = source.index(&reverse(2)).unwrap();
    assert_eq!(reversed.shape(), [2, 3]);
    assert_eq!(reversed.dtype().identity(), dtype.identity());

    reversed
        .backward_with(
            train_station::BackwardOptions::new()
                .with_seed(Tensor::from_iter(seed.iter().copied(), &[2, 3]).unwrap())
                .with_retain(false),
        )
        .unwrap();

    let gradient = source.grad().unwrap();
    assert_eq!(gradient.dtype().identity(), dtype.identity());
    assert_eq!(
        gradient.to_vec::<T>().unwrap(),
        seed.into_iter().rev().collect::<Vec<_>>()
    );
}

#[test]
fn the_reference_gap_of_nonpositive_steps_is_an_extension_with_typed_refusals() {
    // ATen rejects a nonpositive slice step; the local grammar accepts a negative one and
    // refuses zero. Extreme steps never panic: they are Index or a valid single-element view.
    let base = make(&[3, 4], &F32_DTYPE);
    let zero = IndexSpec::Slice {
        start: None,
        end: None,
        step: 0,
    };

    assert_eq!(kind(base.index(&[zero])), ErrorKind::Index);

    for step in [i64::MIN, i64::MIN + 1, i64::MAX, -4, -5] {
        let outcome = base.index(&[
            IndexSpec::Ellipsis,
            IndexSpec::Slice {
                start: None,
                end: None,
                step,
            },
        ]);

        match outcome {
            Ok(view) => {
                assert_eq!(view.shape(), [3, 1], "step {step}");
                let values = view.to_vec::<f32>().unwrap();
                let first = base.to_vec::<f32>().unwrap();
                let expected = if step < 0 { first[3] } else { first[0] };
                assert_eq!(values[0], expected, "step {step}");
            }
            Err(error) => assert!(
                matches!(error.kind(), ErrorKind::Index | ErrorKind::Layout),
                "step {step}: {error}"
            ),
        }
    }

    assert_eq!(kind(base.slice(0, range(2, 1))), ErrorKind::Index);
    assert_eq!(kind(base.narrow(0, 0, 4)), ErrorKind::Index);
}

#[test]
fn a_failed_assignment_through_a_negative_step_keeps_the_handle() {
    let mut target = make(&[2, 3], &F32_DTYPE);
    let before = target.to_vec::<f32>().unwrap();
    let wrong = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
    let specs = [
        IndexSpec::Index(0),
        IndexSpec::Slice {
            start: None,
            end: None,
            step: -1,
        },
    ];

    assert_eq!(kind(target.set_index_(&specs, &wrong)), ErrorKind::Shape);
    let other_dtype = Tensor::from_iter([1i64, 2, 3], &[3]).unwrap();
    assert_eq!(
        kind(target.set_index_(&specs, &other_dtype)),
        ErrorKind::Dtype
    );

    assert_eq!(target.to_vec::<f32>().unwrap(), before);
}
