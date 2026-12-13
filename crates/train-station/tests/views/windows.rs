//! `narrow`, `slice`, `select` and `unfold`.
use super::*;

fn range(start: usize, end: usize) -> SliceRange {
    SliceRange::new(start, end)
}

#[test]
fn narrow_and_slice_values_and_gradients_zero_fill_outside_the_window() {
    check_view(
        (&[5], &[3]),
        |base| base.narrow(0, 1, 3).unwrap(),
        |at| vec![at[0] + 1],
    );
    check_view(
        (&[5], &[3]),
        |base| base.slice(-1, range(2, 5)).unwrap(),
        |at| vec![at[0] + 2],
    );
    check_view(
        (&[2, 4], &[2, 2]),
        |base| base.narrow(1, 1, 2).unwrap(),
        |at| vec![at[0], at[1] + 1],
    );
    check_view(
        (&[2, 4], &[1, 4]),
        |base| base.slice(-2, range(1, 2)).unwrap(),
        |at| vec![at[0] + 1, at[1]],
    );

    // Full, empty-at-start, empty-at-end and empty-in-the-middle windows.
    check_view(
        (&[4], &[4]),
        |base| base.narrow(0, 0, 4).unwrap(),
        |at| at.to_vec(),
    );
    check_view(
        (&[4], &[0]),
        |base| base.narrow(0, 0, 0).unwrap(),
        |_| vec![0],
    );
    check_view(
        (&[4], &[0]),
        |base| base.narrow(0, 4, 0).unwrap(),
        |_| vec![0],
    );
    check_view(
        (&[4], &[0]),
        |base| base.narrow(0, 2, 0).unwrap(),
        |_| vec![0],
    );

    // A window on a transposed base and a window of a window.
    check_view(
        (&[2, 3], &[2, 2]),
        |base| base.transpose(0, 1).unwrap().narrow(0, 1, 2).unwrap(),
        |at| vec![at[1], at[0] + 1],
    );
    check_view(
        (&[6], &[2]),
        |base| base.narrow(0, 1, 4).unwrap().narrow(0, 1, 2).unwrap(),
        |at| vec![at[0] + 2],
    );

    // An empty axis admits only the empty window.
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(empty.narrow(0, 0, 0).unwrap().shape(), &[0, 3]);
    assert_eq!(empty.narrow(1, 1, 2).unwrap().shape(), &[0, 2]);
    assert_eq!(kind(empty.narrow(0, 0, 1)), ErrorKind::Index);
    assert_eq!(kind(empty.narrow(0, -1, 0)), ErrorKind::Index);

    // A negative start selects the same window as the positive origin.
    check_view(
        (&[5], &[3]),
        |base| base.narrow(0, -4, 3).unwrap(),
        |at| vec![at[0] + 1],
    );
    check_view(
        (&[5], &[1]),
        |base| base.narrow(0, -1, 1).unwrap(),
        |at| vec![at[0] + 4],
    );
    check_view(
        (&[4], &[0]),
        |base| base.narrow(0, -1, 0).unwrap(),
        |_| vec![0],
    );

    // `start == -size` is the first index, the same window as `start == 0`.
    check_view(
        (&[4], &[4]),
        |base| base.narrow(0, -4, 4).unwrap(),
        |at| at.to_vec(),
    );
}

#[test]
fn narrow_and_slice_refuse_bad_dims_and_ranges_as_index() {
    let base = plain(&[2, 4]);
    for (dim, start, end) in [
        (1, 3, 2),
        (1, 0, 5),
        (1, 5, 5),
        (1, 0, usize::MAX),
        (1, usize::MAX, usize::MAX),
        (0, 0, 3),
        (0, 3, 3),
    ] {
        assert_eq!(kind(base.slice(dim, range(start, end))), ErrorKind::Index);
    }

    for (dim, start, length) in [
        (1, 3, 2),
        (1, 0, 5),
        (1, 5, 0),
        (1, 0, usize::MAX),
        (1, i64::MAX, 0),
        (1, i64::MIN, 0),
        (1, -5, 0),
        (1, -1, 2),
        (0, 0, 3),
        (0, 3, 0),
        (0, -3, 0),
    ] {
        assert_eq!(kind(base.narrow(dim, start, length)), ErrorKind::Index);
    }

    for dim in [2, -3, isize::MIN, isize::MAX] {
        assert_eq!(kind(base.narrow(dim, 0, 1)), ErrorKind::Index);
        assert_eq!(kind(base.slice(dim, range(0, 1))), ErrorKind::Index);
    }

    let scalar = Tensor::scalar(1.0f32).unwrap();
    assert_eq!(kind(scalar.narrow(0, 0, 1)), ErrorKind::Index);
    assert_eq!(kind(scalar.slice(-1, range(0, 0))), ErrorKind::Index);

    // The valid boundaries of the same tensor still work after the refusals.
    assert_eq!(base.narrow(1, 4, 0).unwrap().shape(), &[2, 0]);
    assert_eq!(base.narrow(1, -1, 1).unwrap().shape(), &[2, 1]);
    assert_eq!(
        base.slice(-2, range(0, 2))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        values(8)
    );
}

#[test]
fn select_drops_the_axis_wraps_negative_indices_and_refuses_the_rest() {
    check_view(
        (&[3, 4], &[4]),
        |base| base.select(0, 1).unwrap(),
        |at| vec![1, at[0]],
    );
    check_view(
        (&[3, 4], &[4]),
        |base| base.select(0, -1).unwrap(),
        |at| vec![2, at[0]],
    );
    check_view(
        (&[3, 4], &[3]),
        |base| base.select(1, 2).unwrap(),
        |at| vec![at[0], 2],
    );
    check_view(
        (&[3, 4], &[3]),
        |base| base.select(-1, -4).unwrap(),
        |at| vec![at[0], 0],
    );
    check_view(
        (&[2, 3, 4], &[2, 4]),
        |base| base.select(1, -2).unwrap(),
        |at| vec![at[0], 1, at[1]],
    );
    check_view((&[5], &[]), |base| base.select(0, 3).unwrap(), |_| vec![3]);
    check_view(
        (&[2, 1], &[2]),
        |base| base.select(-1, 0).unwrap(),
        |at| vec![at[0], 0],
    );
    check_view(
        (&[0, 3], &[0]),
        |base| base.select(1, 2).unwrap(),
        |_| vec![0, 0],
    );

    let base = plain(&[3, 4]);
    for index in [3, 4, -4, i64::MAX, i64::MIN] {
        assert_eq!(
            kind(base.select(0, index)),
            ErrorKind::Index,
            "index {index}"
        );
    }

    for dim in [2, -3, isize::MIN, isize::MAX] {
        assert_eq!(kind(base.select(dim, 0)), ErrorKind::Index);
    }

    assert_eq!(
        kind(Tensor::scalar(1.0f32).unwrap().select(0, 0)),
        ErrorKind::Index
    );

    // No index selects from an empty axis.
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    for index in [0, -1] {
        assert_eq!(kind(empty.select(0, index)), ErrorKind::Index);
    }
    assert_eq!(empty.select(1, -1).unwrap().shape(), &[0]);
}

#[test]
fn unfold_windows_overlap_leave_gaps_and_scatter_add_their_gradient() {
    let unfold =
        |dim, size, step| move |base: &Tensor| base.unfold(Unfold::new(dim, size, step)).unwrap();

    // The window axis is appended and the unfolded axis keeps the window count.
    check_view((&[5], &[3, 3]), unfold(0, 3, 1), |at| vec![at[0] + at[1]]);
    check_view((&[5], &[2, 3]), unfold(0, 3, 2), |at| {
        vec![2 * at[0] + at[1]]
    });
    check_view((&[7], &[2, 3]), unfold(-1, 3, 4), |at| {
        vec![4 * at[0] + at[1]]
    });
    check_view((&[5], &[2, 2]), unfold(0, 2, 3), |at| {
        vec![3 * at[0] + at[1]]
    });
    check_view((&[5], &[1, 5]), unfold(0, 5, 1), |at| vec![at[1]]);
    check_view((&[5], &[5, 1]), unfold(0, 1, 1), |at| vec![at[0]]);
    check_view((&[5], &[2, 1]), unfold(0, 1, 4), |at| vec![4 * at[0]]);
    check_view((&[2, 5], &[2, 3, 3]), unfold(1, 3, 1), |at| {
        vec![at[0], at[1] + at[2]]
    });
    check_view((&[5, 2], &[2, 2, 3]), unfold(0, 3, 2), |at| {
        vec![2 * at[0] + at[2], at[1]]
    });
    check_view((&[2, 4, 3], &[2, 2, 3, 2]), unfold(-2, 2, 2), |at| {
        vec![at[0], 2 * at[1] + at[3], at[2]]
    });

    // Windows of a transposed and of a sliced parent follow the parent's logical order.
    check_view(
        (&[3, 4], &[2, 3, 2]),
        |base| {
            base.transpose(0, 1)
                .unwrap()
                .unfold(Unfold::new(0, 2, 2))
                .unwrap()
        },
        |at| vec![at[1], 2 * at[0] + at[2]],
    );

    // An empty parent axis gives no windows only through a size that fits.
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(
        empty.unfold(Unfold::new(1, 2, 1)).unwrap().shape(),
        &[0, 2, 2]
    );
    assert_eq!(kind(empty.unfold(Unfold::new(0, 1, 1))), ErrorKind::Index);

    let base = plain(&[5]);
    assert_eq!(kind(base.unfold(Unfold::new(0, 3, 0))), ErrorKind::Index);
    assert_eq!(kind(base.unfold(Unfold::new(0, 6, 1))), ErrorKind::Index);
    assert_eq!(
        kind(base.unfold(Unfold::new(0, usize::MAX, 1))),
        ErrorKind::Index
    );
    assert_eq!(kind(base.unfold(Unfold::new(1, 1, 1))), ErrorKind::Index);
    assert_eq!(kind(base.unfold(Unfold::new(-2, 1, 1))), ErrorKind::Index);
    assert_eq!(
        kind(base.unfold(Unfold::new(isize::MIN, 1, 1))),
        ErrorKind::Index
    );

    // Step beyond the axis keeps one window.
    let wide = base.unfold(Unfold::new(0, 2, usize::MAX)).unwrap();
    assert_eq!(wide.shape(), &[1, 2]);
    assert_eq!(wide.to_vec::<f32>().unwrap(), [1.0, 1.25]);
}
