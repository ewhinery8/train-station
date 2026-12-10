//! The reshape family.
use super::*;

#[test]
fn a_non_compact_source_is_refused_as_layout_and_recovers_through_contiguous() {
    let base = plain(&[2, 3]);
    let sources = [
        base.transpose(0, 1).unwrap(),
        base.narrow(1, 1, 2).unwrap(),
        plain(&[1, 3]).expand(&[2, 3]).unwrap(),
        base.permute(&[1, 0]).unwrap(),
    ];

    for source in sources {
        assert_eq!(kind(source.reshape(&[source.numel()])), ErrorKind::Layout);
        assert_eq!(kind(source.flatten(0, -1)), ErrorKind::Layout);

        let expected = source.to_vec::<f32>().unwrap();
        let packed = source.contiguous().unwrap();
        assert_eq!(
            packed
                .reshape(&[expected.len()])
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            expected
        );
        assert_eq!(
            packed.flatten(0, -1).unwrap().to_vec::<f32>().unwrap(),
            expected
        );
    }

    // A compact window (an offset into one row range) is still reshapeable.
    let rows = base.narrow(0, 1, 1).unwrap();
    assert_eq!(
        rows.reshape(&[3]).unwrap().to_vec::<f32>().unwrap(),
        [1.75, 2.0, 2.25]
    );
    assert_eq!(
        base.select(0, 1)
            .unwrap()
            .flatten(0, -1)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.75, 2.0, 2.25]
    );
}

#[test]
fn empty_and_rank_zero_inputs_reshape_by_element_count() {
    let empty = Tensor::zeros(&[0, 3]).unwrap();

    for shape in [&[3, 0][..], &[0][..], &[0, 0, 5][..], &[2, 0, 2][..]] {
        let reshaped = empty.reshape(shape).unwrap();
        assert_eq!(reshaped.shape(), shape);
        assert!(reshaped.to_vec::<f32>().unwrap().is_empty());
    }

    assert_eq!(kind(empty.reshape(&[1])), ErrorKind::Shape);
    assert_eq!(kind(empty.reshape(&[])), ErrorKind::Shape);
    assert_eq!(empty.flatten(0, -1).unwrap().shape(), &[0]);

    let scalar = Tensor::scalar(3.0f32).unwrap();
    assert_eq!(scalar.flatten(0, -1).unwrap().shape(), &[1]);
    assert_eq!(scalar.reshape(&[1, 1]).unwrap().shape(), &[1, 1]);
    assert_eq!(scalar.reshape(&[]).unwrap().shape(), &[] as &[usize]);
    assert_eq!(kind(scalar.reshape(&[2])), ErrorKind::Shape);
    assert_eq!(kind(scalar.reshape(&[0])), ErrorKind::Shape);
    let one = plain(&[1]);
    assert_eq!(one.reshape(&[]).unwrap().to_vec::<f32>().unwrap(), [1.0]);
    assert_eq!(kind(plain(&[2]).reshape(&[])), ErrorKind::Shape);
    assert_eq!(kind(plain(&[6]).reshape(&[2, 2])), ErrorKind::Shape);
}

#[test]
fn squeeze_and_unsqueeze_wrap_dims_and_refuse_out_of_range_ones() {
    let base = plain(&[1, 3, 1]);
    assert_eq!(base.squeeze(None).unwrap().shape(), &[3]);
    assert_eq!(base.squeeze(Some(0)).unwrap().shape(), &[3, 1]);
    assert_eq!(base.squeeze(Some(-1)).unwrap().shape(), &[1, 3]);
    assert_eq!(base.squeeze(Some(2)).unwrap().shape(), &[1, 3]);
    assert_eq!(base.squeeze(Some(-3)).unwrap().shape(), &[3, 1]);

    // A non-singleton axis is left alone.
    let kept = base.squeeze(Some(1)).unwrap();
    assert_eq!(kept.shape(), &[1, 3, 1]);
    assert_eq!(kept.to_vec::<f32>().unwrap(), [1.0, 1.25, 1.5]);
    assert_eq!(kind(base.squeeze(Some(3))), ErrorKind::Index);
    assert_eq!(kind(base.squeeze(Some(-4))), ErrorKind::Index);
    assert_eq!(kind(base.squeeze(Some(isize::MAX))), ErrorKind::Index);
    assert_eq!(plain(&[1, 1]).squeeze(None).unwrap().rank(), 0);
    assert_eq!(
        Tensor::zeros(&[1, 0, 1])
            .unwrap()
            .squeeze(None)
            .unwrap()
            .shape(),
        &[0]
    );
    assert_eq!(
        Tensor::zeros(&[0, 1])
            .unwrap()
            .squeeze(Some(1))
            .unwrap()
            .shape(),
        &[0]
    );

    // A rank-0 tensor accepts dims 0 and -1 and nothing else.
    let scalar = Tensor::scalar(2.0f32).unwrap();
    for dim in [0, -1] {
        assert_eq!(scalar.squeeze(Some(dim)).unwrap().rank(), 0);
    }
    assert_eq!(kind(scalar.squeeze(Some(1))), ErrorKind::Index);
    assert_eq!(kind(scalar.squeeze(Some(-2))), ErrorKind::Index);
    assert_eq!(scalar.squeeze(None).unwrap().rank(), 0);

    let matrix = plain(&[2, 3]);
    for (dim, shape) in [
        (0, [1, 2, 3]),
        (1, [2, 1, 3]),
        (2, [2, 3, 1]),
        (-1, [2, 3, 1]),
        (-2, [2, 1, 3]),
        (-3, [1, 2, 3]),
    ] {
        let inserted = matrix.unsqueeze(dim).unwrap();
        assert_eq!(inserted.shape(), shape, "unsqueeze({dim})");
        assert_eq!(
            inserted.to_vec::<f32>().unwrap(),
            matrix.to_vec::<f32>().unwrap()
        );
    }

    assert_eq!(kind(matrix.unsqueeze(3)), ErrorKind::Index);
    assert_eq!(kind(matrix.unsqueeze(-4)), ErrorKind::Index);
    assert_eq!(kind(matrix.unsqueeze(isize::MIN)), ErrorKind::Index);
    assert_eq!(kind(matrix.unsqueeze(isize::MAX)), ErrorKind::Index);
    assert_eq!(scalar.unsqueeze(0).unwrap().shape(), &[1]);
    assert_eq!(scalar.unsqueeze(-1).unwrap().shape(), &[1]);
    assert_eq!(kind(scalar.unsqueeze(1)), ErrorKind::Index);
    assert_eq!(kind(scalar.unsqueeze(-2)), ErrorKind::Index);

    // Inserting into an empty tensor keeps zero elements and the zero extent.
    let empty = Tensor::zeros(&[0, 2]).unwrap().unsqueeze(1).unwrap();
    assert_eq!(empty.shape(), &[0, 1, 2]);
}

#[test]
fn compact_views_alias_the_base_and_a_copy_does_not() {
    let base = plain(&[2, 3]);
    let base_read = base.host_read::<f32>().unwrap();
    let start = base_read.as_slice().as_ptr();

    let views = [
        base.reshape(&[3, 2]).unwrap(),
        base.flatten(0, -1).unwrap(),
        base.unsqueeze(1).unwrap(),
        base.unsqueeze(0).unwrap().squeeze(Some(0)).unwrap(),
        plain(&[1, 6]).reshape(&[6]).unwrap(),
    ];

    for (at, view) in views.iter().enumerate() {
        let read = view.host_read::<f32>().unwrap();
        if at < 4 {
            assert_eq!(read.as_slice().as_ptr(), start, "view {at}");
            assert_eq!(read.as_slice(), base_read.as_slice());
        }
    }

    let second_row = base.narrow(0, 1, 1).unwrap();
    let selected = base.select(0, 1).unwrap();
    for view in [&second_row, &selected] {
        let read = view.host_read::<f32>().unwrap();
        // One row of three f32 elements in.
        assert_eq!(read.as_slice().as_ptr(), start.wrapping_add(3));
    }

    // contiguous() of a compact tensor is the same handle; of a strided one, a new buffer.
    let same = base.contiguous().unwrap();
    assert_eq!(same.host_read::<f32>().unwrap().as_slice().as_ptr(), start);
    let copy = base.transpose(0, 1).unwrap().contiguous().unwrap();
    let copy_read = copy.host_read::<f32>().unwrap();
    assert_ne!(copy_read.as_slice().as_ptr(), start);
    assert_eq!(copy_read.as_slice(), [1.0, 1.75, 1.25, 2.0, 1.5, 2.25]);

    // A strided view never offers a host read and never evaluates into a copy.
    let strided = base.transpose(0, 1).unwrap();
    assert_eq!(kind(strided.host_read::<f32>()), ErrorKind::Layout);

    // The view outlives its base handle.
    let kept = base.reshape(&[6]).unwrap();
    drop((base, base_read, views, second_row, selected));
    assert_eq!(kept.to_vec::<f32>().unwrap(), values(6));
}

#[test]
fn gradients_return_through_reshape_flatten_squeeze_and_unsqueeze_by_element() {
    let cases: [(&[usize], &[usize]); 4] = [
        (&[2, 3], &[3, 2]),
        (&[2, 3], &[6]),
        (&[6], &[2, 3]),
        (&[2, 3], &[1, 2, 1, 3]),
    ];

    for (base_shape, view_shape) in cases {
        check_view(
            (base_shape, view_shape),
            |base| base.reshape(view_shape).unwrap(),
            |coordinate| unravel(base_shape, linear(view_shape, coordinate)),
        );
    }

    check_view(
        (&[2, 3], &[6]),
        |base| base.flatten(0, -1).unwrap(),
        |at| vec![at[0] / 3, at[0] % 3],
    );
    check_view(
        (&[1, 3, 1], &[3]),
        |base| base.squeeze(None).unwrap(),
        |at| vec![0, at[0], 0],
    );
    check_view(
        (&[1, 3, 1], &[3, 1]),
        |base| base.squeeze(Some(0)).unwrap(),
        |at| vec![0, at[0], 0],
    );
    check_view(
        (&[2, 3], &[2, 1, 3]),
        |base| base.unsqueeze(-2).unwrap(),
        |at| vec![at[0], at[2]],
    );
    check_view(
        (&[2, 3], &[1, 2, 3]),
        |base| base.unsqueeze(0).unwrap(),
        |at| vec![at[1], at[2]],
    );

    // Empty parents give empty views and a zero gradient of the parent's shape.
    check_view(
        (&[0, 3], &[3, 0]),
        |base| base.reshape(&[3, 0]).unwrap(),
        |_| vec![0, 0],
    );
}
