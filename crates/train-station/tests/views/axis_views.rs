//! `permute`, `transpose` and `expand`.
use super::*;

#[test]
fn permute_and_transpose_values_and_gradients_follow_the_axis_map() {
    check_view(
        (&[2, 3], &[3, 2]),
        |base| base.transpose(0, 1).unwrap(),
        |at| vec![at[1], at[0]],
    );
    check_view(
        (&[2, 3], &[3, 2]),
        |base| base.transpose(-1, -2).unwrap(),
        |at| vec![at[1], at[0]],
    );
    check_view(
        (&[2, 3, 4], &[2, 3, 4]),
        |base| base.transpose(1, 1).unwrap(),
        |at| at.to_vec(),
    );
    check_view(
        (&[2, 3, 4], &[4, 3, 2]),
        |base| base.transpose(0, 2).unwrap(),
        |at| vec![at[2], at[1], at[0]],
    );

    // permute dims[a] names the source axis that becomes view axis a.
    check_view(
        (&[2, 3, 4], &[4, 2, 3]),
        |base| base.permute(&[2, 0, 1]).unwrap(),
        |at| vec![at[1], at[2], at[0]],
    );
    check_view(
        (&[2, 3, 4], &[3, 4, 2]),
        |base| base.permute(&[1, -1, 0]).unwrap(),
        |at| vec![at[2], at[0], at[1]],
    );
    check_view(
        (&[2, 3, 4], &[2, 3, 4]),
        |base| base.permute(&[0, 1, 2]).unwrap(),
        |at| at.to_vec(),
    );

    // Empty extents and singletons keep the order and an empty gradient.
    check_view(
        (&[0, 3], &[3, 0]),
        |base| base.transpose(0, 1).unwrap(),
        |at| vec![at[1], at[0]],
    );
    check_view(
        (&[2, 0, 3], &[3, 2, 0]),
        |base| base.permute(&[2, 0, 1]).unwrap(),
        |at| vec![at[1], at[2], at[0]],
    );

    // Composed twice, the pair is the identity on values and on gradient.
    check_view(
        (&[2, 3, 4], &[2, 3, 4]),
        |base| {
            base.permute(&[2, 0, 1])
                .unwrap()
                .permute(&[1, 2, 0])
                .unwrap()
        },
        |at| at.to_vec(),
    );

    let base = plain(&[2, 3]);
    assert_eq!(kind(base.transpose(2, 0)), ErrorKind::Index);
    assert_eq!(kind(base.transpose(0, -3)), ErrorKind::Index);
    assert_eq!(kind(base.permute(&[0])), ErrorKind::Shape);
    assert_eq!(kind(base.permute(&[0, 1, 0])), ErrorKind::Shape);
    assert_eq!(kind(base.permute(&[0, 0])), ErrorKind::Index);
    assert_eq!(kind(base.permute(&[1, -1])), ErrorKind::Index);
    assert_eq!(kind(base.permute(&[0, 2])), ErrorKind::Index);
    assert_eq!(kind(base.permute(&[isize::MIN, 0])), ErrorKind::Index);

    let scalar = Tensor::scalar(1.0f32).unwrap();
    assert_eq!(scalar.permute(&[]).unwrap().rank(), 0);
    assert_eq!(
        scalar.transpose(0, -1).unwrap().to_vec::<f32>().unwrap(),
        [1.0]
    );
    assert_eq!(kind(scalar.transpose(1, 0)), ErrorKind::Index);
}

#[test]
fn expand_broadcasts_and_its_gradient_sums_every_replica() {
    check_view(
        (&[3], &[2, 3]),
        |base| base.expand(&[2, 3]).unwrap(),
        |at| vec![at[1]],
    );
    check_view(
        (&[2, 1], &[2, 3]),
        |base| base.expand(&[2, 3]).unwrap(),
        |at| vec![at[0], 0],
    );
    check_view(
        (&[1, 3], &[4, 3]),
        |base| base.expand(&[4, 3]).unwrap(),
        |at| vec![0, at[1]],
    );
    check_view(
        (&[1, 1], &[2, 3]),
        |base| base.expand(&[2, 3]).unwrap(),
        |_| vec![0, 0],
    );
    check_view(
        (&[2, 1, 3], &[2, 4, 3]),
        |base| base.expand(&[2, 4, 3]).unwrap(),
        |at| vec![at[0], 0, at[2]],
    );
    check_view(
        (&[2, 1, 3], &[5, 2, 4, 3]),
        |base| base.expand(&[5, 2, 4, 3]).unwrap(),
        |at| vec![at[1], 0, at[3]],
    );
    check_view(
        (&[], &[2, 2]),
        |base| base.expand(&[2, 2]).unwrap(),
        |_| vec![],
    );
    check_view(
        (&[2, 3], &[2, 3]),
        |base| base.expand(&[2, 3]).unwrap(),
        |at| at.to_vec(),
    );

    // A singleton may expand to zero, a new leading axis may be zero, and the gradient of
    // the empty view is a zero of the parent's shape.
    check_view(
        (&[1, 3], &[0, 3]),
        |base| base.expand(&[0, 3]).unwrap(),
        |at| vec![0, at[1]],
    );
    check_view(
        (&[2, 3], &[0, 2, 3]),
        |base| base.expand(&[0, 2, 3]).unwrap(),
        |at| vec![at[1], at[2]],
    );

    let base = plain(&[2, 1]);
    assert_eq!(kind(base.expand(&[3, 3])), ErrorKind::Shape);
    assert_eq!(kind(base.expand(&[3])), ErrorKind::Shape);
    assert_eq!(kind(base.expand(&[])), ErrorKind::Shape);
    assert_eq!(kind(plain(&[3]).expand(&[0])), ErrorKind::Shape);
    assert_eq!(
        kind(Tensor::zeros(&[0]).unwrap().expand(&[2])),
        ErrorKind::Shape
    );

    // A zero extent only matches itself.
    assert_eq!(
        Tensor::zeros(&[0, 1])
            .unwrap()
            .expand(&[0, 4])
            .unwrap()
            .shape(),
        &[0, 4]
    );
    assert_eq!(
        kind(Tensor::zeros(&[0, 1]).unwrap().expand(&[3, 4])),
        ErrorKind::Shape
    );
}

#[test]
fn a_composed_chain_routes_the_gradient_through_every_view() {
    // narrow -> unsqueeze -> expand -> permute over a leaf; sources by coordinates.
    check_view(
        (&[3, 4], &[2, 2, 2]),
        |base| {
            base.narrow(-1, 1, 2)
                .unwrap()
                .unsqueeze(1)
                .unwrap()
                .expand(&[3, 2, 2])
                .unwrap()
                .permute(&[1, -1, 0])
                .unwrap()
                .narrow(2, 1, 2)
                .unwrap()
        },
        |at| vec![at[2] + 1, at[1] + 1],
    );
}
