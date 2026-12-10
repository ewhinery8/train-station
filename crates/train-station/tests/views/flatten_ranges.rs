//! Inclusive flatten ranges, strict layout checks, aliasing and seeded adjoints.

use train_station::{BackwardOptions, ErrorKind, Tensor};

#[test]
fn flatten_every_rank_four_range_preserves_values_and_aliases() {
    let storage = Tensor::from_iter((0..180).map(|value| value as f32), &[3, 3, 4, 5]).unwrap();
    let source = storage.narrow(0, 1, 2).unwrap();
    let read = source.host_read::<f32>().unwrap();
    let cases: [(isize, isize, &[usize]); 10] = [
        (0, 0, &[2, 3, 4, 5]),
        (0, 1, &[6, 4, 5]),
        (0, 2, &[24, 5]),
        (0, 3, &[120]),
        (1, 1, &[2, 3, 4, 5]),
        (1, 2, &[2, 12, 5]),
        (1, 3, &[2, 60]),
        (2, 2, &[2, 3, 4, 5]),
        (2, 3, &[2, 3, 20]),
        (3, 3, &[2, 3, 4, 5]),
    ];

    for (start, end, shape) in cases {
        for start_dim in [start, start - 4] {
            for end_dim in [end, end - 4] {
                let view = source.flatten(start_dim, end_dim).unwrap();
                assert_eq!(view.shape(), shape, "flatten({start_dim}, {end_dim})");
                assert_eq!(view.layout().byte_offset(), source.layout().byte_offset());

                let flattened_read = view.host_read::<f32>().unwrap();
                assert_eq!(flattened_read.as_slice(), read.as_slice());
                assert_eq!(flattened_read.as_slice().as_ptr(), read.as_slice().as_ptr());
            }
        }
    }
}

#[test]
fn flatten_scalar_empty_and_heap_rank_shapes_keep_the_unmerged_axes() {
    let scalar = Tensor::scalar(7.0f32).unwrap();
    for start in [0, -1] {
        for end in [0, -1] {
            let view = scalar.flatten(start, end).unwrap();
            assert_eq!(view.shape(), &[1]);
            assert_eq!(view.to_vec::<f32>().unwrap(), [7.0]);
        }
    }

    let empty = Tensor::zeros(&[0, 1, 3, 0]).unwrap();
    let cases: [(isize, isize, &[usize]); 4] = [
        (0, -1, &[0]),
        (1, 2, &[0, 3, 0]),
        (0, 1, &[0, 3, 0]),
        (-3, -1, &[0, 0]),
    ];
    for (start, end, shape) in cases {
        let view = empty.flatten(start, end).unwrap();
        assert_eq!(view.shape(), shape);
        assert!(view.to_vec::<f32>().unwrap().is_empty());
    }

    let source = Tensor::from_iter(
        (0..24).map(|value| value as f32),
        &[2, 1, 1, 1, 1, 1, 1, 1, 1, 3, 4],
    )
    .unwrap();
    let view = source.flatten(-2, -1).unwrap();
    assert_eq!(view.shape(), &[2, 1, 1, 1, 1, 1, 1, 1, 1, 12]);
    assert_eq!(
        view.to_vec::<f32>().unwrap(),
        source.to_vec::<f32>().unwrap()
    );
}

#[test]
fn flatten_rejects_bad_dimensions_before_layout() {
    let source = Tensor::zeros(&[2, 3, 4, 5]).unwrap();
    let deferred = source.transpose(0, 1).unwrap().contiguous().unwrap();
    let strided = deferred.transpose(0, 1).unwrap();

    for start in 0..4 {
        for end in 0..start {
            for start_dim in [start, start - 4] {
                for end_dim in [end, end - 4] {
                    assert!(matches!(strided.flatten(start_dim, end_dim),
                        Err(error) if error.kind() == ErrorKind::Shape));
                }
            }
        }
    }

    for dimension in [isize::MIN, -5, 4, isize::MAX] {
        assert!(matches!(strided.flatten(dimension, 0),
            Err(error) if error.kind() == ErrorKind::Index));
        assert!(matches!(strided.flatten(0, dimension),
            Err(error) if error.kind() == ErrorKind::Index));
    }

    let scalar = Tensor::scalar(1.0f32).unwrap();
    for dimension in [isize::MIN, -2, 1, isize::MAX] {
        assert!(matches!(scalar.flatten(dimension, 0),
            Err(error) if error.kind() == ErrorKind::Index));
        assert!(matches!(scalar.flatten(0, dimension),
            Err(error) if error.kind() == ErrorKind::Index));
    }
}

#[test]
fn flatten_refuses_noncompact_sources_and_recovers_through_contiguous() {
    let base = Tensor::from_iter((0..24).map(|value| value as f32), &[2, 3, 4]).unwrap();
    for source in [
        base.transpose(0, 1).unwrap(),
        base.narrow(2, 1, 2).unwrap(),
        Tensor::scalar(2.0f32).unwrap().expand(&[2, 3, 4]).unwrap(),
    ] {
        for (start, end) in [(0, -1), (1, -1), (1, 1)] {
            assert!(matches!(source.flatten(start, end),
                Err(error) if error.kind() == ErrorKind::Layout));

            let recovered = source.contiguous().unwrap().flatten(start, end).unwrap();
            assert_eq!(
                recovered.to_vec::<f32>().unwrap(),
                source.to_vec::<f32>().unwrap()
            );
        }
    }
}

#[test]
fn flatten_checks_merged_extent_overflow_and_preserves_zero_products() {
    let empty = Tensor::zeros(&[0, 1, 1])
        .unwrap()
        .expand(&[0, usize::MAX, 2])
        .unwrap();
    assert!(matches!(empty.flatten(1, 2),
        Err(error) if error.kind() == ErrorKind::Layout));
    assert_eq!(empty.flatten(0, 2).unwrap().shape(), &[0]);

    let empty = Tensor::zeros(&[1, 1, 0, 1])
        .unwrap()
        .expand(&[usize::MAX, 2, 0, 1])
        .unwrap();
    assert_eq!(empty.flatten(0, 2).unwrap().shape(), &[0, 1]);
}

#[test]
fn flatten_partial_range_reuses_the_seeded_reshape_adjoint() {
    for shape in [&[2, 3, 4, 5][..], &[2, 0, 4, 5][..], &[][..]] {
        let count = shape.iter().product::<usize>();
        let source = Tensor::from_iter((0..count).map(|value| value as f32), shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let view = if shape.is_empty() {
            source.flatten(0, -1).unwrap()
        } else {
            source.flatten(1, -2).unwrap()
        };

        let seed = if shape.is_empty() {
            Tensor::from_iter([-8.0f32], &[1]).unwrap()
        } else {
            Tensor::from_iter(
                (0..count).map(|value| value as f32 * 0.25 - 8.0),
                &[5, count / 10, 2],
            )
            .unwrap()
            .permute(&[2, 1, 0])
            .unwrap()
        };

        let expected = seed.to_vec::<f32>().unwrap();
        view.backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .unwrap();

        let gradient = source.grad().unwrap();
        assert_eq!(gradient.shape(), shape);
        assert_eq!(gradient.to_vec::<f32>().unwrap(), expected);
    }
}
