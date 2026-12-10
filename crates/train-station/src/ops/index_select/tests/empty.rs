use crate::{ErrorKind, Tensor};

#[test]
fn empty_index_dtype_checks_follow_dimension_rank_and_scalar_cardinality_checks() {
    let vector = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let empty = Tensor::from_slice::<f32>(&[]).unwrap();

    assert_eq!(
        vector
            .index_select(0, &empty)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        vector
            .index_select(1, &empty)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Index
    );

    let scalar = Tensor::from_iter([1.0f32], &[]).unwrap();
    for shape in [&[0, 2][..], &[1, 1][..]] {
        let index =
            Tensor::from_iter(std::iter::repeat_n(0.0f32, shape.iter().product()), shape).unwrap();

        for source in [&vector, &scalar] {
            assert_eq!(
                source
                    .index_select(0, &index)
                    .map(|_| ())
                    .unwrap_err()
                    .kind(),
                ErrorKind::Index
            );
        }
    }

    for index in [
        Tensor::from_slice::<f32>(&[]).unwrap(),
        Tensor::from_slice(&[0.0f32, 0.0]).unwrap(),
    ] {
        assert_eq!(
            scalar
                .index_select(0, &index)
                .map(|_| ())
                .unwrap_err()
                .kind(),
            ErrorKind::Shape
        );
    }

    assert_eq!(
        scalar
            .index_select(0, &Tensor::from_slice(&[0.0f32]).unwrap())
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_selection_skips_unaddressed_slab_products_but_checks_indices() {
    use crate::dtype::Element;
    use crate::{BackwardOptions, Bf16, C64, C128, F16};

    fn check<S: Element>() {
        let shape = [1usize << 32, 1usize << 32, 0];
        let input = Tensor::from_iter(std::iter::empty::<S>(), &shape).unwrap();
        let empty_indices = Tensor::from_slice::<i64>(&[]).unwrap();

        let output = input.index_select(2, &empty_indices).unwrap();
        assert_eq!(output.shape(), shape);
        assert!(output.to_vec::<S>().unwrap().is_empty());

        let first = Tensor::from_slice(&[0i64]).unwrap();
        let selected = input.index_select(0, &first).unwrap();
        assert_eq!(selected.shape(), &[1, 1usize << 32, 0]);
        assert!(selected.to_vec::<S>().unwrap().is_empty());

        let invalid = Tensor::from_slice(&[1i64 << 32]).unwrap();
        let failed = input.index_select(0, &invalid).unwrap();
        assert_eq!(
            failed.to_vec::<S>().map(|_| ()).unwrap_err().kind(),
            ErrorKind::Index
        );

        let dtype = S::descriptor();
        if dtype.caps().real_float || dtype.caps().complex {
            let input = input.requires_grad(true).unwrap();
            let output = input.index_select(2, &empty_indices).unwrap();

            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_iter(std::iter::empty::<S>(), &shape).unwrap()),
                    retain: false,
                })
                .unwrap();

            let gradient = input.grad().unwrap();
            assert_eq!(gradient.shape(), shape);
            assert!(gradient.to_vec::<S>().unwrap().is_empty());
        }
    }

    check::<f32>();
    check::<f64>();
    check::<F16>();
    check::<Bf16>();
    check::<C64>();
    check::<C128>();
    check::<crate::Bool>();
    check::<i8>();
    check::<u8>();
    check::<i16>();
    check::<u16>();
    check::<i32>();
    check::<u32>();
    check::<i64>();
    check::<u64>();
    check::<i128>();
    check::<u128>();
}
