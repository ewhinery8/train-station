use std::fmt::Debug;

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::{BackwardOptions, ErrorKind, Tensor};

fn empty_gradients<E: Element + Debug + PartialEq>(zero: E) {
    for shape in [&[0][..], &[0, 7][..], &[5, 0, 4][..]] {
        for index in [
            Tensor::from_iter(std::iter::empty::<f32>(), shape).unwrap(),
            Tensor::from_iter(std::iter::empty::<f64>(), shape).unwrap(),
            Tensor::from_iter(std::iter::empty::<Bool>(), shape).unwrap(),
        ] {
            let source = Tensor::from_iter([zero; 6], &[2, 3])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = source.gather(-1, &index).unwrap();

            assert_eq!(output.shape(), shape);
            assert_eq!(output.dtype().identity(), source.dtype().identity());
            assert!(output.to_vec::<E>().unwrap().is_empty());

            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_iter(std::iter::empty::<E>(), shape).unwrap()),
                    retain: false,
                })
                .unwrap();

            assert_eq!(source.grad().unwrap().to_vec::<E>().unwrap(), [zero; 6]);
        }
    }
}

#[test]
fn empty_indices_skip_dtype_and_shape_checks_and_zero_source_gradients() {
    empty_gradients(0.0f32);
    empty_gradients(0.0f64);
    empty_gradients(F16::from_f32(0.0));
    empty_gradients(Bf16::from_f32(0.0));
    empty_gradients(C64::new(0.0, 0.0));
    empty_gradients(C128::new(0.0, 0.0));
}

#[test]
fn empty_indices_keep_dimension_checks_and_nonempty_indices_keep_dtype_checks() {
    let source = Tensor::from_iter([1.0f32; 6], &[2, 3]).unwrap();
    let empty = Tensor::from_slice::<Bool>(&[]).unwrap();

    for dim in [-3, 2] {
        assert_eq!(
            source.gather(dim, &empty).map(|_| ()).unwrap_err().kind(),
            ErrorKind::Index
        );
    }

    for index in [
        Tensor::from_slice(&[0.0f32]).unwrap(),
        Tensor::from_slice(&[Bool(0)]).unwrap(),
    ] {
        assert_eq!(
            source.gather(0, &index).map(|_| ()).unwrap_err().kind(),
            ErrorKind::Dtype
        );
    }

    let scalar = Tensor::from_iter([1.0f32], &[]).unwrap();
    assert!(
        scalar
            .gather(0, &empty)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .is_empty()
    );
}
