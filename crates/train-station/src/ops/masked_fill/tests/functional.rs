use crate::ops::shared::tests::test_support::{flags, floats};
use crate::{BF16_DTYPE, BackwardOptions, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, Tensor};

#[test]
fn functional_broadcasts_self_and_mask_without_mutating_aliases() {
    let base = floats(&[99.0, 1.0, 2.0, 3.0], &[1, 4]);
    let input = base.narrow(1, 1, 3).unwrap();
    let mask = flags(&[false, true, true, false], &[2, 2])
        .narrow(1, 1, 1)
        .unwrap();

    let output = input.masked_fill(&mask, -1.0).unwrap();
    assert_eq!(output.shape(), &[2, 3]);
    assert_eq!(
        output.to_vec::<f32>().unwrap(),
        [-1.0, -1.0, -1.0, 1.0, 2.0, 3.0]
    );
    assert_eq!(base.to_vec::<f32>().unwrap(), [99.0, 1.0, 2.0, 3.0]);
    assert_eq!(input.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);

    let mut inplace = input.clone();
    assert_eq!(
        inplace.masked_fill_(&mask, -1.0).unwrap_err().kind(),
        ErrorKind::Shape
    );
    assert_eq!(inplace.shape(), &[1, 3]);
}

#[test]
fn functional_empty_and_rank_zero_shapes_and_refusals() {
    let scalar = Tensor::scalar(8.0f32).unwrap();
    for (masked, expected) in [(true, -1.0), (false, 8.0)] {
        let result = scalar.masked_fill(&flags(&[masked], &[]), -1.0).unwrap();
        assert_eq!(result.shape(), &[]);
        assert_eq!(result.to_vec::<f32>().unwrap(), [expected]);
    }

    let vector_mask = flags(&[true, false, true], &[3]);
    assert_eq!(
        scalar
            .masked_fill(&vector_mask, -1.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [-1.0, 8.0, -1.0]
    );

    let input = floats(&[1.0, 2.0, 3.0], &[1, 3]);
    let empty = input.masked_fill(&flags(&[], &[0, 1]), 0.0).unwrap();
    assert_eq!(empty.shape(), &[0, 3]);
    assert!(empty.to_vec::<f32>().unwrap().is_empty());

    let empty_self = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(
        empty_self.masked_fill(&vector_mask, 0.0).unwrap().shape(),
        &[0, 3]
    );
    assert_eq!(
        input
            .masked_fill(&flags(&[true; 2], &[2]), 0.0)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        input.masked_fill(&input, 0.0).err().unwrap().kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn functional_seeded_vjp_sums_broadcast_axes_and_accepts_a_leaf() {
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let input = floats(&[1.0, 2.0, 3.0], &[1, 3])
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = input
            .masked_fill(&flags(&[true, false], &[2, 1]), 7.0)
            .unwrap();

        assert_eq!(output.dtype(), dtype);
        let seed = floats(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], &[3, 2])
            .transpose(0, 1)
            .unwrap()
            .cast(dtype)
            .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();

        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype(), dtype);
        assert_eq!(gradient.shape(), &[1, 3]);
        assert_eq!(
            gradient.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
            [4.0, 5.0, 6.0]
        );
    }
}

#[test]
fn functional_empty_broadcast_returns_a_typed_zero_vjp() {
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let input = floats(&[1.0, 2.0, 3.0], &[1, 3])
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        input
            .masked_fill(&flags(&[], &[0, 1]), 0.0)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype(), dtype);
        assert_eq!(gradient.shape(), &[1, 3]);
        assert_eq!(
            gradient.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
            [0.0; 3]
        );
    }
}

#[test]
fn functional_scalar_self_reduces_a_seeded_mask_to_a_scalar_gradient() {
    let input = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
    let output = input
        .masked_fill(&flags(&[true, false, false, true], &[2, 2]), 0.0)
        .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(floats(&[1.0, 2.0, 3.0, 4.0], &[2, 2])),
            ..BackwardOptions::default()
        })
        .unwrap();

    let gradient = input.grad().unwrap();
    assert_eq!(gradient.shape(), &[]);
    assert_eq!(gradient.to_vec::<f32>().unwrap(), [5.0]);
}

#[test]
fn functional_complex_broadcast_reduces_a_seeded_vjp_without_conjugating() {
    complex_broadcast::<crate::C64>();
    complex_broadcast::<crate::C128>();
}

fn complex_broadcast<C: crate::dtype::Complex>() {
    let input = Tensor::from_iter([C::from_parts(1.0, 2.0); 2], &[1, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = input
        .masked_fill(&flags(&[true, false], &[2, 1]), 0.0)
        .unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_iter([C::from_parts(3.0, -4.0); 4], &[2, 2]).unwrap()),
            ..BackwardOptions::default()
        })
        .unwrap();

    let gradient = input.grad().unwrap();
    assert_eq!(gradient.shape(), &[1, 2]);
    assert_eq!(gradient.dtype(), C::descriptor());
    assert_eq!(
        gradient
            .to_vec::<C>()
            .unwrap()
            .into_iter()
            .map(crate::dtype::Complex::parts)
            .collect::<Vec<_>>(),
        [(3.0, -4.0); 2]
    );
}
