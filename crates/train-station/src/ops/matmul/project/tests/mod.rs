use crate::error::ErrorKind;
use crate::layout::SliceRange;
use crate::ops::shared::tests::test_support::bits;
use crate::tensor::Tensor;

fn zeros(shape: &[usize]) -> Tensor {
    Tensor::zeros(shape).expect("zeros")
}

#[test]
fn empty_contraction_copies_a_fused_bias_and_adds_the_rest_to_positive_zero() {
    let input = zeros(&[2, 0]);
    let weight = zeros(&[3, 0]);
    let neg = Tensor::from_slice(&[-0.0f32, -0.0, -0.0]).unwrap();

    crate::ops::matmul::kernels::pack::begin_pack_count();
    let output = input.linear(&weight, Some(&neg)).unwrap();
    let checkouts = crate::ops::matmul::kernels::pack::pack_checkouts();
    let packed = crate::ops::matmul::kernels::pack::end_pack_count();

    assert_eq!(checkouts, 0);
    assert_eq!(packed, 0);
    assert_eq!(output.shape(), &[2, 3]);
    // A rank-2 input fuses the bias into `addmm`, which copies it: `-0` stays `-0`.
    assert_eq!(bits(&output), vec![0x8000_0000; 6]);

    let pos = Tensor::from_slice(&[0.0f32, 0.0, 0.0]).unwrap();
    let finite = Tensor::from_slice(&[1.5f32, -2.0, 0.0]).unwrap();
    assert_eq!(
        bits(&input.linear(&weight, Some(&pos)).unwrap()),
        vec![0; 6]
    );
    assert_eq!(
        bits(&input.linear(&weight, Some(&finite)).unwrap()),
        [
            1.5f32.to_bits(),
            (-2.0f32).to_bits(),
            0,
            1.5f32.to_bits(),
            (-2.0f32).to_bits(),
            0
        ]
    );
    let scalar_neg = Tensor::scalar(-0.0f32).unwrap();
    let scalar_pos = Tensor::scalar(0.0f32).unwrap();
    let scalar_finite = Tensor::scalar(1.5f32).unwrap();
    assert_eq!(
        bits(&input.linear(&weight, Some(&scalar_neg)).unwrap()),
        vec![0x8000_0000; 6]
    );
    assert_eq!(
        bits(&input.linear(&weight, Some(&scalar_pos)).unwrap()),
        vec![0; 6]
    );
    assert_eq!(
        bits(&input.linear(&weight, Some(&scalar_finite)).unwrap()),
        vec![1.5f32.to_bits(); 6]
    );
    assert_eq!(bits(&input.linear(&weight, None).unwrap()), vec![0; 6]);

    let vector = zeros(&[0]);
    assert_eq!(input.linear(&vector, None).unwrap().shape(), &[2]);
    // Rank-2 biased input enters ATen's addmm path, which requires matrix weight.
    for bias in [&scalar_neg, &scalar_pos, &scalar_finite] {
        assert_eq!(
            input.linear(&vector, Some(bias)).unwrap_err().kind(),
            ErrorKind::Shape
        );
    }
    assert_eq!(bits(&input.linear(&vector, None).unwrap()), vec![0; 2]);
    let scalar_out = zeros(&[0]).linear(&vector, Some(&scalar_neg)).unwrap();
    assert_eq!(scalar_out.shape(), &[] as &[usize]);
    assert_eq!(bits(&scalar_out), vec![0]);

    // A rank-3 input fuses only a contiguous vector bias; a scalar or strided bias adds to `+0`.
    let cube = zeros(&[2, 2, 0]);
    assert_eq!(
        bits(&cube.linear(&weight, Some(&neg)).unwrap()),
        vec![0x8000_0000; 12]
    );
    assert_eq!(
        bits(&cube.linear(&weight, Some(&scalar_neg)).unwrap()),
        vec![0; 12]
    );
    let spaced = Tensor::from_iter([-0.0f32, 9.0, -0.0, 9.0, -0.0, 9.0], &[3, 2]).unwrap();
    let strided = spaced
        .slice(1, SliceRange::new(0, 1))
        .unwrap()
        .squeeze(Some(1))
        .unwrap();
    assert!(!strided.layout().is_contiguous());
    assert_eq!(
        bits(&cube.linear(&weight, Some(&strided)).unwrap()),
        vec![0; 12]
    );

    // A rank-1 input is flattened to one row and fused like any contiguous input.
    let row = zeros(&[0]);
    assert_eq!(
        bits(&row.linear(&weight, Some(&neg)).unwrap()),
        vec![0x8000_0000; 3]
    );
    assert_eq!(
        bits(&row.linear(&weight, Some(&scalar_neg)).unwrap()),
        vec![0; 3]
    );

    let bad = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let error = match input.linear(&weight, Some(&bad)) {
        Err(error) => error,
        Ok(_) => panic!("expected a shape error"),
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn empty_contraction_reads_a_strided_bias() {
    let input = zeros(&[2, 0]);
    let weight = zeros(&[3, 0]);
    let stored = Tensor::from_iter([-0.0f32, 9.0, 0.0, 9.0, 1.5, 9.0], &[3, 2]).unwrap();
    let column = stored
        .slice(1, SliceRange::new(1, 2))
        .unwrap()
        .squeeze(Some(1))
        .unwrap();
    assert!(!column.layout().is_contiguous());
    assert_eq!(column.layout().byte_offset(), 4);
    assert_eq!(column.layout().byte_strides(), &[8]);

    assert_eq!(
        bits(&input.linear(&weight, Some(&column)).unwrap()),
        vec![9.0f32.to_bits(); 6]
    );

    let signed = Tensor::from_iter([9.0f32, -0.0, 9.0, 0.0, 9.0, 1.5], &[3, 2]).unwrap();
    let signed_column = signed
        .slice(1, SliceRange::new(1, 2))
        .unwrap()
        .squeeze(Some(1))
        .unwrap();

    assert_eq!(
        bits(&input.linear(&weight, Some(&signed_column)).unwrap()),
        [
            0x8000_0000,
            0,
            1.5f32.to_bits(),
            0x8000_0000,
            0,
            1.5f32.to_bits()
        ]
    );
}

#[test]
fn empty_contraction_publishes_gradient_shapes() {
    let input = zeros(&[2, 0]).requires_grad(true).unwrap();
    let weight = zeros(&[3, 0]).requires_grad(true).unwrap();
    let bias = Tensor::from_slice(&[-0.0f32, 1.0, -0.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = input.linear(&weight, Some(&bias)).unwrap();

    assert_eq!(
        bits(&output),
        [
            0x8000_0000,
            1.0f32.to_bits(),
            0x8000_0000,
            0x8000_0000,
            1.0f32.to_bits(),
            0x8000_0000
        ]
    );

    output.sum().unwrap().backward().unwrap();
    assert_eq!(input.grad().unwrap().shape(), &[2, 0]);
    assert_eq!(weight.grad().unwrap().shape(), &[3, 0]);
    assert_eq!(bias.grad().unwrap().to_vec::<f32>().unwrap(), vec![2.0; 3]);

    let vector_input = zeros(&[0]).requires_grad(true).unwrap();
    let vector_weight = zeros(&[0]).requires_grad(true).unwrap();
    let scalar = Tensor::scalar(-0.0f32)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    vector_input
        .linear(&vector_weight, Some(&scalar))
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(vector_input.grad().unwrap().shape(), &[0]);
    assert_eq!(vector_weight.grad().unwrap().shape(), &[0]);
    assert_eq!(scalar.grad().unwrap().shape(), &[] as &[usize]);
    assert_eq!(scalar.grad().unwrap().to_vec::<f32>().unwrap(), vec![1.0]);
}
