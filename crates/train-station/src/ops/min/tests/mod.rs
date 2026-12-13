//! Min and max: empty domains, tie-split gradient, tie cotangent zero signs and strided multi-axis VJP scatter.

pub(super) mod allocation;
pub(super) mod integer_tests;
pub(super) mod overload_tests;
pub(super) mod real_tests;
pub(super) mod tile;
pub(super) mod wide;

use crate::error::ErrorKind;
use crate::gradtrack::BackwardOptions;
use crate::ops::shared::reduction::ReduceOptions;
use crate::tensor::Tensor;

#[test]
fn empty_domain_errors_and_ties_split_the_gradient() {
    let error = match Tensor::zeros(&[0, 3])
        .unwrap()
        .min_dims(&ReduceOptions::new([0isize], false))
    {
        Ok(_) => panic!("empty min must fail"),
        Err(error) => error,
    };
    assert_eq!(error.kind(), ErrorKind::Execution);

    let empty_out = Tensor::zeros(&[2, 0])
        .unwrap()
        .min_dims(&ReduceOptions::new([0isize], false))
        .unwrap();
    assert_eq!(empty_out.shape(), &[0]);

    let input = Tensor::from_slice(&[1.0f32, 3.0, 1.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .min_dims(&ReduceOptions::all())
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<f32>().unwrap(),
        vec![0.5, 0.0, 0.5]
    );

    let zeros = Tensor::from_slice(&[f32::from_bits(0x8000_0000), 0.0]).unwrap();
    let bits = zeros
        .min_dims(&ReduceOptions::all())
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0]
        .to_bits();
    assert_eq!(bits, 0x8000_0000);

    let payload = f32::from_bits(0x7fc0_0001);
    let nan = Tensor::from_slice(&[1.0f32, payload])
        .unwrap()
        .min_dims(&ReduceOptions::all())
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0]
        .to_bits();
    assert_eq!(nan, 0x7fc0_0001);
}

#[test]
fn infinite_cotangent_reaches_every_tied_extremum() {
    for reduce in [Tensor::min_dims, Tensor::max_dims] {
        let input = Tensor::from_slice(&[1.0f32, 1.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        reduce(&input, &ReduceOptions::all())
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(f32::INFINITY).unwrap()),
                ..BackwardOptions::default()
            })
            .unwrap();

        let grad = input.grad().unwrap().to_vec::<f32>().unwrap();
        assert_eq!(grad[0].to_bits(), f32::INFINITY.to_bits());
        assert_eq!(grad[1].to_bits(), f32::INFINITY.to_bits());
    }
}

#[test]
fn negative_cotangent_is_split_between_ties() {
    for reduce in [Tensor::min_dims, Tensor::max_dims] {
        let input = Tensor::from_slice(&[1.0f32, 1.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        reduce(&input, &ReduceOptions::all())
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(-1.0f32).unwrap()),
                ..BackwardOptions::default()
            })
            .unwrap();

        let grad = input.grad().unwrap().to_vec::<f32>().unwrap();
        assert_eq!(grad[0].to_bits(), (-0.5f32).to_bits());
        assert_eq!(grad[1].to_bits(), (-0.5f32).to_bits());
    }
}

#[test]
fn strided_multi_axis_vjp_scatters_to_the_logical_place() {
    let parent = Tensor::from_iter(
        [
            5.0f32, 2.0, 100.0, 100.0, 4.0, 7.0, 100.0, 100.0, 2.0, 9.0, 100.0, 100.0, 1.0, 1.0,
            100.0, 100.0,
        ],
        &[2, 2, 4],
    )
    .unwrap();
    let input = parent
        .slice(2, crate::layout::SliceRange::new(0, 2))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    assert!(!input.layout().is_contiguous());
    let seed = strided_seed([3.0, -1.0]);

    assert_eq!(
        scatter_bits(&input, seed.clone(), true),
        finite_min_gradient()
    );
    assert_eq!(scatter_bits(&input, seed, false), finite_max_gradient());

    let bits = scatter_bits(
        &input,
        strided_seed([f32::INFINITY, f32::NEG_INFINITY]),
        true,
    );
    assert_eq!(bits[1], f32::INFINITY.to_bits());
    assert_eq!(bits[4], f32::INFINITY.to_bits());
    assert_eq!(bits[6], f32::NEG_INFINITY.to_bits());
    assert_eq!(bits[7], f32::NEG_INFINITY.to_bits());

    for index in [0, 2, 3, 5] {
        assert!(f32::from_bits(bits[index]).is_nan());
    }
}

fn scatter_bits(input: &Tensor, seed: Tensor, minimum: bool) -> Vec<u32> {
    input.zero_grad().unwrap();
    let options = ReduceOptions::new([0isize, -1], false);
    let reduced = if minimum {
        input.min_dims(&options).unwrap()
    } else {
        input.max_dims(&options).unwrap()
    };

    reduced
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..BackwardOptions::default()
        })
        .unwrap();

    let grad = input.grad().unwrap();
    assert!(grad.layout().is_contiguous());
    assert_eq!(grad.shape(), &[2, 2, 2]);
    grad.to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn strided_seed(logical: [f32; 2]) -> Tensor {
    let parent = Tensor::from_iter([logical[0], 50.0, logical[1], 50.0], &[2, 2]).unwrap();
    let column = parent
        .slice(1, crate::layout::SliceRange::new(0, 1))
        .unwrap();
    let seed = column.squeeze(Some(1)).unwrap();

    assert_eq!(seed.shape(), &[2]);
    assert!(!seed.layout().is_contiguous());

    seed
}

fn finite_min_gradient() -> Vec<u32> {
    vec![
        0.0f32.to_bits(),
        1.5f32.to_bits(),
        (-0.0f32).to_bits(),
        (-0.0f32).to_bits(),
        1.5f32.to_bits(),
        0.0f32.to_bits(),
        (-0.5f32).to_bits(),
        (-0.5f32).to_bits(),
    ]
}

fn finite_max_gradient() -> Vec<u32> {
    vec![
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        (-0.0f32).to_bits(),
        (-1.0f32).to_bits(),
        0.0f32.to_bits(),
        3.0f32.to_bits(),
        (-0.0f32).to_bits(),
        (-0.0f32).to_bits(),
    ]
}
