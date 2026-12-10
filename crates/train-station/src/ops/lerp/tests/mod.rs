pub(super) mod typed;

use crate::dtype::{Bf16, C64, C128, Element, F16, F32_DTYPE};
use crate::error::ErrorKind;
use crate::gradtrack::BackwardOptions;
use crate::tensor::Tensor;

#[cfg(target_pointer_width = "64")]
#[test]
fn three_way_empty_broadcast_skips_pair_overflow() {
    check_three_way_empty_broadcast::<f32>();
    check_three_way_empty_broadcast::<f64>();
    check_three_way_empty_broadcast::<F16>();
    check_three_way_empty_broadcast::<Bf16>();
    check_three_way_empty_broadcast::<C64>();
    check_three_way_empty_broadcast::<C128>();
}

#[cfg(target_pointer_width = "64")]
fn check_three_way_empty_broadcast<T: Element>() {
    use crate::Numerics;
    use crate::kernel::{Kernel, KernelSignature};
    use crate::operation::{InferredOutputs, Operation, TensorSpec};
    use crate::ops::lerp::{Lerp, LerpCpuScalarKernel, LerpWeight};
    use crate::runtime::CPU_DEVICE;

    let dtype = T::descriptor();
    let scalar = Tensor::zeros_for(&[], dtype).unwrap();
    let extent = 1usize << 32;

    for rank in [3, 9] {
        let mut first_shape = vec![1; rank];
        let mut second_shape = vec![1; rank];
        let mut third_shape = vec![1; rank];
        first_shape[0] = extent;
        second_shape[1] = extent;
        third_shape[rank - 1] = 0;

        let first = scalar.expand(&first_shape).unwrap();
        let second = scalar.expand(&second_shape).unwrap();
        let third = Tensor::zeros_for(&third_shape, dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let mut shape = first_shape.clone();
        shape[1] = extent;
        shape[rank - 1] = 0;

        assert_eq!(
            first.layout().address_span(),
            Some((0, dtype.element_stride()))
        );
        assert_eq!(
            second.layout().address_span(),
            Some((0, dtype.element_stride()))
        );

        let inputs = [&first, &second, &third]
            .map(|input| TensorSpec::new(input.dtype().identity(), input.layout(), CPU_DEVICE));
        let attributes = LerpWeight::Tensor;
        let InferredOutputs::One(spec) = Lerp::infer(&attributes, &inputs).unwrap() else {
            panic!("a ternary operation must infer one output");
        };
        assert_eq!(spec.shape(), shape);
        assert!(LerpCpuScalarKernel.supports(
            &attributes,
            KernelSignature {
                inputs: &inputs,
                outputs: &[spec.as_borrowed()],
                numerics: Numerics::STRICT,
            },
        ));

        let output = first.lerp_tensor(&second, &third).unwrap();
        assert_eq!(output.shape(), shape);
        assert_eq!(output.dtype().identity(), dtype.identity());
        assert!(output.to_vec::<T>().unwrap().is_empty());

        // Demand only the empty operand: the other gradients would each contain 2^32 zeros.
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::zeros_for(&shape, dtype).unwrap()),
                retain: false,
            })
            .unwrap();
        let gradient = third.grad().unwrap();
        assert_eq!(gradient.shape(), third_shape);
        assert_eq!(gradient.dtype().identity(), dtype.identity());
        assert!(gradient.to_vec::<T>().unwrap().is_empty());
        assert!(first.grad().is_none());
        assert!(second.grad().is_none());

        let mut target = Tensor::zeros_for(&shape, dtype).unwrap();
        target.lerp_tensor_(&first, &second).unwrap();
        assert_eq!(target.shape(), shape);
        assert_eq!(target.dtype().identity(), dtype.identity());
        assert!(target.to_vec::<T>().unwrap().is_empty());

        let mut unchanged = first.clone();
        let error = unchanged
            .lerp_tensor_(&second, &third.detach())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Shape);
        assert!(error.to_string().contains("cannot expand the target"));
        assert_eq!(unchanged.layout(), first.layout());

        let Err(error) = first.lerp_tensor(&second, &scalar) else {
            panic!("a nonempty overflowing broadcast was accepted");
        };
        assert_eq!(error.kind(), ErrorKind::Shape);
    }
}

#[test]
fn empty_seed_returns_zeros_in_each_operand_shape() {
    check_empty_seed::<f32>();
    check_empty_seed::<f64>();
    check_empty_seed::<F16>();
    check_empty_seed::<Bf16>();
    check_empty_seed::<C64>();
    check_empty_seed::<C128>();
}

fn check_empty_seed<T: Element + PartialEq + std::fmt::Debug>() {
    let dtype = T::descriptor();
    let first = Tensor::zeros_for(&[2, 1, 1], dtype)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let second = Tensor::zeros_for(&[1, 3, 1], dtype)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let third = Tensor::zeros_for(&[1, 1, 0], dtype)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    first
        .lerp_tensor(&second, &third)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::zeros_for(&[2, 3, 0], dtype).unwrap()),
            retain: false,
        })
        .unwrap();

    let zero = Tensor::zeros_for(&[], dtype)
        .unwrap()
        .to_vec::<T>()
        .unwrap()[0];

    for input in [&first, &second, &third] {
        let gradient = input.grad().unwrap();
        assert_eq!(gradient.shape(), input.shape());
        assert_eq!(gradient.dtype().identity(), dtype.identity());
        assert_eq!(gradient.to_vec::<T>().unwrap(), vec![zero; input.numel()]);
    }
}

fn reference(start: f32, end: f32, weight: f32) -> f32 {
    let delta = end - start;
    if weight.abs() < 0.5 {
        start + weight * delta
    } else {
        end - delta * (1.0 - weight)
    }
}

#[test]
fn packed_f32_matches_both_branches_including_the_tail() {
    for count in [1usize, 3, 8, 11] {
        let start: Vec<f32> = (0..count).map(|index| index as f32 - 1.0).collect();
        let end: Vec<f32> = (0..count).map(|index| 0.25 * index as f32 + 0.1).collect();
        for weight in [0.25f32, 0.5, 1.0, 0.0] {
            let output = Tensor::from_slice(&start)
                .unwrap()
                .lerp(&Tensor::from_slice(&end).unwrap(), weight)
                .unwrap();

            let got: Vec<u32> = output
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|item| item.to_bits())
                .collect();

            let expected: Vec<u32> = start
                .iter()
                .zip(&end)
                .map(|(left, right)| reference(*left, *right, weight).to_bits())
                .collect();
            assert_eq!(got, expected, "count {count} weight {weight}");
        }
    }
}

#[test]
fn packed_f64_matches_the_half_weight_branch() {
    let start = [1.0f64, -2.0, 3.0, 4.0, 5.0];
    let end = [2.0f64, 3.0, -1.0, 0.5, 4.0];
    let weight = 0.5f64;
    let output = Tensor::from_slice(&start)
        .unwrap()
        .lerp(&Tensor::from_slice(&end).unwrap(), weight)
        .unwrap();

    let expected: Vec<u64> = start
        .iter()
        .zip(end)
        .map(|(left, right)| {
            let delta = right - left;
            (right - delta * (1.0 - weight)).to_bits()
        })
        .collect();

    let got: Vec<u64> = output
        .to_vec::<f64>()
        .unwrap()
        .iter()
        .map(|item| item.to_bits())
        .collect();
    assert_eq!(got, expected);
}

#[test]
fn a_zero_weight_does_not_skip_the_product() {
    let start = Tensor::from_slice(&[1.0f32]).unwrap();
    let end = Tensor::from_slice(&[f32::INFINITY]).unwrap();
    let output = start.lerp(&end, 0.0f32).unwrap();
    assert!(output.to_vec::<f32>().unwrap()[0].is_nan());
}

#[test]
fn broadcast_end_uses_one_value_across_the_output() {
    let start = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let end = Tensor::from_slice(&[10.0f32, 20.0]).unwrap();
    let output = start.lerp(&end, 0.25f32).unwrap();

    assert_eq!(
        output.to_vec::<f32>().unwrap(),
        [
            reference(1.0, 10.0, 0.25),
            reference(2.0, 20.0, 0.25),
            reference(3.0, 10.0, 0.25),
            reference(4.0, 20.0, 0.25)
        ]
    );
}

#[test]
fn tensor_weight_broadcasts_and_matches_the_formula() {
    let start = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let end = Tensor::from_slice(&[5.0f32, 6.0, 7.0, 8.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let weight = Tensor::from_slice(&[0.25f32, 0.75]).unwrap();

    let output = start.lerp_tensor(&end, &weight).unwrap();

    assert_eq!(
        output.to_vec::<f32>().unwrap(),
        [
            reference(1.0, 5.0, 0.25),
            reference(2.0, 6.0, 0.75),
            reference(3.0, 7.0, 0.25),
            reference(4.0, 8.0, 0.75),
        ]
    );
}

#[test]
fn half_narrows_the_f32_formula_once() {
    let start = F16::from_f32(0.1);
    let end = F16::from_f32(0.9);
    let weight = 0.75f32;
    let fused = F16::from_f32(reference(start.to_f32(), end.to_f32(), weight));
    let stepped = {
        let delta = F16::from_f32(end.to_f32() - start.to_f32());
        let complement = F16::from_f32(1.0 - weight);
        let product = F16::from_f32(delta.to_f32() * complement.to_f32());
        F16::from_f32(end.to_f32() - product.to_f32())
    };

    assert_ne!(fused.to_bits(), stepped.to_bits());

    let output = Tensor::from_slice(&[start; 8])
        .unwrap()
        .lerp(&Tensor::from_slice(&[end; 8]).unwrap(), weight)
        .unwrap();

    assert!(
        output
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .all(|item| item.to_bits() == fused.to_bits())
    );

    let wide = Tensor::from_slice(&[Bf16::from_f32(1.0)])
        .unwrap()
        .lerp(&Tensor::from_slice(&[Bf16::from_f32(3.0)]).unwrap(), 0.5f32)
        .unwrap();
    assert_eq!(wide.to_vec::<Bf16>().unwrap()[0].to_f32(), 2.0);
}

#[test]
fn complex_large_branch_uses_the_squared_magnitude() {
    let start = Tensor::from_slice(&[C64::new(1.0, 0.0)]).unwrap();
    let end = Tensor::from_slice(&[C64::new(3.0, 0.0)]).unwrap();
    let output = start.lerp(&end, C64::new(0.0, 0.5)).unwrap();
    let value = output.to_vec::<C64>().unwrap()[0];
    let delta = C64::new(2.0, 0.0);
    let complement = C64::new(1.0, -0.5);

    let expected = C64::new(3.0, 0.0) - delta * complement;

    assert_eq!(value.re.to_bits(), expected.re.to_bits());
    assert_eq!(value.im.to_bits(), expected.im.to_bits());

    let promoted = Tensor::from_slice(&[1.0f64])
        .unwrap()
        .lerp(
            &Tensor::from_slice(&[3.0f64]).unwrap(),
            C128::new(0.25, 0.0),
        )
        .unwrap();
    assert_eq!(promoted.dtype().identity().name, "c128");
}

#[test]
fn empty_output_keeps_the_broadcast_shape() {
    let start = Tensor::zeros(&[0, 3]).unwrap();
    let end = Tensor::zeros(&[1, 3]).unwrap();
    let output = start.lerp(&end, 0.5f32).unwrap();
    assert_eq!(output.shape(), &[0, 3]);
    assert!(output.dtype().identity() == F32_DTYPE.identity());
}

#[test]
fn integer_tensors_are_refused() {
    let start = Tensor::from_slice(&[1i32, 2]).unwrap();
    let end = Tensor::from_slice(&[3i32, 4]).unwrap();
    let Err(error) = start.lerp(&end, 0.5f32) else {
        panic!("integer lerp was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);
}

#[test]
fn in_place_rebinds_and_refuses_expand_or_a_dtype_change() {
    let mut target = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    target
        .lerp_(&Tensor::from_slice(&[5.0f32, 6.0]).unwrap(), 0.5f32)
        .unwrap();

    assert_eq!(target.to_vec::<f32>().unwrap(), [3.0, 4.0]);

    let mut unchanged = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let wide = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let Err(error) = unchanged.lerp_(&wide, 0.25f32) else {
        panic!("expanding lerp_ was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(unchanged.to_vec::<f32>().unwrap(), [1.0, 2.0]);

    let Err(error) = unchanged.lerp_(&unchanged.clone(), C64::new(0.0, 0.5)) else {
        panic!("dtype-changing lerp_ was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);

    assert_eq!(unchanged.to_vec::<f32>().unwrap(), [1.0, 2.0]);
}

#[test]
fn gradients_follow_the_real_and_complex_factors() {
    let start = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let end = Tensor::from_slice(&[5.0f32, 6.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    start
        .lerp(&end, 0.25f32)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[1.0f32, 1.0]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(start.grad().unwrap().to_vec::<f32>().unwrap(), [0.75, 0.75]);
    assert_eq!(end.grad().unwrap().to_vec::<f32>().unwrap(), [0.25, 0.25]);

    let rows = Tensor::ones(&[2, 2]).unwrap().requires_grad(true).unwrap();
    let column = Tensor::ones(&[2]).unwrap().requires_grad(true).unwrap();
    let weight = Tensor::from_slice(&[0.25f32, 0.5])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    rows.lerp_tensor(&column, &weight)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::ones(&[2, 2]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        rows.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.75, 0.5, 0.75, 0.5]
    );
    assert_eq!(column.grad().unwrap().to_vec::<f32>().unwrap(), [0.5, 1.0]);
    assert_eq!(weight.grad().unwrap().to_vec::<f32>().unwrap(), [0.0, 0.0]);

    let start = Tensor::from_slice(&[C64::new(1.0, 0.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let end = Tensor::from_slice(&[C64::new(1.0, 0.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let weight = Tensor::from_slice(&[C64::new(0.0, 1.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    start
        .lerp_tensor(&end, &weight)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C64::new(1.0, 0.0)]).unwrap()),
            retain: false,
        })
        .unwrap();

    let start_grad = start.grad().unwrap().to_vec::<C64>().unwrap()[0];
    let end_grad = end.grad().unwrap().to_vec::<C64>().unwrap()[0];
    let weight_grad = weight.grad().unwrap().to_vec::<C64>().unwrap()[0];

    assert_eq!(start_grad.re.to_bits(), 1.0f32.to_bits());
    assert_eq!(start_grad.im.to_bits(), 1.0f32.to_bits());
    assert_eq!(end_grad.re.to_bits(), 0.0f32.to_bits());
    assert_eq!(end_grad.im.to_bits(), (-1.0f32).to_bits());
    assert_eq!(weight_grad.re.to_bits(), 0.0f32.to_bits());
    assert_eq!(weight_grad.im.to_bits(), 0.0f32.to_bits());
}

#[test]
fn promoted_complex_weight_reduces_and_projects_gradients() {
    let start = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let end = Tensor::from_slice(&[3.0f32, 5.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let weight = Tensor::from_iter([C64::new(0.25, 0.5)], &[])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed = Tensor::from_slice(&[C64::new(2.0, 1.0), C64::new(-1.0, 2.0)]).unwrap();

    start
        .lerp_tensor(&end, &weight)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(start.grad().unwrap().to_vec::<f32>().unwrap(), [1.0, -1.75]);
    assert_eq!(end.grad().unwrap().to_vec::<f32>().unwrap(), [1.0, 0.75]);

    let weight_grad = weight.grad().unwrap().to_vec::<C64>().unwrap()[0];
    assert_eq!(weight_grad.re.to_bits(), 1.0f32.to_bits());
    assert_eq!(weight_grad.im.to_bits(), 8.0f32.to_bits());
}
