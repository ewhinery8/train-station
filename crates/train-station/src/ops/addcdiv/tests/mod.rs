pub(super) mod typed;

use crate::dtype::{Bf16, Bool, C64, C64_DTYPE, C128, Element, F16, F32_DTYPE};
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
    use crate::ops::addcdiv::{Addcdiv, AddcdivCpuScalarKernel, AddcdivScalar};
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
        let attributes = AddcdivScalar::Int(1);
        let InferredOutputs::One(spec) = Addcdiv::infer(&attributes, &inputs).unwrap() else {
            panic!("a ternary operation must infer one output");
        };
        assert_eq!(spec.shape(), shape);
        assert!(AddcdivCpuScalarKernel.supports(
            &attributes,
            KernelSignature {
                inputs: &inputs,
                outputs: &[spec.as_borrowed()],
                numerics: Numerics::STRICT,
            },
        ));

        let output = first.addcdiv(&second, &third).unwrap();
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
        target.addcdiv_(&first, &second).unwrap();
        assert_eq!(target.shape(), shape);
        assert_eq!(target.dtype().identity(), dtype.identity());
        assert!(target.to_vec::<T>().unwrap().is_empty());

        let mut unchanged = first.clone();
        let error = unchanged.addcdiv_(&second, &third.detach()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Shape);
        assert!(error.to_string().contains("cannot expand the target"));
        assert_eq!(unchanged.layout(), first.layout());

        let Err(error) = first.addcdiv(&second, &scalar) else {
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
        .addcdiv(&second, &third)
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

#[allow(
    clippy::too_many_arguments,
    reason = "the bit oracle takes self, t1, t2 and the scalar value"
)]
fn bits(values: &[f32], t1: &[f32], t2: &[f32], value: f32) -> Vec<u32> {
    values
        .iter()
        .zip(t1)
        .zip(t2)
        .map(|((left, mid), right)| (left + (value * mid) / right).to_bits())
        .collect()
}

#[test]
fn packed_f32_matches_the_rounded_quotient_including_the_tail() {
    let value = 1.25f32;
    for count in [1usize, 3, 8, 11] {
        let left: Vec<f32> = (0..count).map(|index| index as f32 - 1.0).collect();
        let mid: Vec<f32> = (0..count).map(|index| 0.5 * index as f32 + 1.0).collect();
        let right: Vec<f32> = (0..count).map(|index| 1.0 + index as f32).collect();

        let output = Tensor::from_slice(&left)
            .unwrap()
            .addcdiv_scaled(
                &Tensor::from_slice(&mid).unwrap(),
                &Tensor::from_slice(&right).unwrap(),
                value,
            )
            .unwrap();
        let got: Vec<u32> = output
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|item| item.to_bits())
            .collect();

        assert_eq!(got, bits(&left, &mid, &right, value), "count {count}");
    }
}

#[test]
fn packed_f64_matches_the_rounded_quotient() {
    let value = 1.5f64;
    let left = [1.0f64, -2.0, 3.0, 4.0, 5.0];
    let mid = [2.0f64, 3.0, -1.0, 0.5, 4.0];
    let right = [0.5f64, 2.0, 2.0, 3.0, -1.0];

    let output = Tensor::from_slice(&left)
        .unwrap()
        .addcdiv_scaled(
            &Tensor::from_slice(&mid).unwrap(),
            &Tensor::from_slice(&right).unwrap(),
            value,
        )
        .unwrap();
    let expected: Vec<u64> = left
        .iter()
        .zip(mid)
        .zip(right)
        .map(|((item, mid), right)| (item + (value * mid) / right).to_bits())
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
fn broadcast_t2_uses_one_value_across_the_output() {
    let left = Tensor::from_slice(&[1.0f32, 2.0, 1.0, 2.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let t1 = Tensor::from_slice(&[3.0f32, 4.0])
        .unwrap()
        .reshape(&[2, 1])
        .unwrap();
    let t2 = Tensor::from_slice(&[2.0f32]).unwrap();

    let output = left.addcdiv(&t1, &t2).unwrap();
    assert_eq!(output.to_vec::<f32>().unwrap(), [2.5, 3.5, 3.0, 4.0]);
}

#[test]
fn empty_output_keeps_the_broadcast_shape() {
    let input = Tensor::zeros(&[0, 3]).unwrap();
    let output = input.addcdiv(&input, &input).unwrap();
    assert_eq!(output.shape(), &[0, 3]);
    assert_eq!(output.numel(), 0);
}

#[test]
fn signed_zero_follows_the_add_and_a_zero_divisor_is_ieee() {
    let negative = Tensor::from_slice(&[-0.0f32]).unwrap();
    let zero = Tensor::from_slice(&[0.0f32]).unwrap();
    let one = Tensor::from_slice(&[1.0f32]).unwrap();

    let sum = negative.addcdiv_scaled(&zero, &one, -1.0f32).unwrap();
    assert_eq!(
        sum.to_vec::<f32>().unwrap()[0].to_bits(),
        (-0.0f32).to_bits()
    );

    let positive = negative.addcdiv(&zero, &one).unwrap();
    assert_eq!(
        positive.to_vec::<f32>().unwrap()[0].to_bits(),
        0.0f32.to_bits()
    );

    let infinite = zero.addcdiv(&one, &zero).unwrap();
    assert_eq!(
        infinite.to_vec::<f32>().unwrap()[0].to_bits(),
        f32::INFINITY.to_bits()
    );
    let nan = zero.addcdiv(&zero, &zero).unwrap();
    assert!(nan.to_vec::<f32>().unwrap()[0].is_nan());
}

#[test]
fn integer_factors_are_refused_and_a_float_partner_divides() {
    let left = Tensor::from_slice(&[2i32]).unwrap();
    let t1 = Tensor::from_slice(&[3i32]).unwrap();
    let t2 = Tensor::from_slice(&[4i32]).unwrap();

    let Err(error) = left.addcdiv_scaled(&t1, &t2, 1.5f32) else {
        panic!("integer addcdiv was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);

    let Err(error) = left.addcdiv(&t1, &t2) else {
        panic!("integer addcdiv was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);

    let mixed = Tensor::from_slice(&[2.0f32])
        .unwrap()
        .addcdiv(&t1, &Tensor::from_slice(&[2.0f32]).unwrap())
        .unwrap();
    assert!(mixed.dtype().identity() == F32_DTYPE.identity());
    assert_eq!(mixed.to_vec::<f32>().unwrap(), [3.5]);
}

#[test]
fn bool_factors_are_refused_and_a_float_partner_is_f32() {
    let left = Tensor::from_slice(&[Bool(0)]).unwrap();
    let ones = Tensor::from_slice(&[Bool(1)]).unwrap();
    let Err(error) = left.addcdiv_scaled(&ones, &ones, 2.0f32) else {
        panic!("bool addcdiv was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);

    let output = left
        .addcdiv_scaled(&ones, &Tensor::from_slice(&[2.0f32]).unwrap(), 2.0f32)
        .unwrap();
    assert!(output.dtype().identity() == F32_DTYPE.identity());
    assert_eq!(output.to_vec::<f32>().unwrap(), [1.0]);
}

#[test]
fn half_narrows_the_f32_quotient_once() {
    let value = 1.3f32;
    let term = F16::from_f32(0.3);
    let base = F16::from_f32(0.1);
    let fused = F16::from_f32(base.to_f32() + (value * term.to_f32()) / term.to_f32());
    let first = F16::from_f32(value * term.to_f32());
    let second = F16::from_f32(first.to_f32() / term.to_f32());
    let stepped = F16::from_f32(base.to_f32() + second.to_f32());

    assert_ne!(fused.to_bits(), stepped.to_bits());

    let bases = vec![base; 8];
    let terms = vec![term; 8];
    let output = Tensor::from_slice(&bases)
        .unwrap()
        .addcdiv_scaled(
            &Tensor::from_slice(&terms).unwrap(),
            &Tensor::from_slice(&terms).unwrap(),
            value,
        )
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
        .addcdiv_scaled(
            &Tensor::from_slice(&[Bf16::from_f32(6.0)]).unwrap(),
            &Tensor::from_slice(&[Bf16::from_f32(3.0)]).unwrap(),
            1.0f32,
        )
        .unwrap();
    assert_eq!(wide.to_vec::<Bf16>().unwrap()[0].to_f32(), 3.0);
}

#[test]
fn complex_quotient_matches_the_left_associated_product() {
    let output = Tensor::from_slice(&[C64::new(1.0, 0.0)])
        .unwrap()
        .addcdiv_scaled(
            &Tensor::from_slice(&[C64::new(2.0, 0.0)]).unwrap(),
            &Tensor::from_slice(&[C64::new(0.0, 1.0)]).unwrap(),
            C64::new(1.0, 0.0),
        )
        .unwrap();

    let value = output.to_vec::<C64>().unwrap()[0];
    assert_eq!(value.re.to_bits(), 1.0f32.to_bits());
    assert_eq!(value.im.to_bits(), (-2.0f32).to_bits());

    let promoted = Tensor::from_slice(&[1.0f32])
        .unwrap()
        .addcdiv_scaled(
            &Tensor::from_slice(&[2.0f32]).unwrap(),
            &Tensor::from_slice(&[1.0f32]).unwrap(),
            C64::new(0.0, 1.0),
        )
        .unwrap();
    assert!(promoted.dtype().identity() == C64_DTYPE.identity());
    let promoted = promoted.to_vec::<C64>().unwrap()[0];
    assert_eq!(promoted.re.to_bits(), 1.0f32.to_bits());
    assert_eq!(promoted.im.to_bits(), 2.0f32.to_bits());
}

#[test]
fn in_place_rebinds_and_refuses_expand_or_a_dtype_change() {
    let mut target = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    target
        .addcdiv_(
            &Tensor::from_slice(&[2.0f32, 6.0]).unwrap(),
            &Tensor::from_slice(&[2.0f32, 3.0]).unwrap(),
        )
        .unwrap();
    assert_eq!(target.to_vec::<f32>().unwrap(), [2.0, 4.0]);

    let mut unchanged = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let wide = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let Err(error) = unchanged.addcdiv_(&wide, &wide) else {
        panic!("expanding addcdiv_ was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(unchanged.to_vec::<f32>().unwrap(), [1.0, 2.0]);

    let mut integers = Tensor::from_slice(&[1i32, 2]).unwrap();
    let factors = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let Err(error) = integers.addcdiv_scaled_(&factors, &factors, 1.5f32) else {
        panic!("dtype-changing addcdiv_ was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(integers.to_vec::<i32>().unwrap(), [1, 2]);
}

#[test]
fn gradients_of_same_shape_and_a_broadcast_factor() {
    let left = Tensor::ones(&[2]).unwrap().requires_grad(true).unwrap();
    let t1 = Tensor::ones(&[2]).unwrap().requires_grad(true).unwrap();
    let t2 = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.addcdiv_scaled(&t1, &t2, 2.0f32)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::ones(&[2]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), [1.0, 1.0]);
    assert_eq!(t1.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 1.0]);
    assert_eq!(t2.grad().unwrap().to_vec::<f32>().unwrap(), [-2.0, -0.5]);

    let rows = Tensor::ones(&[2, 2]).unwrap().requires_grad(true).unwrap();
    let factor = Tensor::ones(&[2]).unwrap().requires_grad(true).unwrap();
    let other = Tensor::ones(&[2, 2]).unwrap();

    rows.addcdiv(&factor, &other)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::ones(&[2, 2]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(factor.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 2.0]);
}

#[test]
fn complex_factor_gradient_conjugates_the_quotient() {
    let t1 = Tensor::from_slice(&[C64::new(0.0, 1.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let t2 = Tensor::from_slice(&[C64::new(1.0, -1.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    Tensor::from_slice(&[C64::new(0.0, 0.0)])
        .unwrap()
        .addcdiv(&t1, &t2)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C64::new(1.0, 0.0)]).unwrap()),
            retain: false,
        })
        .unwrap();

    let numerator = t1.grad().unwrap().to_vec::<C64>().unwrap()[0];
    assert_eq!(numerator.re.to_bits(), 0.5f32.to_bits());
    assert_eq!(numerator.im.to_bits(), (-0.5f32).to_bits());
    let denominator = t2.grad().unwrap().to_vec::<C64>().unwrap()[0];
    assert_eq!(denominator.re.to_bits(), 0.5f32.to_bits());
    assert_eq!(denominator.im.to_bits(), 0.0f32.to_bits());
}
