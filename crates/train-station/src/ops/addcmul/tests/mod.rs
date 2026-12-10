pub(super) mod typed;

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16, F32_DTYPE, I32_DTYPE};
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
    use crate::ops::addcmul::{Addcmul, AddcmulCpuScalarKernel, AddcmulScalar};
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
        let attributes = AddcmulScalar::Int(1);
        let InferredOutputs::One(spec) = Addcmul::infer(&attributes, &inputs).unwrap() else {
            panic!("a ternary operation must infer one output");
        };
        assert_eq!(spec.shape(), shape);
        assert!(AddcmulCpuScalarKernel.supports(
            &attributes,
            KernelSignature {
                inputs: &inputs,
                outputs: &[spec.as_borrowed()],
                numerics: Numerics::STRICT,
            },
        ));

        let output = first.addcmul(&second, &third).unwrap();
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
        target.addcmul_(&first, &second).unwrap();
        assert_eq!(target.shape(), shape);
        assert_eq!(target.dtype().identity(), dtype.identity());
        assert!(target.to_vec::<T>().unwrap().is_empty());

        let mut unchanged = first.clone();
        let error = unchanged.addcmul_(&second, &third.detach()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Shape);
        assert!(error.to_string().contains("cannot expand the target"));
        assert_eq!(unchanged.layout(), first.layout());

        let Err(error) = first.addcmul(&second, &scalar) else {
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
        .addcmul(&second, &third)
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
        .map(|((left, mid), right)| (left + (value * mid) * right).to_bits())
        .collect()
}

#[test]
fn packed_f32_matches_the_rounded_product_including_the_tail() {
    let value = 1.25f32;
    for count in [1usize, 3, 8, 11] {
        let left: Vec<f32> = (0..count).map(|index| index as f32 - 1.0).collect();
        let mid: Vec<f32> = (0..count).map(|index| 0.5 * index as f32).collect();
        let right: Vec<f32> = (0..count).map(|index| 1.0 + index as f32).collect();

        let output = Tensor::from_slice(&left)
            .unwrap()
            .addcmul_scaled(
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
fn packed_f64_matches_the_rounded_product() {
    let value = 1.5f64;
    let left = [1.0f64, -2.0, 3.0, 4.0, 5.0];
    let mid = [2.0f64, 3.0, -1.0, 0.5, 4.0];
    let right = [0.5f64, 2.0, 2.0, 3.0, -1.0];

    let output = Tensor::from_slice(&left)
        .unwrap()
        .addcmul_scaled(
            &Tensor::from_slice(&mid).unwrap(),
            &Tensor::from_slice(&right).unwrap(),
            value,
        )
        .unwrap();
    let expected: Vec<u64> = left
        .iter()
        .zip(mid)
        .zip(right)
        .map(|((item, mid), right)| (item + (value * mid) * right).to_bits())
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
    let t2 = Tensor::from_slice(&[5.0f32]).unwrap();

    let output = left.addcmul(&t1, &t2).unwrap();
    assert_eq!(output.to_vec::<f32>().unwrap(), [16.0, 17.0, 21.0, 22.0]);
}

#[test]
fn empty_output_keeps_the_broadcast_shape() {
    let input = Tensor::zeros(&[0, 3]).unwrap();
    let output = input.addcmul(&input, &input).unwrap();
    assert_eq!(output.shape(), &[0, 3]);
    assert_eq!(output.numel(), 0);
}

#[test]
fn signed_zero_follows_the_add() {
    let negative = Tensor::from_slice(&[-0.0f32]).unwrap();
    let zero = Tensor::from_slice(&[0.0f32]).unwrap();

    let sum = negative
        .addcmul_scaled(&zero, &Tensor::from_slice(&[1.0f32]).unwrap(), -1.0f32)
        .unwrap();
    assert_eq!(
        sum.to_vec::<f32>().unwrap()[0].to_bits(),
        (-0.0f32).to_bits()
    );

    let positive = negative.addcmul(&zero, &zero).unwrap();
    assert_eq!(
        positive.to_vec::<f32>().unwrap()[0].to_bits(),
        0.0f32.to_bits()
    );
}

#[test]
fn integer_wraps_after_each_multiply() {
    let output = Tensor::from_slice(&[100i8])
        .unwrap()
        .addcmul_scaled(
            &Tensor::from_slice(&[10i8]).unwrap(),
            &Tensor::from_slice(&[10i8]).unwrap(),
            2i8,
        )
        .unwrap();
    assert_eq!(output.to_vec::<i8>().unwrap(), [44]);
}

#[test]
fn float_scalar_promotes_an_integer_tensor_and_an_integer_scalar_does_not() {
    let left = Tensor::from_slice(&[2i32]).unwrap();
    let t1 = Tensor::from_slice(&[3i32]).unwrap();
    let t2 = Tensor::from_slice(&[4i32]).unwrap();
    let floated = left.addcmul_scaled(&t1, &t2, 1.5f32).unwrap();
    assert!(floated.dtype().identity() == F32_DTYPE.identity());
    assert_eq!(floated.to_vec::<f32>().unwrap(), [20.0]);
    let whole = left.addcmul_scaled(&t1, &t2, 1.0f64).unwrap();
    assert!(whole.dtype().identity() == F32_DTYPE.identity());
    assert_eq!(whole.to_vec::<f32>().unwrap(), [14.0]);
    let stayed = left.addcmul_scaled(&t1, &t2, 1i32).unwrap();
    assert!(stayed.dtype().identity() == I32_DTYPE.identity());
    assert_eq!(stayed.to_vec::<i32>().unwrap(), [14]);
}

#[test]
fn bool_with_a_float_scalar_is_f32_and_an_integer_scalar_is_refused() {
    let left = Tensor::from_slice(&[Bool(0)]).unwrap();
    let ones = Tensor::from_slice(&[Bool(1)]).unwrap();

    let output = left.addcmul_scaled(&ones, &ones, 2.0f32).unwrap();
    assert!(output.dtype().identity() == F32_DTYPE.identity());
    assert_eq!(output.to_vec::<f32>().unwrap(), [2.0]);

    let Err(error) = left.addcmul(&ones, &ones) else {
        panic!("integer addcmul of bool was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);
}

#[test]
fn half_narrows_the_f32_product_once() {
    let value = 1.1f32;
    let term = F16::from_f32(1.1);
    let base = F16::from_f32(0.1);
    let fused = F16::from_f32(base.to_f32() + value * term.to_f32() * term.to_f32());
    let narrowed = F16::from_f32(value);
    let first = F16::from_f32(narrowed.to_f32() * term.to_f32());
    let second = F16::from_f32(first.to_f32() * term.to_f32());
    let stepped = F16::from_f32(base.to_f32() + second.to_f32());

    assert_ne!(fused.to_bits(), stepped.to_bits());

    let bases = vec![base; 8];
    let terms = vec![term; 8];
    let output = Tensor::from_slice(&bases)
        .unwrap()
        .addcmul_scaled(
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
        .addcmul_scaled(
            &Tensor::from_slice(&[Bf16::from_f32(2.0)]).unwrap(),
            &Tensor::from_slice(&[Bf16::from_f32(3.0)]).unwrap(),
            1.0f32,
        )
        .unwrap();
    assert_eq!(wide.to_vec::<Bf16>().unwrap()[0].to_f32(), 7.0);
}

#[test]
fn complex_product_is_left_associative() {
    let output = Tensor::from_slice(&[C64::new(1.0, 0.0)])
        .unwrap()
        .addcmul_scaled(
            &Tensor::from_slice(&[C64::new(2.0, 0.0)]).unwrap(),
            &Tensor::from_slice(&[C64::new(0.0, 1.0)]).unwrap(),
            C64::new(1.0, 0.0),
        )
        .unwrap();

    let value = output.to_vec::<C64>().unwrap()[0];
    assert_eq!(value.re.to_bits(), 1.0f32.to_bits());
    assert_eq!(value.im.to_bits(), 2.0f32.to_bits());
}

#[test]
fn in_place_rebinds_and_refuses_expand_or_a_dtype_change() {
    let mut target = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    target
        .addcmul_(
            &Tensor::from_slice(&[3.0f32, 4.0]).unwrap(),
            &Tensor::from_slice(&[5.0f32, 6.0]).unwrap(),
        )
        .unwrap();
    assert_eq!(target.to_vec::<f32>().unwrap(), [16.0, 26.0]);

    let mut unchanged = Tensor::from_slice(&[1i32, 2]).unwrap();
    let wide = Tensor::from_slice(&[1i32, 2, 3, 4])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let Err(error) = unchanged.addcmul_(&wide, &wide) else {
        panic!("expanding addcmul_ was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(unchanged.to_vec::<i32>().unwrap(), [1, 2]);

    let copy = unchanged.clone();
    let Err(error) = unchanged.addcmul_scaled_(&copy, &copy, 1.5f32) else {
        panic!("dtype-changing addcmul_ was accepted");
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(unchanged.to_vec::<i32>().unwrap(), [1, 2]);
}

#[test]
fn gradients_of_same_shape_and_a_broadcast_factor() {
    let left = Tensor::ones(&[2]).unwrap().requires_grad(true).unwrap();
    let t1 = Tensor::ones(&[2]).unwrap().requires_grad(true).unwrap();
    let t2 = Tensor::from_slice(&[3.0f32, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.addcmul_scaled(&t1, &t2, 2.0f32)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::ones(&[2]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), [1.0, 1.0]);
    assert_eq!(t1.grad().unwrap().to_vec::<f32>().unwrap(), [6.0, 8.0]);
    assert_eq!(t2.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 2.0]);

    let rows = Tensor::ones(&[2, 2]).unwrap().requires_grad(true).unwrap();
    let factor = Tensor::ones(&[2]).unwrap().requires_grad(true).unwrap();
    let other = Tensor::ones(&[2, 2]).unwrap();

    rows.addcmul(&factor, &other)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::ones(&[2, 2]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(factor.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 2.0]);
}

#[test]
fn complex_factor_gradient_conjugates_the_other_input() {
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
        .addcmul(&t1, &t2)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C64::new(1.0, 0.0)]).unwrap()),
            retain: false,
        })
        .unwrap();

    let grad = t1.grad().unwrap().to_vec::<C64>().unwrap()[0];
    assert_eq!(grad.re.to_bits(), 1.0f32.to_bits());
    assert_eq!(grad.im.to_bits(), 1.0f32.to_bits());
}
