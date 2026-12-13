//! In-place, fused and explicit-fusion forms of the integer-with-half operations.

use train_station::operation::TensorSpec;
use train_station::ops::{Add, Div, Mul, Sub};
use train_station::plan::{Fusion, FusionBuilder, Slot};
use train_station::{
    BOOL_DTYPE, BuiltinCpuProvider, Dtype, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError,
};

use crate::support::{HALVES, tensor, values};

/// An in-place update keeps the half; an integer or Bool target cannot take a half source.
#[test]
fn in_place_forms_keep_the_half_and_refuse_an_integer_target() {
    for half in HALVES {
        let integers = Tensor::from_slice(&[1i32, 2, 3]).unwrap();
        let scalar = Tensor::scalar(2i32).unwrap();
        let mut target = tensor(&[1.5, 2.5, 3.5], &[3], half);

        target.add_(&integers).unwrap();
        target.sub_(&integers).unwrap();
        target.mul_(&scalar).unwrap();
        target.div_(&scalar).unwrap();
        target.div_trunc_(&integers).unwrap();
        target.div_floor_(&integers).unwrap();
        target.fmod_(&integers).unwrap();

        assert_eq!(target.dtype().identity(), half.identity());
        let source = tensor(&[1.0, 1.0, 1.0], &[3], half);
        for operation in 0..5 {
            let mut integer_target = Tensor::from_slice(&[1i32, 2, 3]).unwrap();
            let outcome = match operation {
                0 => integer_target.add_(&source),
                1 => integer_target.mul_(&source),
                2 => integer_target.sub_(&source),
                3 => integer_target.div_floor_(&source),
                _ => integer_target.div_trunc_(&source),
            };
            assert_eq!(outcome.err().unwrap().kind(), ErrorKind::Dtype);
            assert_eq!(integer_target.to_vec::<i32>().unwrap(), [1, 2, 3]);
        }

        let mut flags = tensor(&[1.0, 0.0, 1.0], &[3], &BOOL_DTYPE);
        assert_eq!(flags.add_(&source).err().unwrap().kind(), ErrorKind::Dtype);
    }
}

/// A fused region infers the same half result as the eager call and agrees with the ordered
/// source application bit for bit.
#[test]
fn a_fused_region_agrees_with_the_eager_call() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for half in HALVES {
            let vector = tensor(&[1.5, -2.0, 3.0, 4098.0], &[4], half);
            let integers = Tensor::from_slice(&[1i32, 2049, -3, 7]).unwrap();
            let scalar = Tensor::scalar(2049i32).unwrap();

            let specs = |inputs: [&Tensor; 2]| {
                inputs.map(|input| {
                    TensorSpec::new(
                        input.dtype().identity(),
                        input.layout().clone(),
                        input.device().identity(),
                    )
                })
            };

            for second in [&integers, &scalar] {
                let [left, right] = specs([&vector, second]);
                let mut builder = Fusion::builder(&runtime);
                let (left, right) = (builder.input(left).unwrap(), builder.input(right).unwrap());
                let sum = builder.operation(Add, &[left, right]).unwrap()[0];
                let difference = builder.operation(Sub, &[sum, right]).unwrap()[0];
                let product = builder.operation(Mul, &[difference, right]).unwrap()[0];
                let quotient = builder.operation(Div, &[product, right]).unwrap()[0];
                let fusion = builder.finish(&[quotient]).unwrap();

                let inputs = [&vector, second];
                let fused = fusion.apply(&runtime, &inputs).unwrap();
                let source = fusion.apply_unfused(&runtime, &inputs).unwrap();

                assert_eq!(fused[0].dtype().identity(), half.identity());
                assert_eq!(source[0].dtype().identity(), half.identity());
                assert_eq!(fused[0].shape(), source[0].shape());
                let eager = vector
                    .add(second)
                    .unwrap()
                    .sub(second)
                    .unwrap()
                    .mul(second)
                    .unwrap()
                    .div(second)
                    .unwrap();
                let bits = |tensor: &Tensor| {
                    values(tensor)
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                };

                assert_eq!(bits(&fused[0]), bits(&source[0]));
                if second.rank() > 0 {
                    assert_eq!(bits(&source[0]), bits(&eager));
                }
            }
        }
    });
}

/// Contract: an explicit fusion node is the typed operation, whose `Promotion::Pairwise`
/// converts a mixed pair to the promoted dtype before inference, so a single-element second
/// operand reaches `mul` and `div` rounded to the half. Only the `Tensor::{mul, div}` methods read
/// its original value (ATen's half kernels), so the node equals the call over the converted
/// factor in every execution form and differs from the method on a factor the half cannot hold.
#[test]
fn an_explicit_fusion_node_converts_a_single_element_factor_as_the_typed_operation() {
    type Method = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;
    type Node = fn(&mut FusionBuilder, Slot, Slot) -> Slot;
    fn audit((node, method): (Node, Method), half: &Dtype, runtime: &Runtime) {
        let elements: Vec<f32> = (1..=64).map(|index| index as f32 / 7.0).collect();
        let vector = tensor(&elements, &[64], half);

        let spec = |input: &Tensor| {
            TensorSpec::new(
                input.dtype().identity(),
                input.layout().clone(),
                input.device().identity(),
            )
        };
        let bits = |tensor: &Tensor| {
            values(tensor)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };

        for value in [0.1, 0.3] {
            let factor = tensor(&[value], &[], &F32_DTYPE);
            let mut builder = Fusion::builder(runtime);
            let left = builder.input(spec(&vector)).unwrap();
            let right = builder.input(spec(&factor)).unwrap();
            let output = node(&mut builder, left, right);
            let fusion = builder.finish(&[output]).unwrap();
            let inputs = [&vector, &factor];
            let fused = fusion.apply(runtime, &inputs).unwrap();
            let source = fusion.apply_unfused(runtime, &inputs).unwrap();
            let converted = method(&vector, &factor.cast(half).unwrap()).unwrap();
            let eager = method(&vector, &factor).unwrap();

            assert_eq!(fused[0].dtype().identity(), half.identity());
            assert_eq!(bits(&fused[0]), bits(&source[0]));
            assert_eq!(bits(&source[0]), bits(&converted));
            assert_ne!(bits(&source[0]), bits(&eager));
        }
    }

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for half in HALVES {
            audit(
                (
                    |builder, left, right| builder.operation(Mul, &[left, right]).unwrap()[0],
                    Tensor::mul,
                ),
                half,
                &runtime,
            );
            audit(
                (
                    |builder, left, right| builder.operation(Div, &[left, right]).unwrap()[0],
                    Tensor::div,
                ),
                half,
                &runtime,
            );
        }
    });
}
