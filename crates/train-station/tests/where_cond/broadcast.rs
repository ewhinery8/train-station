//! Three-way shape resolution must precede checked output storage geometry.

use train_station::kernel::{Kernel, KernelSignature};
use train_station::kernels::WhereCondCpuScalarKernel;
use train_station::operation::{InferredOutputs, Numerics, Operation, TensorSpec};
use train_station::ops::WhereCond;
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;
use train_station::{ErrorKind, F32_DTYPE, Tensor};

use crate::{bool_tensor, float_tensor, runtimes};

fn assert_inference_matches_execution(
    operands: [&Tensor; 3],
    expected: Result<&[usize], ErrorKind>,
) {
    let inputs =
        operands.map(|input| TensorSpec::new(input.dtype().identity(), input.layout(), CPU_DEVICE));
    let inferred = WhereCond::infer(&(), &inputs);
    let [taken, condition, other] = operands;

    match expected {
        Ok(shape) => {
            let InferredOutputs::One(spec) = inferred.unwrap() else {
                panic!("where_cond must infer one output");
            };
            assert_eq!(spec.shape(), shape);
            assert_eq!(spec.dtype, F32_DTYPE.identity());
            assert!(WhereCondCpuScalarKernel.supports(
                &(),
                KernelSignature {
                    inputs: &inputs,
                    outputs: &[spec.as_borrowed()],
                    numerics: Numerics::STRICT,
                },
            ));

            let output = taken.where_cond(condition, other).unwrap();
            assert_eq!(output.shape(), shape);
            assert_eq!(output.dtype().identity(), spec.dtype);
            assert_eq!(output.layout(), &spec.layout);
            let values = output.to_vec::<f32>().unwrap();
            assert_eq!(values.len(), spec.layout.numel());
            if shape.is_empty() {
                assert_eq!(values, [7.0]);
            } else {
                assert!(values.is_empty());
            }
        }
        Err(kind) => {
            assert_eq!(inferred.unwrap_err().kind(), kind);
            let observed = taken
                .where_cond(condition, other)
                .and_then(|output| output.to_vec::<f32>());
            assert_eq!(observed.unwrap_err().kind(), kind);

            let candidate = Layout::scalar(F32_DTYPE.element_stride()).unwrap();
            let output = TensorSpec::new(F32_DTYPE.identity(), &candidate, CPU_DEVICE);
            assert!(!WhereCondCpuScalarKernel.supports(
                &(),
                KernelSignature {
                    inputs: &inputs,
                    outputs: &[output],
                    numerics: Numerics::STRICT,
                },
            ));
        }
    }
}

#[test]
fn three_way_empty_broadcast_skips_pair_overflow() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let taken = float_tensor(&[7.0], &[]);
            let condition = bool_tensor(&[1], &[]);
            let other = float_tensor(&[9.0], &[]);
            assert_inference_matches_execution([&taken, &condition, &other], Ok(&[]));

            let empty = other.expand(&[0]).unwrap();
            assert_inference_matches_execution([&taken, &condition, &empty], Ok(&[0]));
            let two = taken.expand(&[2]).unwrap();
            assert_inference_matches_execution([&two, &condition, &empty], Err(ErrorKind::Shape));
            let two_flags = condition.expand(&[2]).unwrap();
            assert_inference_matches_execution([&empty, &two_flags, &other], Err(ErrorKind::Shape));

            #[cfg(target_pointer_width = "64")]
            for rank in [3, 9] {
                let extent = 1usize << 32;
                let mut taken_shape = vec![1; rank];
                let mut condition_shape = vec![1; rank];
                let mut other_shape = vec![1; rank];
                taken_shape[0] = extent;
                condition_shape[1] = extent;
                other_shape[rank - 1] = 0;

                let wide_taken = taken.expand(&taken_shape).unwrap();
                let wide_condition = condition.expand(&condition_shape).unwrap();
                let empty_other = other.expand(&other_shape).unwrap();
                let mut final_shape = taken_shape;
                final_shape[1] = extent;
                final_shape[rank - 1] = 0;

                assert_eq!(wide_taken.layout().address_span(), Some((0, 4)));
                assert_eq!(wide_condition.layout().address_span(), Some((0, 1)));
                assert_inference_matches_execution(
                    [&wide_taken, &wide_condition, &empty_other],
                    Ok(&final_shape),
                );
                assert_inference_matches_execution(
                    [&wide_taken, &wide_condition, &other],
                    Err(ErrorKind::Shape),
                );

                // The element count fits, but the final packed byte span does not.
                let narrower_taken = taken.expand(&[extent / 2, 1, 1]).unwrap();
                let narrower_condition = condition.expand(&[1, extent / 2, 1]).unwrap();
                assert_inference_matches_execution(
                    [&narrower_taken, &narrower_condition, &other],
                    Err(ErrorKind::Layout),
                );
            }
        });
    }
}
