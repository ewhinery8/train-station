//! Recognition uses metadata only, even when the native CUDA feature is absent.

use crate::cuda::fused::ptx::{FusedNode, FusedOp, Operand};
use crate::cuda::fused::recognize::{Chain, recognize_metadata};
use crate::operation::TensorSpec;
use crate::ops::{Add, Mul, Sub};
use crate::plan::{Fusion, FusionBuilder, Slot};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, F32_DTYPE, F64_DTYPE, Runtime, Tensor};

fn runtime() -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn spec(shape: &[usize]) -> TensorSpec {
    TensorSpec::new(
        F32_DTYPE.identity(),
        Layout::from_shape(shape, 4).unwrap(),
        CPU_DEVICE,
    )
}

fn builder_with_inputs(runtime: &Runtime, count: usize) -> (FusionBuilder, Vec<Slot>) {
    let mut builder = Fusion::builder(runtime);
    let inputs = (0..count)
        .map(|_| builder.input(spec(&[2, 3])).unwrap())
        .collect();
    (builder, inputs)
}

fn recognize(definition: &Fusion, specs: &[TensorSpec]) -> Result<Chain, &'static str> {
    recognize_metadata(
        (
            definition.nodes(),
            definition.input_count(),
            definition.outputs(),
        ),
        (specs, CPU_DEVICE),
    )
}

#[test]
fn linear_add_mul_recognition_preserves_operand_order_without_cuda() {
    let runtime = runtime();

    for flipped in [false, true] {
        let (mut builder, inputs) = builder_with_inputs(&runtime, 3);
        let sum = builder.operation(Add, &inputs[..2]).unwrap()[0];
        let pair = if flipped {
            [inputs[2], sum]
        } else {
            [sum, inputs[2]]
        };
        let product = builder.operation(Mul, &pair).unwrap()[0];
        let definition = builder.finish(&[product]).unwrap();
        let specs = vec![spec(&[2, 3]); 5];
        let chain = recognize(&definition, &specs).unwrap();

        assert_eq!(chain.elements, 6);
        assert_eq!(
            chain.nodes[0],
            FusedNode {
                op: FusedOp::Add,
                left: Operand::Input(0),
                right: Operand::Input(1),
            }
        );
        assert_eq!(
            chain.nodes[1],
            FusedNode {
                op: FusedOp::Mul,
                left: if flipped {
                    Operand::Input(2)
                } else {
                    Operand::Previous
                },
                right: if flipped {
                    Operand::Previous
                } else {
                    Operand::Input(2)
                },
            }
        );
    }
}

#[test]
fn recognition_rejects_branching_unused_operands_and_other_operations_without_cuda() {
    let runtime = runtime();
    let specs = vec![spec(&[2, 3]); 5];
    let (mut builder, inputs) = builder_with_inputs(&runtime, 3);
    let sum = builder.operation(Add, &inputs[..2]).unwrap()[0];
    let product = builder.operation(Mul, &[sum, sum]).unwrap()[0];
    let definition = builder.finish(&[product]).unwrap();

    assert_eq!(
        recognize(&definition, &specs).err(),
        Some("the chain is not linear")
    );

    let (mut builder, inputs) = builder_with_inputs(&runtime, 3);
    let sum = builder.operation(Add, &inputs[..2]).unwrap()[0];
    let product = builder.operation(Mul, &[sum, inputs[0]]).unwrap()[0];
    let definition = builder.finish(&[product]).unwrap();

    assert_eq!(
        recognize(&definition, &specs).err(),
        Some("an operand is unused")
    );

    let (mut builder, inputs) = builder_with_inputs(&runtime, 2);
    let difference = builder.operation(Sub, &inputs).unwrap()[0];
    let definition = builder.finish(&[difference]).unwrap();

    assert_eq!(
        recognize(&definition, &specs[..3]).err(),
        Some("an operation is outside the add/mul table")
    );
}

#[test]
fn recognition_enforces_node_operand_and_output_limits_without_cuda() {
    let runtime = runtime();

    for count in [0, 1, 8, 9] {
        let (mut builder, inputs) = builder_with_inputs(&runtime, 2);
        let mut value = inputs[0];
        for _ in 0..count {
            value = builder.operation(Add, &[value, inputs[1]]).unwrap()[0];
        }
        let definition = builder.finish(&[value]).unwrap();
        let result = recognize(&definition, &vec![spec(&[2, 3]); 2 + count]);

        if count == 0 || count == 9 {
            assert_eq!(result.err(), Some("the chain is not one to eight nodes"));
        } else {
            assert_eq!(result.unwrap().nodes.len(), count);
        }
    }

    let (mut builder, inputs) = builder_with_inputs(&runtime, 5);
    let sum = builder.operation(Add, &inputs[..2]).unwrap()[0];
    let definition = builder.finish(&[sum]).unwrap();

    assert_eq!(
        recognize(&definition, &vec![spec(&[2, 3]); 6]).err(),
        Some("the chain does not read one to four operands")
    );

    let (mut builder, inputs) = builder_with_inputs(&runtime, 2);
    let sum = builder.operation(Add, &inputs).unwrap()[0];
    let product = builder.operation(Mul, &[sum, inputs[1]]).unwrap()[0];
    let definition = builder.finish(&[sum, product]).unwrap();

    assert_eq!(
        recognize(&definition, &vec![spec(&[2, 3]); 4]).err(),
        Some("the output is not the last node")
    );
}

#[test]
fn recognition_checks_every_bound_layout_dtype_and_device_without_cuda() {
    let runtime = runtime();
    let (mut builder, inputs) = builder_with_inputs(&runtime, 2);
    let sum = builder.operation(Add, &inputs).unwrap()[0];
    let definition = builder.finish(&[sum]).unwrap();

    for shape in [&[][..], &[1], &[2, 3], &[257]] {
        let chain = recognize(&definition, &vec![spec(shape); 3]).unwrap();
        assert_eq!(chain.elements, shape.iter().product::<usize>());
    }

    assert_eq!(
        recognize(&definition, &vec![spec(&[0, 3]); 3]).err(),
        Some("empty outputs run unfused")
    );

    let strided = runtime.enter(|| {
        Tensor::from_iter([0.0f32; 6], &[3, 2])
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .layout()
            .clone()
    });

    let mut wrong_dtype = spec(&[2, 3]);
    wrong_dtype.dtype = F64_DTYPE.identity();
    let mut wrong_device = spec(&[2, 3]);
    wrong_device.device.context = "foreign";
    let mut wrong_stride = spec(&[2, 3]);
    wrong_stride.layout = Layout::from_shape(&[2, 3], 8).unwrap();
    let mut wrong_layout = spec(&[2, 3]);
    wrong_layout.layout = strided;

    for invalid in [
        wrong_dtype,
        wrong_device,
        wrong_stride,
        wrong_layout,
        spec(&[6]),
    ] {
        for index in 0..3 {
            let mut specs = vec![spec(&[2, 3]); 3];
            specs[index] = invalid.clone();
            assert_eq!(
                recognize(&definition, &specs).err(),
                Some("operands are not equal-shape contiguous F32 of this device")
            );
        }
    }
}
