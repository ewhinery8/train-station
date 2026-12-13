//! Integer kernel work and traversal facts, checked against literal counterexamples.
use crate::tensor::Layout;

#[test]
fn integer_classification_reports_a_constant_byte_fill() {
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
    use crate::operation::{Numerics, TensorSpec};
    use crate::runtime::CPU_DEVICE;
    use crate::{BOOL_DTYPE, F32_DTYPE, I8_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE};

    let output = Layout::from_shape(&[33], 1).unwrap();
    for dtype in [&BOOL_DTYPE, &I8_DTYPE, &I32_DTYPE, &I64_DTYPE, &I128_DTYPE] {
        let input = Layout::from_shape(&[33], dtype.element_stride()).unwrap();
        let inputs = [TensorSpec::new(dtype.identity(), &input, CPU_DEVICE)];
        let outputs = [TensorSpec::new(BOOL_DTYPE.identity(), &output, CPU_DEVICE)];

        let configs = super::super::cpu::classify_configs(
            ConfigurationQuery::new(
                KernelSignature {
                    inputs: &inputs,
                    outputs: &outputs,
                    numerics: Numerics::STRICT,
                },
                None,
                4,
            ),
            IsaLane::Avx2,
        );

        assert_eq!(configs.len(), 1);
        let configuration = configs.as_slice()[0];
        assert_eq!(configuration.isa(), IsaLane::Scalar);
        assert_eq!(configuration.workers(), 1);
        assert_eq!(configuration.work().flops(), 0);
        assert_eq!(configuration.work().issued_bytes(), 33);
        assert_eq!(configuration.work().logical_bytes(), 33);
        assert_eq!(configuration.work().cache_bytes(), 33);
    }

    let input = Layout::from_shape(&[33], F32_DTYPE.element_stride()).unwrap();
    let inputs = [TensorSpec::new(F32_DTYPE.identity(), &input, CPU_DEVICE)];
    let outputs = [TensorSpec::new(BOOL_DTYPE.identity(), &output, CPU_DEVICE)];

    let configs = super::super::cpu::classify_configs(
        ConfigurationQuery::new(
            KernelSignature {
                inputs: &inputs,
                outputs: &outputs,
                numerics: Numerics::STRICT,
            },
            None,
            4,
        ),
        IsaLane::Avx2,
    );

    assert_eq!(configs.as_slice()[0].isa(), IsaLane::Avx2);
    assert_eq!(configs.as_slice()[0].work().issued_bytes(), 165);
}

#[test]
fn tiny_strided_integer_calls_and_unary_traffic_are_described_exactly() {
    use crate::I32_DTYPE;
    use crate::kernel::{ConfigurationQuery, IsaLane, Kernel, KernelSignature, Traversal};
    use crate::kernels::{AddIntCpuAvx2Kernel, BitwiseNotIntCpuAvx2Kernel};
    use crate::operation::{Numerics, TensorSpec};
    use crate::runtime::CPU_DEVICE;

    let packed = Layout::from_shape(&[4, 4], 4).unwrap();
    let transposed = packed.transpose(0, 1).unwrap();

    let inputs = [
        TensorSpec::new(I32_DTYPE.identity(), &transposed, CPU_DEVICE),
        TensorSpec::new(I32_DTYPE.identity(), &packed, CPU_DEVICE),
    ];
    let outputs = [TensorSpec::new(I32_DTYPE.identity(), &packed, CPU_DEVICE)];
    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        4,
    );

    let configurations = AddIntCpuAvx2Kernel.configurations(&(), query);

    assert_eq!(configurations.len(), 1);
    let configuration = configurations.as_slice()[0];
    assert_eq!(configuration.isa(), IsaLane::Scalar);
    assert_eq!(configuration.traversal(), Traversal::StridedDirect);
    assert_eq!(configuration.workers(), 1);
    assert_eq!(configuration.work().flops(), 0);
    assert_eq!(configuration.work().issued_bytes(), 192);

    let inputs = [TensorSpec::new(I32_DTYPE.identity(), &packed, CPU_DEVICE)];
    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        4,
    );

    let configurations = BitwiseNotIntCpuAvx2Kernel.configurations(&(), query);

    assert_eq!(configurations.as_slice()[0].work().logical_bytes(), 128);
    assert_eq!(configurations.as_slice()[0].work().issued_bytes(), 128);
    assert_eq!(configurations.as_slice()[0].work().flops(), 0);
}

#[test]
fn integer_sum_has_no_floating_work_and_mean_has_one_division_per_output() {
    use crate::kernel::{ConfigurationQuery, Kernel, KernelSignature};
    use crate::kernels::{MeanIntCpuAvx2Kernel, SumIntCpuAvx2Kernel};
    use crate::operation::{Numerics, TensorSpec};
    use crate::runtime::CPU_DEVICE;
    use crate::{F32_DTYPE, I32_DTYPE, I64_DTYPE, ReduceOptions};

    let input = Layout::from_shape(&[16], 4).unwrap();
    let integer_output = Layout::scalar(8).unwrap();
    let float_output = Layout::scalar(4).unwrap();
    let inputs = [TensorSpec::new(I32_DTYPE.identity(), &input, CPU_DEVICE)];
    let outputs = [TensorSpec::new(
        I64_DTYPE.identity(),
        &integer_output,
        CPU_DEVICE,
    )];

    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        4,
    );

    assert_eq!(
        SumIntCpuAvx2Kernel.configurations(&(), query).as_slice()[0]
            .work()
            .flops(),
        0
    );

    let outputs = [TensorSpec::new(
        F32_DTYPE.identity(),
        &float_output,
        CPU_DEVICE,
    )];
    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        4,
    );

    assert_eq!(
        MeanIntCpuAvx2Kernel
            .configurations(&ReduceOptions::all(), query)
            .as_slice()[0]
            .work()
            .flops(),
        1
    );
}
