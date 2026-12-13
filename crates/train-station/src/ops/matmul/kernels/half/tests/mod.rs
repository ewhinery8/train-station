#[test]
fn half_work_counters_saturate_without_allocating_virtual_tensor_payloads() {
    use crate::F16_DTYPE;
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
    use crate::operation::{Numerics, TensorSpec};
    use crate::runtime::CPU_DEVICE;
    use crate::tensor::Layout;

    let extent = 1usize << 28;
    let layout = Layout::from_shape(&[extent, extent], 2).unwrap();
    let spec = TensorSpec {
        dtype: F16_DTYPE.identity(),
        layout: &layout,
        device: CPU_DEVICE,
    };
    let inputs = [spec, spec];
    let outputs = [spec];

    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        1,
    );

    let configurations = super::configurations(query, IsaLane::Scalar);
    assert_eq!(configurations.as_slice()[0].work().flops(), u64::MAX);
    assert_eq!(
        super::traffic((1, 0, 4, u64::MAX), IsaLane::Scalar),
        (0, 0, 0, 0)
    );
}
