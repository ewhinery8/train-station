use crate::Tensor;
use crate::runtime::Runtime;

pub(super) fn scalar_sum_bits(values: &[f32]) -> u32 {
    use crate::kernel::DispatchMode;
    use crate::runtime::BuiltinCpuProvider;

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(DispatchMode::force("sum_cpu_scalar", "1.0.0"))
        .build()
        .unwrap();

    runtime.enter(|| {
        Tensor::from_slice(values)
            .unwrap()
            .sum()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
            .to_bits()
    })
}

pub(super) fn reverse_axis(input: &Tensor, axis: usize) -> Tensor {
    use crate::execution::Value;
    use crate::tensor::Layout;

    let layout = input.layout();
    let mut strides = layout.byte_strides().to_vec();
    let offset = layout
        .byte_offset()
        .wrapping_add_signed((layout.shape()[axis] - 1) as isize * strides[axis]);
    strides[axis] = -strides[axis];

    Tensor::from_value(Value::alias_layout(
        input.value(),
        Layout::with_offset_strides(layout.shape(), offset, &strides, 4).unwrap(),
    ))
}
