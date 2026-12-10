use crate::error::ErrorKind;
use crate::execution::Value;
use crate::layout::Layout;
use crate::tensor::Tensor;
use crate::tensor::observe::packed_to_vec;

#[test]
fn packed_read_returns_allocation_error_before_copying() {
    let scalar = Tensor::scalar(7.0f32).unwrap();
    let (lease, layout) = scalar.realize_native::<f32>().unwrap();
    let length = isize::MAX as usize / size_of::<f32>() + 1;

    // An impossible capacity must fail before reading beyond this scalar.
    let error = packed_to_vec::<f32>(&lease, layout.byte_offset(), length).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Allocation);
    assert_eq!(scalar.to_vec::<f32>().unwrap(), [7.0]);
}

#[test]
fn reversed_native_read_preserves_logical_order() {
    let source = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let layout = Layout::with_offset_strides(&[4], 12, &[-4], 4).unwrap();
    let reversed = Tensor::from_value(Value::alias_layout(source.value(), layout));

    assert_eq!(reversed.to_vec::<f32>().unwrap(), [4.0, 3.0, 2.0, 1.0]);
    assert_eq!(source.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
}
