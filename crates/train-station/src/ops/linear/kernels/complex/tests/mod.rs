use crate::ErrorKind;
use crate::operation::{Operation, TensorSpec};
use crate::ops::linear::Linear;
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;

#[test]
fn complex_linear_rejects_wrong_weight_or_bias_dtype_and_device() {
    for dtype in [&crate::C64_DTYPE, &crate::C128_DTYPE] {
        let input = Layout::from_shape(&[2, 3], dtype.width()).unwrap();
        let weight = Layout::from_shape(&[4, 3], dtype.width()).unwrap();
        let bias = Layout::from_shape(&[4], dtype.width()).unwrap();
        let mut inputs = [
            TensorSpec::new(dtype.identity(), &input, CPU_DEVICE),
            TensorSpec::new(dtype.identity(), &weight, CPU_DEVICE),
            TensorSpec::new(dtype.identity(), &bias, CPU_DEVICE),
        ];
        let attributes = Linear::new(false, Some(false));
        assert!(Linear::infer(&attributes, &inputs).is_ok());

        for ordinal in 0..3 {
            inputs[ordinal].dtype = crate::F64_DTYPE.identity();
            assert_eq!(
                Linear::infer(&attributes, &inputs).unwrap_err().kind(),
                ErrorKind::Dtype
            );
            inputs[ordinal].dtype = dtype.identity();
            inputs[ordinal].device.context = "foreign-linear";
            assert_eq!(
                Linear::infer(&attributes, &inputs).unwrap_err().kind(),
                ErrorKind::Device
            );
            inputs[ordinal].device = CPU_DEVICE;
        }
    }
}
