use crate::dtype::F32_DTYPE;
use crate::error::ErrorKind;
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::ops::shared::broadcast::infer_device_binary;
use crate::runtime::CPU_DEVICE;

#[test]
fn device_mismatch_names_operation_and_both_contexts() {
    let layout = Layout::from_shape(&[2, 3], 4).unwrap();
    let other = (CPU_DEVICE).with_context("other-host");

    let inputs = [
        TensorSpec::new(F32_DTYPE.identity(), &layout, CPU_DEVICE),
        TensorSpec::new(F32_DTYPE.identity(), &layout, other),
    ];

    let error = infer_device_binary("add", &inputs).expect_err("different contexts");
    assert_eq!(error.kind(), ErrorKind::Device);

    for fragment in [
        "add",
        "context: \"host\"",
        "context: \"other-host\"",
        "same device context",
    ] {
        assert!(
            error.message().contains(fragment),
            "{error}: missing {fragment}"
        );
    }
}
