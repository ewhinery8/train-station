//! Error classification text, short device names and actionable messages.

use train_station::runtime::{CPU_DEVICE, DeviceIdentity, MemoryDomain};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorError};

#[test]
fn build_refuses_an_empty_catalog_and_names_the_fix() {
    let error = Runtime::builder().build().err().expect("empty catalog");

    assert_eq!(error.kind(), ErrorKind::Catalog);
    assert!(
        error.message().contains(".install(BuiltinCpuProvider)"),
        "{error}"
    );
}

#[test]
fn display_prefixes_the_lowercase_kind() {
    let error = TensorError::new(ErrorKind::Shape, "extents differ");

    assert_eq!(ErrorKind::Dtype.to_string(), "dtype");
    assert_eq!(error.to_string(), "shape error: extents differ");
    assert_eq!(error.message(), "extents differ");
}

#[test]
fn device_names_are_short_and_carry_a_nonzero_context_instance() {
    let accelerator = DeviceIdentity::new("cuda", "1.0.0", "cuda")
        .with_memory_domain(MemoryDomain::Device)
        .with_context_instance(2);

    assert_eq!(CPU_DEVICE.to_string(), "cpu");
    assert_eq!(accelerator.to_string(), "cuda:2");
}

#[test]
fn observation_dtype_mismatch_names_both_dtypes() {
    let tensor = Tensor::from_slice(&[1i64, 2]).unwrap();

    for error in [
        tensor.to_vec::<f32>().unwrap_err(),
        tensor.select(0, 0).unwrap().item::<f32>().unwrap_err(),
    ] {
        assert_eq!(error.kind(), ErrorKind::Dtype);
        assert!(
            error.message().contains("tensor is i64, requested f32"),
            "{error}"
        );
    }
}

#[test]
fn shape_errors_name_operands_without_device_dumps() {
    let left = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let right = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let message = left.add(&right).unwrap_err().to_string();

    assert!(message.starts_with("shape error: add(): "), "{message}");
    assert!(
        message.contains("input 1: shape [2], dtype f32"),
        "{message}"
    );
    assert!(!message.contains("DeviceIdentity"), "{message}");
    assert!(!message.contains("device"), "{message}");
}

#[test]
fn mixed_runtime_operands_point_to_enter() {
    let other = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let left = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let right = other.enter(|| Tensor::from_slice(&[1.0f32, 2.0]).unwrap());
    let error = left.add(&right).unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Execution);
    assert!(error.message().contains("runtime.enter("), "{error}");
    assert!(!error.message().contains("DeviceIdentity"), "{error}");
}
