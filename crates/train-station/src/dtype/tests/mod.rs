pub(super) mod complex_div;
pub(super) mod complex_gradient;
pub(super) mod complex_tests;

use std::mem::{align_of, size_of};

use super::Element;

#[test]
fn f32_descriptor_matches_native_layout() {
    let dtype = f32::descriptor();
    assert_eq!(dtype.width(), size_of::<f32>());
    assert_eq!(dtype.alignment(), align_of::<f32>());

    let packed = size_of::<f32>().div_ceil(align_of::<f32>()) * align_of::<f32>();
    assert_eq!(dtype.element_stride(), packed);
}

#[test]
fn bool_descriptor_is_one_byte_zero_one() {
    use super::{BOOL_DTYPE, Bool};

    assert_eq!(size_of::<Bool>(), 1);
    assert_eq!(align_of::<Bool>(), 1);
    assert_eq!(BOOL_DTYPE.width(), 1);
    assert_eq!(BOOL_DTYPE.alignment(), 1);
    assert_eq!(BOOL_DTYPE.element_stride(), 1);
    assert!(BOOL_DTYPE.caps().boolean);
    assert!(BOOL_DTYPE.caps().host_native);
    assert!(!BOOL_DTYPE.caps().real_float);
    assert_eq!(BOOL_DTYPE.zero_encoding(), &[0]);
    assert_eq!(Bool::from_bool(false).0, 0);
    assert_eq!(Bool::from_bool(true).0, 1);
    assert!(Bool(0).is_canonical());
    assert!(Bool(1).is_canonical());
    assert!(!Bool(2).is_canonical());
}

#[test]
fn f64_descriptor_is_native_eight_byte_float() {
    use super::{F64_DTYPE, TensorOptions};

    assert_eq!(F64_DTYPE.width(), 8);
    assert_eq!(F64_DTYPE.alignment(), 8);
    assert_eq!(F64_DTYPE.element_stride(), 8);
    assert!(F64_DTYPE.caps().real_float);
    assert!(F64_DTYPE.caps().host_native);
    assert_eq!(F64_DTYPE.zero_encoding(), &0.0f64.to_bits().to_ne_bytes());
    assert_eq!(f64::descriptor().identity(), F64_DTYPE.identity());
    assert_eq!(TensorOptions::default().dtype().name(), "f32");
    assert_eq!(TensorOptions::new(&F64_DTYPE).dtype().name(), "f64");
}

#[test]
fn i64_descriptor_is_native_eight_byte_integer() {
    use super::I64_DTYPE;

    assert_eq!(size_of::<i64>(), 8);
    assert_eq!(align_of::<i64>(), 8);
    assert_eq!(I64_DTYPE.width(), 8);
    assert_eq!(I64_DTYPE.alignment(), 8);
    assert_eq!(I64_DTYPE.element_stride(), 8);
    assert!(I64_DTYPE.caps().integer);
    assert!(I64_DTYPE.caps().host_native);
    assert!(!I64_DTYPE.caps().real_float);
    assert!(!I64_DTYPE.caps().boolean);
    assert_eq!(I64_DTYPE.zero_encoding(), &[0; 8]);
}
