//! Compact: exact-size copy of an oversized parent, Bool inputs and empty shapes.

use super::*;
use crate::dtype::Bool;
use crate::execution::Value;

#[test]
fn compact_shrinks_an_oversized_contiguous_parent() {
    let values: Vec<f32> = (0..25).map(|value| value as f32).collect();
    let tensor = Tensor::from_slice(&values).unwrap();
    let kept = tensor.contiguous().unwrap();
    let kept_bytes = Value::realize(kept.value()).unwrap();
    let packed = tensor.compact().unwrap();
    let packed_bytes = Value::realize(packed.value()).unwrap();

    assert!(kept_bytes.capacity() > values.len() * 4);
    assert_eq!(packed_bytes.capacity(), values.len() * 4);
    assert_ne!(kept_bytes.as_ptr(), packed_bytes.as_ptr());
    assert_eq!(packed.to_vec::<f32>().unwrap(), values);
    drop((kept_bytes, packed_bytes));

    let flags = Tensor::from_bool_slice(&[true, false, true]).unwrap();
    let bits = flags.compact().unwrap();
    assert_eq!(bits.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0), Bool(1)]);
    assert_ne!(
        Value::realize(flags.value()).unwrap().as_ptr(),
        Value::realize(bits.value()).unwrap().as_ptr()
    );

    let empty = Tensor::zeros(&[0, 3]).unwrap();
    let packed = empty.compact().unwrap();
    assert_eq!(packed.shape(), &[0, 3]);
    assert!(packed.to_vec::<f32>().unwrap().is_empty());
}
