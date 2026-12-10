//! Select: parent aliasing, host read, expanded scalars and gradient.

use super::*;
use crate::execution::Value;

#[test]
fn select_aliases_the_parent_and_keeps_a_host_read() {
    let base = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let row = base.select(0, -1).unwrap();

    assert_eq!(row.shape(), &[2]);
    assert_eq!(row.to_vec::<f32>().unwrap(), [3.0, 4.0]);

    let parent = Value::realize(base.value()).unwrap();
    let child = Value::realize(row.value()).unwrap();
    assert_eq!(parent.as_ptr(), child.as_ptr());

    let read = row.host_read::<f32>().unwrap();
    drop((base, row, parent, child));
    assert_eq!(read.as_slice(), &[3.0, 4.0]);

    let scalar = Tensor::scalar(2.0f32).unwrap();
    let expanded = scalar.expand(&[2, 3]).unwrap();
    let selected = expanded.select(0, 1).unwrap();
    assert_eq!(selected.to_vec::<f32>().unwrap(), [2.0, 2.0, 2.0]);

    assert_eq!(
        Value::realize(scalar.value()).unwrap().as_ptr(),
        Value::realize(selected.value()).unwrap().as_ptr()
    );

    let tracked = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    tracked.select(0, 2).unwrap().backward().unwrap();

    assert_eq!(
        tracked.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 0.0, 1.0, 0.0]
    );

    assert!(matches!(
        Tensor::scalar(1.0f32).unwrap().select(0, 0),
        Err(error) if error.kind() == ErrorKind::Index
    ));
}
