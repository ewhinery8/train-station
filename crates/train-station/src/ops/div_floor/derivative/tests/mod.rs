use super::*;
use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::gradtrack::SavedOrigin;
use crate::layout::Layout;

#[test]
fn legacy_vjp_consumes_only_input_metadata_and_returns_each_inputs_zero() {
    let saved = [
        SavedValue::from_layout(
            Layout::from_shape(&[2, 3], 4).unwrap(),
            SavedOrigin::input(0),
            F32_DTYPE.identity(),
        ),
        SavedValue::from_layout(
            Layout::from_shape(&[3], 8).unwrap(),
            SavedOrigin::input(1),
            F64_DTYPE.identity(),
        ),
    ];
    let gradients = DivFloor::vjp(&(), &saved, &[]).unwrap();
    assert_eq!(gradients[0].shape(), &[2, 3]);
    assert_eq!(gradients[0].to_vec::<f32>().unwrap(), [0.0; 6]);
    assert_eq!(gradients[1].shape(), &[3]);
    assert_eq!(gradients[1].to_vec::<f64>().unwrap(), [0.0; 3]);
    const { assert!(!DivFloor::HIGHER_ORDER) };
}
