use train_station::{Bool, Tensor};

use super::{EqValidation, LogicalAndValidation, LogicalNotValidation};
use crate::ValidationOperation;

#[test]
fn eq_candidate_is_bool() {
    let left = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let right = Tensor::from_slice(&[1.0f32, 3.0]).unwrap();
    let outputs = EqValidation::candidate(&(), &[left, right]).unwrap();
    assert_eq!(outputs[0].to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);
}

#[test]
fn logical_candidates_are_bool() {
    let left = Tensor::from_bool_slice(&[true, false, true]).unwrap();
    let right = Tensor::from_bool_slice(&[true, true, false]).unwrap();
    let and = LogicalAndValidation::candidate(&(), &[left.clone(), right]).unwrap();
    assert_eq!(
        and[0].to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0), Bool(0)]
    );
    let not = LogicalNotValidation::candidate(&(), &[left]).unwrap();
    assert_eq!(
        not[0].to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(1), Bool(0)]
    );
}
