use train_station::Tensor;

use crate::ValidationOperation;
use crate::contract::DivIntValidation;
use crate::contract::{
    AddValidation, DivF64Validation, DivValidation, MatmulValidation, MulValidation,
    SquareValidation, SumValidation,
};

#[test]
fn lookup_requires_matching_name_and_version() {
    let mut catalog = super::ValidationCatalog::new();
    catalog.install::<MatmulValidation>().unwrap();

    let contract = catalog.get("matmul", "1.0.0").copied().unwrap();
    assert_eq!(
        contract.failure_behavior(),
        train_station::operation::FailureBehavior::ContentTotal
    );
    assert!(contract.numerics_policy().is_strict());
    assert!(catalog.get("matmul", "2.0.0").is_none());
    assert!(catalog.get("mul", "1.0.0").is_none());
}

#[test]
fn division_contracts_keep_ieee_contents_total() {
    for contract in [
        DivValidation::contract(),
        DivF64Validation::contract(),
        DivIntValidation::contract(),
    ] {
        assert_eq!(
            contract.failure_behavior(),
            train_station::operation::FailureBehavior::ContentTotal
        );
    }

    let mut catalog = super::ValidationCatalog::new();
    catalog.install::<DivValidation>().unwrap();
    catalog.install::<DivF64Validation>().unwrap();
    catalog.install::<DivIntValidation>().unwrap();
    assert_eq!(catalog.contracts().len(), 3);
}

#[test]
fn add_candidate_rank1_values() {
    let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
    let right = Tensor::from_slice(&[3.0f32, 4.0]).expect("right");

    let outputs = AddValidation::candidate(&(), &[left, right]).expect("add");
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[2]);
    assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [4.0, 6.0]);
}

#[test]
fn mul_candidate_rank1_values() {
    let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
    let right = Tensor::from_slice(&[3.0f32, 4.0]).expect("right");

    let outputs = MulValidation::candidate(&(), &[left, right]).expect("mul");
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[2]);
    assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [3.0, 8.0]);
}

#[test]
fn square_candidate_rank1_values() {
    let input = Tensor::from_slice(&[-2.0f32, 3.0]).expect("input");

    let outputs = SquareValidation::candidate(&(), &[input]).expect("square");
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[2]);
    assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [4.0, 9.0]);
}

#[test]
fn sum_candidate_full_reduce_values() {
    let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).expect("input");

    let outputs = SumValidation::candidate(&(), &[input]).expect("sum");
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[] as &[usize]);
    assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [6.0]);
}

#[test]
fn matmul_candidate_matrix_values() {
    let left = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).expect("left");
    let right = Tensor::from_iter(
        [
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
        &[3, 4],
    )
    .expect("right");

    let outputs = MatmulValidation::candidate(&(), &[left, right]).expect("matmul");
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[2, 4]);
    assert_eq!(
        outputs[0].to_vec::<f32>().unwrap(),
        [38.0, 44.0, 50.0, 56.0, 83.0, 98.0, 113.0, 128.0]
    );
}
