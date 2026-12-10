use train_station::Tensor;

use super::CandidateRegistry;
use crate::{AddValidation, ValidationCatalog, ValidationErrorKind};

#[test]
fn invoke_requires_typed_adapter_not_catalog_row() {
    let mut catalog = ValidationCatalog::new();
    catalog.install::<AddValidation>().unwrap();
    let empty = CandidateRegistry::new();

    let left = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let right = Tensor::from_slice(&[3.0f32, 4.0]).unwrap();

    let error = empty
        .invoke(super::CandidateCall {
            name: "add",
            version: "1.0.0",
            attributes: &[],
            inputs: &[left, right],
        })
        .expect_err("catalog metadata is not executable coverage");

    assert_eq!(error.kind(), ValidationErrorKind::Setup);

    let registry = CandidateRegistry::seed().unwrap();
    let left = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let right = Tensor::from_slice(&[3.0f32, 4.0]).unwrap();

    let outputs = registry
        .invoke(super::CandidateCall {
            name: "add",
            version: "1.0.0",
            attributes: &[],
            inputs: &[left, right],
        })
        .unwrap();

    assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [4.0, 6.0]);
}
