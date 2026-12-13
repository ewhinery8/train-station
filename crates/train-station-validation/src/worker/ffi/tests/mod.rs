pub(super) mod int_probe;
pub(super) mod kind;
pub(super) mod libtorch_acceptance;
pub(super) mod probe_support;
pub(super) mod result_type_probe;
pub(super) mod scalar_rhs;
pub(super) mod ternary;
pub(super) mod timed_div_trunc_observation;
pub(super) mod timed_observation;
pub(super) mod unbroadcast;

use std::mem::size_of;
use std::ptr;

use super::super::RecipeId;
use super::{ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, NativeContext, RunDescriptor};
use crate::ValidationError;

#[test]
fn bad_descriptor_and_native_exception_are_rejected() {
    let mut bad = ConfigurationDescriptor::cpu();
    bad.abi_version = ABI_VERSION + 1;
    assert!(NativeContext::create(&bad).is_err());
    bad.abi_version = ABI_VERSION - 1;
    assert!(NativeContext::create(&bad).is_err());
    bad.abi_version = 1;
    assert!(NativeContext::create(&bad).is_err());

    let error = seed_throw().expect_err("harness throw");
    assert_eq!(error.kind(), crate::ValidationErrorKind::Operation);
    assert_eq!(
        error.operation_kind(),
        Some(train_station::ErrorKind::Execution)
    );
}

fn seed_throw() -> Result<(), ValidationError> {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu())?;

    let desc = CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: RecipeId::HarnessThrow.as_u32(),
        input_count: 0,
        inputs: ptr::null(),
        attributes: ptr::null(),
        attributes_bytes: 0,
    };
    let case = context.prepare(&desc)?;
    case.run(&RunDescriptor::forward()).map(|_| ())
}
