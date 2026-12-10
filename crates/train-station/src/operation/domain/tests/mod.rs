use crate::error::ErrorKind;
use crate::layout::Layout;
use crate::operation::domain::{Arity, OperationDomain, OperationSpec};
use crate::operation::effects::{EffectSet, FailureBehavior, FusionBarrier, OutputAlias};
use crate::operation::numerics::Numerics;
use crate::operation::{InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec};
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

struct Conservative;
impl Operation for Conservative {
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &() {
        static UNIT: () = ();
        &UNIT
    }

    fn infer(_: &(), _: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, crate::TensorError> {
        unreachable!("registration-only")
    }

    fn key(_: &()) -> Option<OperationKey> {
        None
    }
}

fn spec(failure: FailureBehavior) -> OperationSpec {
    OperationSpec {
        identity: OperationIdentity {
            name: "conservative_ext",
            version: "1",
        },
        domain: OperationDomain::ANY,
        effects: EffectSet::PURE,
        failure,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    }
}

#[test]
fn pure_extension_defaults_content_fallible() {
    let mut builder = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin");

    builder
        .register_operation::<Conservative>(spec(FailureBehavior::ContentFallible))
        .expect("register");
    let runtime = builder.build().expect("freeze");
    let descriptor = runtime
        .catalog()
        .lookup_operation(spec(FailureBehavior::ContentFallible).identity)
        .expect("lookup");

    assert_eq!(descriptor.effects(), EffectSet::PURE);
    assert_eq!(descriptor.failure(), FailureBehavior::ContentFallible);
    assert_eq!(descriptor.fusion_barrier(), FusionBarrier::ContentFailure);
    assert!(descriptor.fusion_barrier().is_barrier());
}

#[test]
fn spec_cannot_forge_content_total() {
    let mut builder = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin");

    let error = builder
        .register_operation::<Conservative>(spec(FailureBehavior::ContentTotal))
        .expect_err("forged totality");

    assert_eq!(error.kind(), ErrorKind::Catalog);
}

#[test]
fn contraction_does_not_imply_reassociation() {
    let numerics = Numerics::strict().allow_contraction();

    assert!(numerics.permits_contraction());
    assert!(!numerics.permits_reassociation());
    assert!(!numerics.is_strict());
    assert!(numerics.contains(Numerics::STRICT));
    assert!(!Numerics::STRICT.contains(numerics));
}
