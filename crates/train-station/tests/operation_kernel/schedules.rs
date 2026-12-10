use super::*;

#[test]
fn duplicate_operation_identity_fails() {
    struct DuplicateProvider;
    impl Provider for DuplicateProvider {
        fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
            let spec = OperationSpec {
                identity: SCALE,
                domain: OperationDomain::ANY,
                effects: EffectSet::PURE,
                failure: FailureBehavior::ContentFallible,
                input_arity: Arity::Exact(1),
                aliases: &[OutputAlias::Fresh],
            };
            builder.register_operation::<Scale>(spec)?;
            builder.register_operation::<Scale>(spec).map(|_| ())
        }
    }

    let error = Runtime::builder()
        .install(DuplicateProvider)
        .expect_err("duplicate identity");
    assert_eq!(error.kind(), ErrorKind::Catalog);
}

#[test]
fn ambiguous_equal_priority_defaults_fail() {
    struct AmbiguousProvider;
    impl Provider for AmbiguousProvider {
        fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
            builder.register_operation::<Opaque>(OperationSpec {
                identity: OPAQUE,
                domain: OperationDomain::ANY,
                effects: EffectSet::PURE,
                failure: FailureBehavior::ContentFallible,
                input_arity: Arity::Exact(1),
                aliases: &[OutputAlias::Fresh],
            })?;

            let provider = ProviderIdentity::of::<AmbiguousProvider>("1.0.0");
            for name in ["first", "second"] {
                builder.register_kernel(
                    KernelSpec {
                        operation: OPAQUE,
                        identity: KernelIdentity {
                            name,
                            version: "1.0.0",
                        },
                        priority: DEFAULT_KERNEL_PRIORITY,
                        provider,
                    },
                    TestKernel::<()>::new(false),
                )?;
            }

            Ok(())
        }
    }

    let error = match Runtime::builder()
        .install(AmbiguousProvider)
        .expect("registered")
        .build()
    {
        Ok(_) => panic!("ambiguous defaults"),
        Err(error) => error,
    };

    assert_eq!(error.kind(), ErrorKind::Catalog);
}
