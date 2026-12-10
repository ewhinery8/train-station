//! Reference execution keeps the original failure order and restores owner modes.

use crate::plan::compile::replay::run_source;
use crate::plan::compile::tests::projection_test_support::{probe_runtime, probe_source};
use crate::plan::compile::tests::ramp;
use crate::{CompileOptions, ErrorKind};

#[test]
fn compiled_reference_preserves_first_source_error() {
    let (runtime, callbacks) = probe_runtime();
    runtime.enter(|| {
        let input = ramp(&[2048], 0.125).requires_grad(true).unwrap();
        for first_failure in [None, Some(1), Some(2)] {
            let definition = probe_source(&runtime, first_failure);
            let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();

            let expected = first_failure.map(|_| {
                crate::gradtrack::dark_territory(|| {
                    definition
                        .apply_unfused(&runtime, &[&input])
                        .expect_err("ordinary source fails")
                })
            });
            callbacks.clear();

            let result = run_source(compiled.plan.compiled().unwrap(), &runtime, &[&input]);
            if let Some(first) = first_failure {
                let error = result.expect_err("first source failure propagates");
                assert_eq!(error.kind(), ErrorKind::Execution);
                assert_eq!(error.message(), expected.as_ref().unwrap().message());
                assert_eq!(callbacks.snapshot(), (1..=first).collect::<Vec<_>>());
            } else {
                assert!(result.unwrap().is_empty());
                assert_eq!(callbacks.snapshot(), [1, 2, 3]);
            }

            assert!(input.grad().is_none());
            assert!(crate::gradtrack::is_highball());
            assert!(
                runtime.plan_fusion(|| ()).is_some(),
                "suppression is restored"
            );
        }
    });
}
