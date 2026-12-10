//! Original independent candidate assertions shared by ordinary and census execution.

use super::{SeedCase, candidate, native_diagnostics, typed_oracle};

pub(super) fn check(case: &SeedCase) {
    let targets = typed_oracle::targets(case).unwrap();
    let (outputs, gradients) = candidate(case, &targets);

    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), targets.output_shape);
    assert!(
        typed_oracle::accepts(
            crate::correctness::conv::dtype(case),
            &outputs[0],
            &targets.output
        ),
        "{} forward",
        case.case_id
    );

    if case.derivative_order == 1 {
        if !typed_oracle::gradients_accept(case, &gradients, &targets) {
            native_diagnostics::trace(case, (&gradients, &targets));
        }
        assert!(
            typed_oracle::gradients_accept(case, &gradients, &targets),
            "{} gradient",
            case.case_id
        );
    }
}
