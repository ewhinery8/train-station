use super::*;
use crate::correctness::ObligationKind;

#[test]
fn integer_mean_preserves_the_approved_divergence_as_a_reference_gap() {
    let rows = family("mean_int");
    for dtype in HOST_DTYPES {
        assert!(!libtorch_answers("mean", dtype));

        for row in rows.iter().filter(|row| row.dtype == dtype) {
            assert_eq!(row.kind, ObligationKind::ReferenceGap);
            assert!(!row.reference);
            assert!(
                !row.checks()
                    .contains(&crate::correctness::CheckKind::ForwardValues)
            );
            if matches!(row.expect, Expect::Value { .. }) {
                assert!(
                    row.checks()
                        .contains(&crate::correctness::CheckKind::AccuracyOracle)
                );
            }
        }
    }
}
