//! One concrete forward obligation per half and promoted-pair floor `remainder` fixture.

use std::collections::HashSet;

use super::{fixtures, forward_cases as cases, ledger_rows, named, result_dtype};
use crate::correctness::{CheckKind, ObligationKind, ReferenceNote, seed_cases_for};

#[test]
fn half_remainder_forward_cases_cover_every_fixture_once() {
    let rows = ledger_rows();
    let cases = cases();
    assert_eq!(fixtures().len(), FIXTURES);
    assert_eq!(rows.len(), cases.len());
    assert_eq!(cases.len(), fixtures().len());
    let ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(ids.len(), rows.len());
    let names: HashSet<_> = cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(names.len(), cases.len());
    let mut per_dtype = std::collections::BTreeMap::new();
    for case in &cases {
        assert_eq!(
            (case.family.as_str(), case.derivative_order),
            ("remainder", 0)
        );
        assert_eq!(case.path, "remainder_cpu_scalar");
        assert!(!case.gap && case.force_path.is_none() && case.seed.is_none());
        assert_eq!(case.obligation_ids.len(), 1);
        assert!(ids.contains(case.obligation_ids[0].as_str()));
        assert!(
            case.case_id
                .chars()
                .all(|character| character.is_ascii_alphanumeric() || "_-".contains(character)),
            "{} must be a safe artifact name",
            case.case_id
        );
        let fixture = named(&case.scenario).unwrap();
        assert_eq!(result_dtype(case), Some(fixture.dtype()));
        *per_dtype.entry(fixture.dtype()).or_insert(0usize) += 1;
    }
    assert_eq!(
        per_dtype.into_iter().collect::<Vec<_>>(),
        [("bf16", 196), ("f16", 196), ("f32", 32), ("f64", 24)]
    );
}

#[test]
fn half_remainder_forward_obligations_name_their_references() {
    let (mut parity, mut divergence) = (0, 0);
    for row in ledger_rows() {
        assert_eq!(row.derivative_order(), 0);
        match row.kind() {
            ObligationKind::SupportedDomain => {
                parity += 1;
                assert_eq!(row.reference(), ReferenceNote::Available);
                assert!(row.checks().contains(&CheckKind::ForwardValues));
                assert!(row.checks().contains(&CheckKind::AccuracyOracle));
            }
            ObligationKind::WorkspaceDivergence => {
                divergence += 1;
                assert_eq!(row.checks(), [CheckKind::AccuracyOracle]);
            }
            kind => panic!("unexpected kind {kind:?}"),
        }
    }
    assert_eq!(divergence, DIVERGENT);
    assert_eq!(parity + divergence, FIXTURES);
}

#[test]
fn half_remainder_forward_cases_join_the_remainder_family_with_forced_paths() {
    let all = seed_cases_for("remainder", true).unwrap();
    let is_half = |scenario: &str| scenario.starts_with("half_remainder_");
    let forced = all
        .iter()
        .filter(|case| is_half(&case.scenario) && case.force_path.is_some())
        .count();
    assert!(forced > 0, "no forced-path copy of a half row");
    assert!(
        all.iter()
            .filter(|case| is_half(&case.scenario))
            .all(|case| case.force_path.is_none() || case.derivative_order == 0)
    );
}

const FIXTURES: usize = 448;
const DIVERGENT: usize = 64;
