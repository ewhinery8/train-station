//! One concrete forward obligation per half and mixed-pair `div_floor` fixture.

use std::collections::HashSet;

use super::{fixtures, forward_cases as cases, ledger_rows, named, result_dtype};
use crate::correctness::{CheckKind, ObligationKind, ReferenceNote, seed_cases_for};

#[test]
fn half_div_floor_forward_cases_cover_every_fixture_once() {
    let rows = ledger_rows();
    let cases = cases();

    assert_eq!(fixtures().len(), 404);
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
            ("div_floor", 0)
        );
        assert_eq!(case.path, "div_floor_cpu_scalar");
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
        [("bf16", BF16), ("f16", F16), ("f32", F32), ("f64", F64)]
    );
}

#[test]
fn half_div_floor_forward_obligations_name_their_references() {
    let (mut parity, mut divergence) = (0, 0);
    for row in ledger_rows() {
        assert_eq!(row.derivative_order(), 0);
        match row.kind() {
            ObligationKind::SupportedDomain => {
                parity += 1;
                let native = row.checks().contains(&CheckKind::ForwardValues);
                assert_eq!(
                    row.reference(),
                    if native {
                        ReferenceNote::Available
                    } else {
                        ReferenceNote::Unavailable
                    }
                );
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
    assert_eq!(parity + divergence, 404);
}

#[test]
fn half_div_floor_forward_cases_join_the_div_floor_family_with_forced_paths() {
    let all = seed_cases_for("div_floor", true).unwrap();
    let forced = all
        .iter()
        .filter(|case| case.scenario.starts_with("half_div_floor_") && case.force_path.is_some())
        .count();

    assert!(forced > 0, "no forced-path copy of a half row");
    assert!(
        all.iter()
            .filter(|case| case.scenario.starts_with("half_div_floor_"))
            .all(|case| case.force_path.is_none() || case.derivative_order == 0)
    );
}

const BF16: usize = 183;
const F16: usize = 183;
const F32: usize = 24;
const F64: usize = 14;
const DIVERGENT: usize = 44;
