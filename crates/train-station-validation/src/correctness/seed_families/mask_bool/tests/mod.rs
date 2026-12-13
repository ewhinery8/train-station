use super::*;
use crate::ValidationOperation;
use crate::contract::{AllValidation, AnyValidation};

fn cases(family: &str) -> Vec<SeedCase> {
    let contract = match family {
        "any" => AnyValidation::contract(),
        _ => AllValidation::contract(),
    };
    scenarios(contract, family, &format!("{family}_cpu_scalar")).unwrap()
}

#[test]
fn cases_and_ledger_rows_name_the_same_scenarios_in_order() {
    for family in ["all", "any"] {
        let path = format!("{family}_cpu_scalar");
        let cases = cases(family);
        let names: Vec<&str> = cases.iter().map(|case| case.scenario.as_str()).collect();
        assert_eq!(names, SCENARIOS);
        let rows = ledger_rows(family, &path);
        for (case, row) in cases.iter().zip(&rows) {
            assert_eq!(case.obligation_ids, [row.id().to_string()]);
            assert_eq!(row.dtype(), "bool");
        }
    }
}

#[test]
fn every_input_is_bool_and_the_refusals_carry_their_kinds() {
    for family in ["all", "any"] {
        for case in cases(family) {
            assert!(
                case.fixture
                    .bases()
                    .iter()
                    .all(|base| base.dtype() == "bool"),
                "{family} {}",
                case.scenario
            );

            let expected = case
                .scenario
                .starts_with("bool_error_")
                .then_some(ErrorKind::Index);
            assert_eq!(case.expected_error_kind, expected, "{}", case.scenario);
            assert_eq!(case.expected_error, expected.is_some());
        }
    }
}

#[test]
fn the_matrix_has_both_truth_values_and_every_tail() {
    for (family, decisive) in [("all", 0u8), ("any", 1u8)] {
        let cases = cases(family);
        for lanes in TAILS {
            let name = format!("bool_tail_{lanes}");
            let case = cases.iter().find(|case| case.scenario == name).unwrap();
            let bytes = case.fixture.bases()[0].bytes();
            assert_eq!(bytes.len(), 3 * lanes);
            // Row 0 never decides; row 1 has exactly its last lane decisive; row 2 always does.
            assert!(
                bytes[..lanes].iter().all(|byte| *byte == 1 - decisive),
                "{name}"
            );
            assert_eq!(bytes[2 * lanes - 1], decisive, "{family} {name}");
            assert!(
                bytes[lanes..2 * lanes - 1]
                    .iter()
                    .all(|byte| *byte == 1 - decisive),
                "{family} {name}"
            );
            assert!(
                bytes[2 * lanes..].iter().all(|byte| *byte == decisive),
                "{name}"
            );
        }
    }
}

#[test]
fn any_fixtures_are_the_complements_of_the_all_fixtures() {
    let all = cases("all");
    let any = cases("any");
    for (all_case, any_case) in all.iter().zip(&any) {
        for (left, right) in all_case
            .fixture
            .bases()
            .iter()
            .zip(any_case.fixture.bases())
        {
            assert_eq!(
                left.bytes().len(),
                right.bytes().len(),
                "{}",
                all_case.scenario
            );
            assert!(
                left.bytes()
                    .iter()
                    .zip(right.bytes())
                    .all(|(left_byte, right_byte)| left_byte + right_byte == 1),
                "{}",
                all_case.scenario
            );
        }
    }
}
