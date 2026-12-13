//! Typed masked cases beside the established F32 layout and error matrix.

use crate::correctness::gather_mask_matrix::{MASKED_CHECKS, masked_scenarios};
use crate::correctness::shipping::FORWARD_CHECKS;

pub(super) fn masked_dtype_cases(family: &str) -> Vec<crate::correctness::cases::SeedCase> {
    use crate::contract::{
        MaskedFillValidation, MaskedScatterValidation, MaskedSelectValidation, ValidationOperation,
    };

    masked_scenarios(family)
        .into_iter()
        .map(|scenario| crate::correctness::cases::SeedCase {
            case_id: format!("{}-{}", scenario.family, scenario.name()),
            family: scenario.family.into(),
            path: scenario.path().into(),
            contract: match scenario.family {
                "masked_fill" => MaskedFillValidation::contract(),
                "masked_select" => MaskedSelectValidation::contract(),
                _ => MaskedScatterValidation::contract(),
            },
            fixture: scenario.fixture(),
            attributes: scenario.attributes(),
            scenario: scenario.name(),
            obligation_ids: scenario.rows().iter().map(|row| row.id().into()).collect(),
            derivative_order: u32::from(scenario.gradient()),
            expected_error: false,
            expected_error_kind: None,
            seed: None,
            seed_wide: None,
            force_path: None,
            checks: if scenario.gradient() {
                MASKED_CHECKS.to_vec()
            } else {
                FORWARD_CHECKS.to_vec()
            },
            equivalence: crate::correctness::EquivalenceKind::Direct.as_str(),
            gap: false,
        })
        .collect()
}

#[test]
fn typed_masked_cases_cover_every_shipping_obligation_once() {
    use crate::correctness::cases::seed_cases_for;
    use crate::correctness::shipping::VJP_CHECKS;
    use crate::correctness::shipping_ledger;

    let ledger = shipping_ledger();
    for forced in [false, true] {
        for family in ["masked_select", "masked_fill", "masked_scatter"] {
            let cases = seed_cases_for(family, forced).expect("masked cases");
            let typed: Vec<_> = cases
                .iter()
                .filter(|case| case.scenario.starts_with("typed_mask_"))
                .collect();

            assert_eq!(typed.len(), 68);
            assert_eq!(
                typed
                    .iter()
                    .filter(|case| case.derivative_order == 1)
                    .count(),
                24
            );

            let rows: Vec<_> = ledger
                .rows()
                .iter()
                .filter(|row| row.family() == family && row.scenario().starts_with("typed_mask_"))
                .collect();
            assert_eq!(rows.len(), 92);

            for row in rows {
                // The controller assigns forward checks to order zero and gradient checks to one.
                assert_eq!(
                    row.checks(),
                    if row.derivative_order() == 0 {
                        FORWARD_CHECKS
                    } else {
                        VJP_CHECKS
                    }
                );

                let matched: Vec<_> = typed
                    .iter()
                    .filter(|case| case.obligation_ids.iter().any(|id| id == row.id()))
                    .collect();

                assert_eq!(matched.len(), 1, "{}", row.id());
                assert!(matched[0].force_path.is_none());
                assert!(
                    row.checks()
                        .iter()
                        .all(|kind| matched[0].checks.contains(kind))
                );
            }
        }
    }
}

#[test]
fn density_masked_cases_cover_every_forward_obligation_once() {
    use crate::correctness::cases::seed_cases_for;
    use crate::correctness::shipping_ledger;

    let ledger = shipping_ledger();
    for forced in [false, true] {
        for family in ["masked_select", "masked_fill"] {
            let cases = seed_cases_for(family, forced).expect("masked cases");
            let density: Vec<_> = cases
                .iter()
                .filter(|case| case.scenario.starts_with("density_mask_"))
                .collect();

            // Five element widths, five densities (both controls) and three lengths.
            assert_eq!(density.len(), 75);
            assert!(density.iter().all(|case| case.derivative_order == 0));
            assert!(density.iter().all(|case| case.force_path.is_none()));

            let rows: Vec<_> = ledger
                .rows()
                .iter()
                .filter(|row| row.family() == family && row.scenario().starts_with("density_mask_"))
                .collect();
            assert_eq!(rows.len(), 75);

            for row in rows {
                let matched = density
                    .iter()
                    .filter(|case| case.obligation_ids.iter().any(|id| id == row.id()))
                    .count();
                assert_eq!(matched, 1, "{}", row.id());
            }
        }
    }
}

#[test]
fn density_masks_select_the_named_fraction_and_exact_controls() {
    for scenario in masked_scenarios("masked_select")
        .into_iter()
        .filter(|scenario| scenario.percent.is_some() && scenario.count == 32_771)
    {
        let selected = scenario.expected_output().shape()[0] as f64;
        let fraction = selected / scenario.count as f64;
        let percent = f64::from(scenario.percent.expect("density scenario"));

        match scenario.percent {
            Some(0) => assert_eq!(selected, 0.0),
            Some(100) => assert_eq!(selected, scenario.count as f64),
            _ => assert!(
                (fraction * 100.0 - percent).abs() < 2.0,
                "{}",
                scenario.name()
            ),
        }
    }
}
