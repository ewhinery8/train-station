use crate::correctness::{
    CheckKind, LedgerRow, ObligationKind, ReferenceNote, SeedCase, seed_cases_for, shipping_ledger,
};
use crate::support_ledger::coverage::{require_seed_coverage, require_seed_coverage_with};

fn f32_case() -> SeedCase {
    seed_cases_for("lerp", false)
        .unwrap()
        .into_iter()
        .find(|case| case.scenario == "contiguous" && case.derivative_order == 0)
        .unwrap()
}

fn row(dtype: &'static str, order: u32) -> LedgerRow {
    LedgerRow::new_typed(
        ("lerp", order, "lerp_cpu_scalar", "contiguous", dtype),
        ObligationKind::SupportedDomain,
        (
            ReferenceNote::Available,
            if order == 0 {
                &[CheckKind::ForwardValues]
            } else {
                &[CheckKind::Vjp]
            },
        ),
    )
}

fn assert_missing(row: &LedgerRow, cases: Vec<SeedCase>) {
    let error = require_seed_coverage_with(std::slice::from_ref(row), |_| Ok(cases.clone()))
        .expect_err("a supported row without its witness must block the ledger gate");
    assert!(error.message().contains(row.id()), "{error:?}");
}

#[test]
fn every_shipping_supported_row_has_a_generated_seed_witness() {
    let ledger = shipping_ledger();
    assert!(
        ledger
            .rows()
            .iter()
            .any(|row| row.kind() == ObligationKind::SupportedDomain)
    );
    require_seed_coverage(ledger.rows()).unwrap();
}

#[test]
fn an_injected_orphan_blocks_the_gate_and_names_the_row() {
    let orphan = LedgerRow::new(
        ("lerp", 0, "lerp_cpu_scalar", "injected_orphan"),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, &[CheckKind::ForwardValues]),
    );

    let mut rows = shipping_ledger().rows().to_vec();
    rows.push(orphan.clone());

    let error = require_seed_coverage(&rows).unwrap_err();
    assert!(error.message().contains(orphan.id()), "{error:?}");
}

#[test]
fn an_f32_case_cannot_witness_an_f64_row_with_the_same_path_and_scenario() {
    let case = f32_case();
    require_seed_coverage_with(&[row("f32", 0)], |_| Ok(vec![case.clone()])).unwrap();
    assert_missing(&row("f64", 0), vec![case]);
}

#[test]
fn a_claimed_obligation_does_not_override_case_geometry_order_or_gap() {
    let requirement = row("f32", 0);
    let case = f32_case();

    for fault in 0..7 {
        let mut wrong = case.clone();
        match fault {
            0 => wrong.family.push_str("_other"),
            1 => wrong.path.push_str("_other"),
            2 => wrong.scenario.push_str("_other"),
            3 => wrong.derivative_order = 2,
            4 => wrong.gap = true,
            5 => wrong.force_path = Some(("another_kernel".into(), "1.0.0".into())),
            _ => {
                wrong.obligation_ids = wrong
                    .obligation_ids
                    .iter()
                    .map(|id| id.replace("/cpu/", "/other_device/"))
                    .collect();
            }
        }

        assert_missing(&requirement, vec![wrong]);
    }

    assert_missing(&row("f32", 1), vec![case]);
}

#[test]
fn joint_seeded_cases_witness_only_their_explicit_forward_obligations() {
    let case = seed_cases_for("where_cond", false)
        .unwrap()
        .into_iter()
        .find(|case| {
            case.scenario.starts_with("typed_where_")
                && case.derivative_order == 1
                && case
                    .obligation_ids
                    .iter()
                    .any(|id| id.starts_with("where_cond/f32/cpu/0/"))
        })
        .unwrap();

    let ledger = shipping_ledger();
    let requirement = ledger
        .rows()
        .iter()
        .find(|row| {
            row.derivative_order() == 0 && case.obligation_ids.iter().any(|id| id == row.id())
        })
        .unwrap();

    require_seed_coverage_with(std::slice::from_ref(requirement), |_| {
        Ok(vec![case.clone()])
    })
    .unwrap();

    let mut unowned = case.clone();
    unowned.obligation_ids.retain(|id| id != requirement.id());
    assert_missing(requirement, vec![unowned]);

    let mut unchecked = case;
    unchecked
        .checks
        .retain(|&kind| kind != CheckKind::CanonicalInvariance);
    assert_missing(requirement, vec![unchecked]);
}

#[test]
fn reference_future_and_divergence_rows_do_not_claim_supported_witnesses() {
    let rows: Vec<_> = [
        ObligationKind::ReferenceGap,
        ObligationKind::FutureGap,
        ObligationKind::WorkspaceDivergence,
    ]
    .into_iter()
    .map(|kind| {
        LedgerRow::new(
            ("unshipped", 0, "path", "scenario"),
            kind,
            (ReferenceNote::Unavailable, &[CheckKind::ForwardValues]),
        )
    })
    .collect();

    require_seed_coverage_with(&rows, |_| panic!("only supported families need witnesses"))
        .unwrap();
}

#[test]
fn a_generation_error_names_the_rows_it_cannot_exercise() {
    let requirement = row("f32", 0);
    let error = require_seed_coverage_with(std::slice::from_ref(&requirement), |_| {
        Err(crate::ValidationError::setup("injected generation failure"))
    })
    .unwrap_err();

    assert!(error.message().contains(requirement.id()), "{error:?}");
    assert!(error.message().contains("injected generation failure"));
}
