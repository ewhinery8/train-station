//! Ordered seed-case assembly shared by operation-family fixture generators.
use train_station::ErrorKind;

use super::{SeedCase, family_dtype};
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::{Fixture, OperationContract};
pub(in crate::correctness) struct OrderSpec<'a> {
    pub fixture: &'a Fixture,
    pub attributes: Vec<u8>,
    pub derivative_order: u32,
    pub seed: Option<Vec<f32>>,
    pub expected_error: bool,
    pub checks: &'static [CheckKind],
    pub equivalence: EquivalenceKind,
}

pub(in crate::correctness) fn order_case(
    contract: OperationContract,
    names: (&str, &str, &str),
    spec: OrderSpec<'_>,
) -> SeedCase {
    let (family, path, scenario) = names;
    let kind = if spec.expected_error {
        Some(ErrorKind::Shape)
    } else {
        None
    };

    SeedCase {
        case_id: format!("{family}-{scenario}-{}", spec.derivative_order),
        family: family.to_string(),
        path: path.to_string(),
        contract,
        fixture: spec.fixture.clone(),
        attributes: spec.attributes,
        scenario: scenario.to_string(),
        obligation_ids: vec![
            LedgerRow::new_typed(
                (
                    family,
                    spec.derivative_order,
                    path,
                    scenario,
                    family_dtype(family),
                ),
                ObligationKind::SupportedDomain,
                (ReferenceNote::Available, spec.checks),
            )
            .id()
            .to_string(),
        ],
        derivative_order: spec.derivative_order,
        expected_error: spec.expected_error,
        expected_error_kind: kind,
        seed: spec.seed,
        seed_wide: None,
        force_path: None,
        checks: spec.checks.to_vec(),
        equivalence: spec.equivalence.as_str(),
        gap: false,
    }
}
