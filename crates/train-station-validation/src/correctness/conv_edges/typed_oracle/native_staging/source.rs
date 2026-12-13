//! Immutable plain source specifications from the canonical unannotated case factory.
use std::{collections::BTreeMap, sync::OnceLock};

use super::{Scope, scopes::SCOPES};
use crate::{
    Fixture,
    correctness::{CheckKind, SeedCase},
};

struct SourceSpec {
    fixture: Fixture,
    attributes: Vec<u8>,
    seed: Option<Vec<u32>>,
    seed_wide: Option<Vec<u64>>,
    family: String,
    path: String,
    scenario: String,
    contract: String,
    derivative_order: u32,
    expected_error: bool,
    error_kind: Option<train_station::ErrorKind>,
    checks: Vec<CheckKind>,
    gap: bool,
}

impl SourceSpec {
    fn new(case: SeedCase) -> Self {
        Self {
            fixture: case.fixture,
            attributes: case.attributes,
            seed: case
                .seed
                .map(|values| values.into_iter().map(f32::to_bits).collect()),
            seed_wide: case
                .seed_wide
                .map(|values| values.into_iter().map(f64::to_bits).collect()),
            family: case.family,
            path: case.path,
            scenario: case.scenario,
            // A plain immutable value covers the full contract, including fields
            // without individual accessors; no runtime operation/trait is retained.
            contract: format!("{:?}", case.contract),
            derivative_order: case.derivative_order,
            expected_error: case.expected_error,
            error_kind: case.expected_error_kind,
            checks: case.checks,
            gap: case.gap,
        }
    }

    fn matches(&self, case: &SeedCase) -> bool {
        let seed = case.seed.as_ref().map(|values| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        });
        let seed_wide = case.seed_wide.as_ref().map(|values| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        });

        let mut checks = self.checks.clone();
        if case.force_path.is_some() && !checks.contains(&CheckKind::Dispatch) {
            checks.push(CheckKind::Dispatch);
        }

        self.fixture == case.fixture
            && self.attributes == case.attributes
            && self.seed == seed
            && self.seed_wide == seed_wide
            && self.family == case.family
            && self.path == case.path
            && self.scenario == case.scenario
            && self.contract == format!("{:?}", case.contract)
            && self.derivative_order == case.derivative_order
            && self.expected_error == case.expected_error
            && self.error_kind == case.expected_error_kind
            && checks == case.checks
            && self.gap == case.gap
    }
}

pub(super) fn scope(case: &SeedCase) -> Option<&'static Scope> {
    let identity = if let Some((path, version)) = &case.force_path {
        let registered =
            crate::correctness::cases_catalog::registered_float_paths(&case.family).ok()?;
        if !registered
            .iter()
            .any(|registered| registered.name == *path && registered.version == *version)
        {
            return None;
        }
        case.case_id.strip_suffix(&format!("-{path}-{version}"))?
    } else {
        &case.case_id
    };

    let scope = SCOPES.iter().find(|scope| scope.identity == identity)?;
    static SOURCES: OnceLock<BTreeMap<String, SourceSpec>> = OnceLock::new();
    let sources = SOURCES.get_or_init(|| {
        ["conv1d", "conv2d"]
            .into_iter()
            .flat_map(|family| {
                crate::correctness::conv::source_cases(family)
                    .expect("valid canonical convolution sources")
            })
            .filter(|source| SCOPES.iter().any(|scope| scope.identity == source.case_id))
            .map(|case| (case.case_id.clone(), SourceSpec::new(case)))
            .collect()
    });
    sources.get(identity)?.matches(case).then_some(scope)
}
