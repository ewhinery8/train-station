//! Complex constructor obligations: exact keyed components and independent native laws.

mod execute;
mod oracle;
#[cfg(test)]
mod tests;

use train_station::{C64_DTYPE, C128_DTYPE, Distribution, GeneratorState, Tensor, TensorOptions};

use crate::contract::{ConstructionWords, OperationContract};
use crate::correctness::arange_typed::judge_expected;
use crate::correctness::{
    CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote, SeedCase,
};
use crate::fixture::FixtureDtype;
use crate::worker::{CaseRequest, WorkerOutcome};
use crate::{Fixture, ValidationError};

pub(in crate::correctness) use execute::execute;

pub(crate) const DTYPES: &[&str] = &["f32", "f64", "f16", "bf16", "c64", "c128"];
const CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Scenario {
    family: &'static str,
    dtype: &'static str,
    words: ConstructionWords,
}

impl Scenario {
    pub(crate) fn decode(family: &str, attributes: &[u8]) -> Result<Self, ValidationError> {
        let family = match family {
            "uniform" => "uniform",
            "normal" => "normal",
            _ => return Err(ValidationError::setup("unknown complex sampler")),
        };

        let words = ConstructionWords::decode(attributes)?;
        let dtype = match words.0[5] {
            16 => "c64",
            17 => "c128",
            _ => return Err(ValidationError::setup("complex sampler dtype code")),
        };

        if words.0[3] > u64::from(u32::MAX) || words.0[4] > u64::from(u32::MAX) {
            return Err(ValidationError::setup("complex sampler scalar words"));
        }

        Ok(Self {
            family,
            dtype,
            words,
        })
    }

    pub(crate) fn name(self) -> String {
        let [count, seed, counter, location, scale, _] = self.words.0;
        format!(
            "{}_complex_{}_{location:08x}_{scale:08x}_s{seed:x}_c{counter:x}_n{count}",
            self.family, self.dtype
        )
    }

    pub(crate) fn contract(self) -> OperationContract {
        OperationContract::new(self.family, "splitmix-substreams-v1")
            .reference(if self.family == "uniform" {
                "torch.uniform@2.14.0"
            } else {
                "torch.normal@2.14.0"
            })
            .shape_grammar("explicit_constructor")
            .dtypes(DTYPES)
            .devices(&["cpu"])
    }

    fn path(self) -> &'static str {
        if self.family == "uniform" {
            "uniform_cpu"
        } else {
            "normal_cpu"
        }
    }

    pub(crate) fn candidate(self) -> Result<Vec<Tensor>, ValidationError> {
        let [count, seed, counter, location, scale, _] = self.words.0;
        let count =
            usize::try_from(count).map_err(|_| ValidationError::setup("complex sampler count"))?;

        let options = TensorOptions::new(if self.dtype == "c64" {
            &C64_DTYPE
        } else {
            &C128_DTYPE
        });

        let distribution = Distribution::new(
            f64::from(f32::from_bits(location as u32)),
            f64::from(f32::from_bits(scale as u32)),
        );

        let construct = if self.family == "uniform" {
            Tensor::uniform_with
        } else {
            Tensor::normal_with
        };

        construct(
            &[count],
            GeneratorState::new(seed).with_counter(counter),
            distribution,
            options,
        )
        .map(|tensor| vec![tensor])
        .map_err(crate::contract::operation_error)
    }

    fn row(self) -> LedgerRow {
        LedgerRow::new_typed(
            (self.family, 0, self.path(), &self.name(), self.dtype),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, CHECKS),
        )
    }

    pub(crate) fn case(self) -> SeedCase {
        let row = self.row();

        SeedCase {
            case_id: self.name(),
            family: self.family.into(),
            path: self.path().into(),
            contract: self.contract(),
            fixture: Fixture::new(vec![], vec![]),
            attributes: self.words.encode(),
            scenario: self.name(),
            obligation_ids: vec![row.id().into()],
            derivative_order: 0,
            expected_error: false,
            expected_error_kind: None,
            seed: None,
            seed_wide: None,
            force_path: None,
            checks: CHECKS.to_vec(),
            equivalence: EquivalenceKind::NativeContractOnly.as_str(),
            gap: false,
        }
    }

    pub(crate) fn request(self, case_id: &str) -> Result<CaseRequest, ValidationError> {
        Ok(CaseRequest::new(
            case_id,
            (self.family, "splitmix-substreams-v1"),
            (self.words.encode(), Fixture::new(vec![], vec![]).encode()?),
        ))
    }

    pub(crate) fn exact(self, outcome: &WorkerOutcome) -> bool {
        oracle::expected(self).is_ok_and(|expected| judge_expected(&expected, outcome))
    }

    pub(crate) fn law(self, outcome: &WorkerOutcome) -> bool {
        oracle::law(self, outcome)
    }
}

pub(crate) fn candidate(
    family: &str,
    words: ConstructionWords,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, ValidationError> {
    if !inputs.is_empty() {
        return Err(ValidationError::setup("complex sampler takes no inputs"));
    }
    Scenario::decode(family, &words.encode())?.candidate()
}

pub(crate) fn scenarios(family: &'static str) -> Vec<Scenario> {
    let mut result = Vec::new();

    for dtype in ["c64", "c128"] {
        for (count, location, scale) in [
            (0, -0.0f32, 1.0f32),
            (1, 2.0, 0.0),
            (17, -3.5, 7.25),
            (2, 0.0, f32::from_bits(1)),
            (17, f32::MAX / 4.0, 0.0),
            (65_537, 2.0, 1.0),
        ] {
            result.push(Scenario {
                family,
                dtype,
                words: ConstructionWords([
                    count,
                    23,
                    7,
                    u64::from(location.to_bits()),
                    u64::from(scale.to_bits()),
                    u64::from(FixtureDtype::named(dtype).unwrap().code),
                ]),
            });
        }
    }

    result
}

pub(crate) fn cases(family: &'static str) -> Vec<SeedCase> {
    scenarios(family).into_iter().map(Scenario::case).collect()
}

pub(crate) fn ledger_rows() -> Vec<LedgerRow> {
    ["uniform", "normal"]
        .into_iter()
        .flat_map(scenarios)
        .map(Scenario::row)
        .collect()
}
