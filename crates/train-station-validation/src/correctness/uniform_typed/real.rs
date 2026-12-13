//! F64 and half constructor cells beside the frozen F32 requests. Word 5 is the fixture
//! dtype code; words 0..4 keep their legacy meaning, including F32 scalar parameters.

use train_station::{Distribution, GeneratorState, Tensor, TensorOptions};

use crate::contract::{ConstructionWords, OperationContract, RangeKind};
use crate::correctness::arange_typed::{Expected, judge_expected};
use crate::correctness::cases::SeedCase;
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::{CaseRequest, WorkerOutcome};
use crate::{Fixture, ValidationError};

pub(crate) const DTYPES: &[&str] = &["f32", "f64", "f16", "bf16"];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct RealScenario {
    pub family: &'static str,
    pub kind: RangeKind,
    pub words: ConstructionWords,
}

impl RealScenario {
    pub fn decode(family: &str, attributes: &[u8]) -> Result<Self, ValidationError> {
        let words = ConstructionWords::decode(attributes)?;
        let family = match family {
            "uniform" => "uniform",
            "normal" => "normal",
            "linspace" => "linspace",
            _ => return Err(ValidationError::setup("unknown real constructor")),
        };
        let kind = u32::try_from(words.0[5])
            .ok()
            .and_then(RangeKind::from_code)
            .filter(|kind| matches!(kind, RangeKind::F64 | RangeKind::F16 | RangeKind::Bf16))
            .ok_or_else(|| ValidationError::setup("real constructor dtype code"))?;

        if words.0[3] > u64::from(u32::MAX)
            || words.0[4] > u64::from(u32::MAX)
            || (family == "linspace" && words.0[1..3] != [23, 7])
        {
            return Err(ValidationError::setup(
                "real constructor scalar or key words",
            ));
        }

        Ok(Self {
            family,
            kind,
            words,
        })
    }

    pub fn name(self) -> String {
        let [count, seed, counter, first, second, _] = self.words.0;
        format!(
            "{}_real_{}_{first:08x}_{second:08x}_s{seed:x}_c{counter:x}_n{count}",
            self.family,
            self.kind.dtype().name()
        )
    }

    pub fn contract(self) -> OperationContract {
        contract(self.family)
    }

    pub fn expected(self) -> Result<Expected, ValidationError> {
        super::real_oracle::expected(self)
    }

    pub fn judge(self, outcome: &WorkerOutcome) -> bool {
        self.expected()
            .is_ok_and(|expected| judge_expected(&expected, outcome))
    }

    pub fn judge_distribution(self, outcome: &WorkerOutcome) -> bool {
        super::real_judge::holds(self, outcome)
    }

    pub fn request(self, case_id: &str) -> Result<CaseRequest, ValidationError> {
        Ok(CaseRequest::new(
            case_id,
            (self.family, self.contract().semantic_version()),
            (self.words.encode(), Fixture::new(vec![], vec![]).encode()?),
        ))
    }

    pub fn candidate(self) -> Result<Vec<Tensor>, ValidationError> {
        let [count, seed, counter, first, second, _] = self.words.0;
        let count =
            usize::try_from(count).map_err(|_| ValidationError::setup("constructor count"))?;
        let options = TensorOptions::new(self.kind.dtype());
        let generator = GeneratorState::new(seed).with_counter(counter);
        let first = f64::from(f32::from_bits(first as u32));
        let second = f64::from(f32::from_bits(second as u32));
        let distribution = Distribution::new(first, second);

        let result = match self.family {
            "uniform" => Tensor::uniform_with(&[count], generator, distribution, options),
            "normal" => Tensor::normal_with(&[count], generator, distribution, options),
            _ => Tensor::linspace_with(first, second, count, options),
        }
        .map_err(crate::contract::operation_error)?;

        if result.dtype() != self.kind.dtype() {
            return Err(ValidationError::setup(
                "real constructor returned the wrong dtype",
            ));
        }

        Ok(vec![result])
    }

    pub fn row(self) -> LedgerRow {
        let checks: &[CheckKind] = if matches!(self.expected().unwrap(), Expected::Error(_)) {
            &[CheckKind::ExpectedError]
        } else {
            &[
                CheckKind::ForwardStructure,
                CheckKind::ForwardValues,
                CheckKind::AccuracyOracle,
            ]
        };

        LedgerRow::new_typed(
            (
                self.family,
                0,
                path(self.family),
                &self.name(),
                self.kind.dtype().name(),
            ),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, checks),
        )
    }

    pub fn seed_case(self) -> SeedCase {
        let row = self.row();
        let error = match self.expected().unwrap() {
            Expected::Error(kind) => Some(kind),
            _ => None,
        };
        SeedCase {
            case_id: format!("{}-{}-0", self.family, self.name()),
            family: self.family.into(),
            path: path(self.family).into(),
            contract: self.contract(),
            fixture: Fixture::new(vec![], vec![]),
            attributes: self.words.encode(),
            scenario: self.name(),
            obligation_ids: vec![row.id().into()],
            derivative_order: 0,
            expected_error: error.is_some(),
            expected_error_kind: error,
            seed: None,
            seed_wide: None,
            force_path: None,
            checks: row.checks().to_vec(),
            equivalence: if self.family == "linspace" {
                EquivalenceKind::Direct.as_str()
            } else {
                EquivalenceKind::NativeContractOnly.as_str()
            },
            gap: false,
        }
    }
}

pub(crate) fn contract(family: &str) -> OperationContract {
    let (family, version, recipe) = match family {
        "uniform" => ("uniform", "splitmix-substreams-v1", "torch.uniform@2.14.0"),
        "normal" => ("normal", "splitmix-substreams-v1", "torch.normal@2.14.0"),
        "linspace" => ("linspace", "1.0.0", "torch.linspace@2.14.0"),
        _ => unreachable!("real constructor family"),
    };
    OperationContract::new(family, version)
        .reference(recipe)
        .shape_grammar("explicit_constructor")
        .dtypes(DTYPES)
        .devices(&["cpu"])
}

pub(crate) fn candidate(
    family: &str,
    words: ConstructionWords,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, ValidationError> {
    if !inputs.is_empty() {
        return Err(ValidationError::setup("construction takes no inputs"));
    }
    RealScenario::decode(family, &words.encode())?.candidate()
}

fn path(family: &str) -> &'static str {
    match family {
        "uniform" => "uniform_cpu",
        "normal" => "normal_cpu",
        "linspace" => "linspace_cpu",
        _ => unreachable!(),
    }
}

/// Only exact native interpolation fixtures are advertised here; arbitrary interpolation
/// numerics remain covered by the independent oracle, without inventing native dispositions.
pub(crate) fn scenarios(family: &'static str) -> Vec<RealScenario> {
    let mut scenarios = Vec::new();
    for kind in [RangeKind::F64, RangeKind::F16, RangeKind::Bf16] {
        let tiny = match kind {
            RangeKind::F16 => 2f32.powi(-24),
            RangeKind::Bf16 => 2f32.powi(-133),
            _ => f32::from_bits(1),
        };

        let rows: Vec<(f32, f32, u64)> = if family == "linspace" {
            vec![
                (-0.0, 1.0, 0),
                (-0.0, 1.0, 1),
                (-2.0, 2.0, 17),
                (0.0, tiny, 2),
                (1.0, -1.0, 257),
                (0.0, 1.0, 2),
            ]
        } else {
            vec![
                (0.0, 1.0, 0),
                (0.0, 1.0, 1),
                (-3.0, 6.0, 17),
                (0.0, tiny, 1),
                (-0.0, 0.0, 17),
                (0.0, 1.0, 65_537),
                (17.0, 8.0, 65_537),
                (0.0, -1.0, 0),
            ]
        };

        for (first, second, count) in rows {
            scenarios.push(RealScenario {
                family,
                kind,
                words: ConstructionWords([
                    count,
                    23,
                    7,
                    u64::from(first.to_bits()),
                    u64::from(second.to_bits()),
                    u64::from(kind.code()),
                ]),
            });
        }
    }

    scenarios
}

pub(in crate::correctness) fn cases(family: &'static str) -> Vec<SeedCase> {
    scenarios(family)
        .into_iter()
        .map(RealScenario::seed_case)
        .collect()
}

pub(in crate::correctness) fn ledger_rows(family: &'static str) -> Vec<LedgerRow> {
    scenarios(family)
        .into_iter()
        .map(RealScenario::row)
        .collect()
}
