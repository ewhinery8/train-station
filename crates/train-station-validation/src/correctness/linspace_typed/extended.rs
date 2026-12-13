//! Integral and complex linspace cells with exact rational fixtures and native parity.

use train_station::{Dtype, Tensor, TensorOptions};

use crate::contract::{ConstructionWords, OperationContract};
use crate::correctness::arange_typed::{Expected, judge_expected};
use crate::correctness::{
    CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote, SeedCase,
};
use crate::fixture::FixtureDtype;
use crate::worker::{CaseRequest, WorkerOutcome};
use crate::{Fixture, ValidationError};

mod oracle;
#[cfg(test)]
mod tests;

pub(crate) const PREFIX: &str = "linspace_extended_";
pub(crate) const DTYPES: &[&str] = &[
    "f32", "f64", "f16", "bf16", "i8", "u8", "i16", "i32", "i64", "c64", "c128",
];
const ADDED: &[&str] = &["i8", "u8", "i16", "i32", "i64", "c64", "c128"];
const CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Scenario {
    pub(super) dtype: FixtureDtype,
    pub(super) words: ConstructionWords,
}

impl Scenario {
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let words = ConstructionWords::decode(bytes)?;
        let dtype = u32::try_from(words.0[5])
            .ok()
            .and_then(FixtureDtype::coded)
            .filter(|dtype| ADDED.contains(&dtype.name))
            .ok_or_else(|| ValidationError::setup("extended linspace dtype code"))?;

        if words.0[1..3] != [23, 7]
            || words.0[3] > u64::from(u32::MAX)
            || words.0[4] > u64::from(u32::MAX)
        {
            return Err(ValidationError::setup(
                "extended linspace endpoint or key words",
            ));
        }

        Ok(Self { dtype, words })
    }

    pub(crate) fn name(self) -> String {
        format!(
            "{PREFIX}{}_{:08x}_{:08x}_n{}",
            self.dtype.name, self.words.0[3], self.words.0[4], self.words.0[0]
        )
    }

    pub(crate) fn expected(self) -> Result<Expected, ValidationError> {
        oracle::expected(self)
    }

    pub(crate) fn judge(self, outcome: &WorkerOutcome) -> bool {
        self.expected()
            .is_ok_and(|expected| judge_expected(&expected, outcome))
    }

    pub(crate) fn candidate(self) -> Result<Vec<Tensor>, ValidationError> {
        let count = usize::try_from(self.words.0[0])
            .map_err(|_| ValidationError::setup("linspace count"))?;
        let output = Tensor::linspace_with(
            f64::from(f32::from_bits(self.words.0[3] as u32)),
            f64::from(f32::from_bits(self.words.0[4] as u32)),
            count,
            TensorOptions::new(dtype(self.dtype.name)),
        )
        .map_err(crate::contract::operation_error)?;

        if output.dtype().name() != self.dtype.name {
            return Err(ValidationError::setup("linspace returned the wrong dtype"));
        }

        Ok(vec![output])
    }

    pub(crate) fn request(self, case_id: &str) -> Result<CaseRequest, ValidationError> {
        Ok(CaseRequest::new(
            case_id,
            ("linspace", "1.0.0"),
            (self.words.encode(), Fixture::new(vec![], vec![]).encode()?),
        ))
    }

    pub(crate) fn row(self) -> LedgerRow {
        let checks = if matches!(self.expected().unwrap(), Expected::Error(_)) {
            &[CheckKind::ExpectedError][..]
        } else {
            CHECKS
        };

        LedgerRow::new_typed(
            ("linspace", 0, "linspace_cpu", &self.name(), self.dtype.name),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, checks),
        )
    }

    pub(crate) fn seed_case(self) -> SeedCase {
        let row = self.row();
        let error = match self.expected().unwrap() {
            Expected::Error(kind) => Some(kind),
            _ => None,
        };

        SeedCase {
            case_id: format!("linspace-{}-0", self.name()),
            family: "linspace".into(),
            path: "linspace_cpu".into(),
            contract: contract(),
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
            equivalence: EquivalenceKind::Direct.as_str(),
            gap: false,
        }
    }
}

pub(crate) fn dtype(name: &str) -> &'static Dtype {
    match name {
        "i8" => &train_station::I8_DTYPE,
        "u8" => &train_station::U8_DTYPE,
        "i16" => &train_station::I16_DTYPE,
        "i32" => &train_station::I32_DTYPE,
        "i64" => &train_station::I64_DTYPE,
        "c64" => &train_station::C64_DTYPE,
        "c128" => &train_station::C128_DTYPE,
        _ => unreachable!("extended dtype"),
    }
}

fn contract() -> OperationContract {
    OperationContract::new("linspace", "1.0.0")
        .reference("torch.linspace@2.14.0")
        .shape_grammar("explicit_constructor")
        .dtypes(DTYPES)
        .devices(&["cpu"])
}

pub(crate) fn scenarios() -> Vec<Scenario> {
    let mut scenarios = Vec::new();
    for &name in ADDED {
        let dtype = FixtureDtype::named(name).unwrap();

        let mut rows = vec![
            (0, 3.75, 9.25),
            (1, 3.75, 9.25),
            (2, 3.75, 9.25),
            (8, 3.75, 9.25),
            (17, 0.0, 16.0),
            (257, 0.0, 16.0),
            (65_537, 0.0, 16.0),
            (17, 16.0, 0.0),
        ];

        if matches!(name, "c64" | "c128") {
            rows[3].0 = 9;
            rows.extend([(1, -0.0, 1.0), (17, 0.0, f32::from_bits(16))]);
        } else {
            let bounds = match name {
                "i8" => (-128.0, 127.0),
                "u8" => (0.0, 255.0),
                "i16" => (-32768.0, 32767.0),
                "i32" => (-1073741824.0, 1073741824.0),
                "i64" => (-4611686018427387904.0, 4611686018427387904.0),
                _ => unreachable!(),
            };
            rows.extend([(17, bounds.0, bounds.1), (2, f32::MAX, 1.0)]);
        }

        for (count, start, end) in rows {
            scenarios.push(Scenario {
                dtype,
                words: ConstructionWords([
                    count,
                    23,
                    7,
                    u64::from(start.to_bits()),
                    u64::from(end.to_bits()),
                    u64::from(dtype.code),
                ]),
            });
        }
    }

    scenarios
}

pub(crate) fn cases() -> Vec<SeedCase> {
    scenarios().into_iter().map(Scenario::seed_case).collect()
}
pub(crate) fn ledger_rows() -> Vec<LedgerRow> {
    scenarios().into_iter().map(Scenario::row).collect()
}
