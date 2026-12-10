//! Output dtype cells. Word 5 is the fixture dtype code; zero preserves the I64 wire.
//! Native dispositions follow ATen v2.14.0 DistributionTemplates.h and are rechecked at runtime.

use std::sync::OnceLock;

use train_station::{BOOL_DTYPE, Dtype, GeneratorState, IntegerRange, Tensor, TensorOptions};

use crate::ValidationError;
use crate::contract::{ConstructionWords, RangeKind};
use crate::correctness::arange_typed::NativeOutcome;
use crate::correctness::randint_typed::RandintScenario;
use crate::worker::{EncodedTensor, WorkerOutcome};

pub(crate) const DTYPES: &[&str] = &[
    "i8", "i16", "i32", "i64", "i128", "u8", "u16", "u32", "u64", "u128", "bool",
];

const BOOL_CODE: u64 = 2;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum SampleDtype {
    Numeric(RangeKind),
    Bool,
}

impl SampleDtype {
    pub(super) fn decode(value: u64) -> Result<Self, ValidationError> {
        if value == BOOL_CODE {
            return Ok(Self::Bool);
        }
        decode(value).map(Self::Numeric)
    }

    #[inline]
    pub(super) const fn code(self) -> u64 {
        match self {
            Self::Numeric(kind) => code(kind),
            Self::Bool => BOOL_CODE,
        }
    }

    #[inline]
    pub(super) const fn dtype(self) -> &'static Dtype {
        match self {
            Self::Numeric(kind) => kind.dtype(),
            Self::Bool => &BOOL_DTYPE,
        }
    }

    pub(super) fn admits(self, value: i64) -> bool {
        match self {
            Self::Numeric(RangeKind::F16) => value.unsigned_abs() <= 1 << 11,
            Self::Numeric(RangeKind::Bf16) => value.unsigned_abs() <= 1 << 8,
            Self::Numeric(RangeKind::F32) => value.unsigned_abs() <= 1 << 24,
            Self::Numeric(RangeKind::F64) => value.unsigned_abs() <= 1 << 53,
            Self::Numeric(RangeKind::U128) => value >= 0,
            Self::Numeric(kind) => kind.admits(value as i128 as u128),
            Self::Bool => matches!(value, 0 | 1),
        }
    }
}

impl From<RangeKind> for SampleDtype {
    fn from(kind: RangeKind) -> Self {
        Self::Numeric(kind)
    }
}

#[inline]
pub(in crate::correctness) const fn is_integer(kind: RangeKind) -> bool {
    !matches!(
        kind,
        RangeKind::F16 | RangeKind::Bf16 | RangeKind::F32 | RangeKind::F64
    )
}

#[inline]
pub(in crate::correctness) const fn code(kind: RangeKind) -> u64 {
    if matches!(kind, RangeKind::I64) {
        0
    } else {
        kind.code() as u64
    }
}

pub(in crate::correctness) const fn is_real(kind: RangeKind) -> bool {
    matches!(
        kind,
        RangeKind::F16 | RangeKind::Bf16 | RangeKind::F32 | RangeKind::F64
    )
}

pub(in crate::correctness) fn decode(code: u64) -> Result<RangeKind, ValidationError> {
    if code == 0 {
        return Ok(RangeKind::I64);
    }
    u32::try_from(code)
        .ok()
        .and_then(RangeKind::from_code)
        .filter(|kind| *kind != RangeKind::I64)
        .ok_or_else(|| ValidationError::setup("integer constructor dtype code"))
}

/// Little-endian storage of an exact integer sample. Floats use their numeric encoding.
pub(in crate::correctness) fn encode_sample(value: i64, kind: RangeKind) -> Vec<u8> {
    match kind {
        RangeKind::F32 => (value as f32).to_le_bytes().to_vec(),
        RangeKind::F64 => (value as f64).to_le_bytes().to_vec(),
        RangeKind::F16 => train_station::F16::from_f32(value as f32)
            .to_bits()
            .to_le_bytes()
            .to_vec(),
        RangeKind::Bf16 => train_station::Bf16::from_f32(value as f32)
            .to_bits()
            .to_le_bytes()
            .to_vec(),
        _ => {
            let width = kind.dtype().element_stride();
            i128::from(value).to_le_bytes()[..width].to_vec()
        }
    }
}

/// Candidate adapter for the construction contract. The output frame has no dtype tag,
/// so validate the live tensor dtype before encoding its bytes.
pub(crate) fn candidate(
    words: ConstructionWords,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, ValidationError> {
    if !inputs.is_empty() {
        return Err(ValidationError::setup("construction takes no inputs"));
    }

    let ConstructionWords([count, seed, counter, low, high, code]) = words;
    let kind = SampleDtype::decode(code)?;
    let count = usize::try_from(count).map_err(|_| ValidationError::setup("randint count"))?;

    let tensor = Tensor::randint_with(
        &[count],
        GeneratorState::new(seed).with_counter(counter),
        IntegerRange::new(low as i64, high as i64),
        TensorOptions::new(kind.dtype()),
    )
    .map_err(crate::contract::operation_error)?;

    if tensor.dtype() != kind.dtype() {
        return Err(ValidationError::setup("randint returned the wrong dtype"));
    }

    Ok(vec![tensor])
}

/// Widen encoded integer lanes for the existing independent distribution judges. Refuse
/// truncated frames and values outside the I64 bounds retained by the constructor API.
pub(in crate::correctness) fn widen(
    outcome: &WorkerOutcome,
    kind: RangeKind,
) -> Option<WorkerOutcome> {
    widen_samples(outcome, kind.into())
}

pub(super) fn widen_samples(outcome: &WorkerOutcome, kind: SampleDtype) -> Option<WorkerOutcome> {
    let (WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs)) = outcome else {
        return None;
    };

    if outputs.len() != 1 {
        return None;
    }

    let output = &outputs[0];
    let width = kind.dtype().element_stride();

    if output.bytes().len() % width != 0 {
        return None;
    }

    let signed = matches!(
        kind,
        SampleDtype::Numeric(
            RangeKind::I8 | RangeKind::I16 | RangeKind::I32 | RangeKind::I64 | RangeKind::I128
        )
    );

    let mut bytes = Vec::with_capacity(output.bytes().len() / width * 8);
    for lane in output.bytes().chunks_exact(width) {
        let value = match kind {
            SampleDtype::Bool if lane[0] <= 1 => i64::from(lane[0]),
            SampleDtype::Bool => return None,
            SampleDtype::Numeric(kind) if is_real(kind) => decode_real(lane, kind)?,
            SampleDtype::Numeric(_) => {
                let mut bits = [if signed && lane[width - 1] & 0x80 != 0 {
                    0xff
                } else {
                    0
                }; 16];
                bits[..width].copy_from_slice(lane);

                if !signed && u128::from_le_bytes(bits) > i64::MAX as u128 {
                    return None;
                }

                i64::try_from(i128::from_le_bytes(bits)).ok()?
            }
        };

        bytes.extend(value.to_le_bytes());
    }

    Some(WorkerOutcome::Outputs(vec![EncodedTensor::new(
        output.shape().to_vec(),
        bytes,
    )]))
}

pub(super) fn shipped() -> &'static [(RandintScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(RandintScenario, NativeOutcome)>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut rows = Vec::new();

        for kind in RangeKind::ALL
            .into_iter()
            .filter(|kind| is_integer(*kind) && *kind != RangeKind::I64)
        {
            let (low, high) = match kind {
                RangeKind::I8 => (i8::MIN as i64, i8::MAX as i64 + 1),
                RangeKind::I16 => (i16::MIN as i64, i16::MAX as i64 + 1),
                RangeKind::I32 => (i32::MIN as i64, i32::MAX as i64 + 1),
                RangeKind::I128 => (i64::MIN, i64::MAX),
                RangeKind::U8 => (0, u8::MAX as i64 + 1),
                RangeKind::U16 => (0, u16::MAX as i64 + 1),
                RangeKind::U32 => (0, u32::MAX as i64 + 1),
                _ => (0, i64::MAX),
            };

            let mut requests = vec![
                ((23, 7), (low, high), 0, NativeOutcome::Agrees),
                ((23, 7), (low, low + 1), 1, NativeOutcome::Agrees),
                ((23, 7), (low, high), 257, NativeOutcome::SameDistribution),
                (
                    (23, 7),
                    (low, high),
                    65_537,
                    NativeOutcome::SameDistribution,
                ),
                (
                    (23, u64::MAX - 17),
                    (low, high),
                    17,
                    NativeOutcome::SameDistribution,
                ),
                ((23, u64::MAX), (low, high), 17, NativeOutcome::OtherValues),
                ((23, 7), (1, 1), 0, NativeOutcome::Agrees),
            ];

            if low > i64::MIN {
                requests.push(((23, 7), (low - 1, high), 0, NativeOutcome::Agrees));
            }
            if high < i64::MAX {
                requests.push(((23, 7), (low, high + 1), 1, NativeOutcome::Agrees));
            }

            for (key, range, count, native) in requests {
                let scenario =
                    RandintScenario::with_dtype(key, range, (count, kind.into())).unwrap();

                let native = if matches!(kind, RangeKind::I128 | RangeKind::U128) {
                    NativeOutcome::NoAnalogue
                } else {
                    native
                };

                rows.push((scenario, native));
            }
        }

        rows
    })
}

fn decode_real(lane: &[u8], kind: RangeKind) -> Option<i64> {
    let value = match kind {
        RangeKind::F32 => f32::from_le_bytes(lane.try_into().ok()?) as f64,
        RangeKind::F64 => f64::from_le_bytes(lane.try_into().ok()?),
        RangeKind::F16 => f64::from(
            train_station::F16::from_bits(u16::from_le_bytes(lane.try_into().ok()?)).to_f32(),
        ),
        RangeKind::Bf16 => f64::from(
            train_station::Bf16::from_bits(u16::from_le_bytes(lane.try_into().ok()?)).to_f32(),
        ),
        _ => return None,
    };

    if value.fract() == 0.0 && value >= i64::MIN as f64 && value <= i64::MAX as f64 {
        Some(value as i64)
    } else {
        None
    }
}

/// The real floating and Bool output cases LibTorch `randint` answers.
pub(super) fn answered_shipped() -> &'static [(RandintScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(RandintScenario, NativeOutcome)>> = OnceLock::new();
    SET.get_or_init(|| {
        use NativeOutcome::{Agrees, SameDistribution};

        let real = [
            RangeKind::F32,
            RangeKind::F64,
            RangeKind::F16,
            RangeKind::Bf16,
        ]
        .into_iter()
        .map(|kind| {
            (
                RandintScenario::with_dtype((23, 7), (0, 4), (4, kind.into())).unwrap(),
                SameDistribution,
            )
        });
        let boolean = [
            ((0, 2), 0, Agrees),
            ((0, 1), 17, Agrees),
            ((1, 2), 17, Agrees),
            ((0, 2), 65_537, SameDistribution),
            ((-1, 2), 0, Agrees),
            ((0, 3), 1, Agrees),
        ]
        .into_iter()
        .map(|(range, count, native)| {
            (
                RandintScenario::with_dtype((23, 7), range, (count, SampleDtype::Bool)).unwrap(),
                native,
            )
        });

        real.chain(boolean).collect()
    })
}
