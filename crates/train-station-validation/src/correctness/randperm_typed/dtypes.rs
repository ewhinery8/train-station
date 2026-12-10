//! I32 index cells beside the frozen I64 shuffle. Native outcomes are source-backed
//! contracts from ATen v2.14.0 TensorFactories.cpp, checked by the live reference run.

use std::sync::OnceLock;

use train_station::{GeneratorState, Tensor, TensorOptions};

use crate::ValidationError;
use crate::contract::{ConstructionWords, RangeKind};
use crate::correctness::arange_typed::NativeOutcome;
use crate::correctness::randperm_typed::RandpermScenario;

pub(crate) const DTYPES: &[&str] = &["i32", "i64"];

pub(crate) fn candidate(
    words: ConstructionWords,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, ValidationError> {
    if !inputs.is_empty() {
        return Err(ValidationError::setup("construction takes no inputs"));
    }

    let ConstructionWords([count, seed, counter, 0, 0, code]) = words else {
        return Err(ValidationError::setup(
            "typed randperm has unused range words",
        ));
    };
    let kind = crate::correctness::randint_typed::dtypes::decode(code)?;
    if !super::index_kind(kind) {
        return Err(ValidationError::setup("randperm output dtype"));
    }

    let count = usize::try_from(count).map_err(|_| ValidationError::setup("randperm count"))?;
    let tensor = Tensor::randperm_with(
        count,
        GeneratorState::new(seed).with_counter(counter),
        TensorOptions::new(kind.dtype()),
    )
    .map_err(crate::contract::operation_error)?;

    if tensor.dtype() != kind.dtype() {
        return Err(ValidationError::setup("randperm returned the wrong dtype"));
    }

    Ok(vec![tensor])
}

pub(super) fn shipped() -> &'static [(RandpermScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(RandpermScenario, NativeOutcome)>> = OnceLock::new();
    SET.get_or_init(|| {
        use NativeOutcome::{Agrees, OtherValues, SameDistribution};
        [
            ((23, 7), 0, Agrees),
            ((23, u64::MAX), 1, Agrees),
            ((23, 7), 17, SameDistribution),
            ((23, 7), 257, SameDistribution),
            ((23, 7), 65_537, SameDistribution),
            ((23, u64::MAX - 16), 17, SameDistribution),
            ((23, u64::MAX), 17, OtherValues),
            ((23, 7), i32::MAX as u64 + 2, Agrees),
        ]
        .into_iter()
        .map(|(key, count, native)| {
            (
                RandpermScenario::with_dtype(key, count, RangeKind::I32).unwrap(),
                native,
            )
        })
        .collect()
    })
}

/// One short permutation for each extra dtype ATen `randperm` answers.
pub(super) fn answered_shipped() -> &'static [(RandpermScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(RandpermScenario, NativeOutcome)>> = OnceLock::new();
    SET.get_or_init(|| {
        [
            RangeKind::I8,
            RangeKind::U8,
            RangeKind::I16,
            RangeKind::F32,
            RangeKind::F64,
            RangeKind::F16,
            RangeKind::Bf16,
        ]
        .into_iter()
        .map(|kind| {
            (
                RandpermScenario::with_dtype((23, 7), 4, kind).unwrap(),
                NativeOutcome::SameDistribution,
            )
        })
        .collect()
    })
}
