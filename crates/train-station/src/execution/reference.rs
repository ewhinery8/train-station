//! The bytes a trial must reproduce, the runs that keep them and the timing a run returns.

use std::slice;

use crate::consist::Consist;
use crate::execution::publish::HeldBlock;
use crate::execution::value::{StorageState, Value};
use crate::tensor::Tensor;

/// Output bytes a candidate must reproduce, as raw spans of live data.
///
/// The spans are valid only while the data they point into is alive and unmodified:
/// the published production outputs of the current call, or a [`Retained`] run.
pub(crate) struct Reference {
    spans: Vec<(*const u8, usize)>,
}

impl Reference {
    pub(super) const fn from_spans(spans: Vec<(*const u8, usize)>) -> Self {
        Self { spans }
    }

    pub(crate) fn matches(&self, other: &[(*const u8, usize)]) -> bool {
        self.spans.len() == other.len()
            && self.spans.iter().zip(other).all(|(expected, actual)| {
                expected.1 == actual.1
                        // SAFETY: both spans address `bytes` initialized bytes of live
                        // outputs, per the contract on `Reference` and the checks
                        // that built `actual` from a completed trial run.
                        && unsafe {
                            slice::from_raw_parts(expected.0, expected.1)
                                == slice::from_raw_parts(actual.0, actual.1)
                        }
            })
    }
}

/// How a trial run's outputs are treated.
#[derive(Clone, Copy)]
pub(crate) enum Compare<'r> {
    /// Time only.
    Skip,
    /// Compare bitwise with the reference after the timed span.
    Against(&'r Reference),
    /// Keep the outputs as the reference of later runs.
    Keep,
}

/// What a kept run holds alive.
// Inline two-output metadata avoids a heap allocation on every retained trial.
#[allow(clippy::large_enum_variant)]
enum Keep {
    Blocks(Consist<Option<HeldBlock>>),
    Outputs(Vec<Tensor>),
}

/// A completed trial run's outputs, kept to serve as a reference.
pub(crate) struct Retained {
    keep: Keep,
    layout: Vec<(usize, usize)>,
}

impl Retained {
    pub(super) fn of_blocks(
        blocks: Consist<Option<HeldBlock>>,
        layout: Vec<(usize, usize)>,
    ) -> Self {
        Self {
            keep: Keep::Blocks(blocks),
            layout,
        }
    }

    /// Keeps the realized outputs of a variant run. `None` when any is not published.
    pub(crate) fn of_outputs(outputs: Vec<Tensor>) -> Option<Self> {
        tensor_spans(&outputs)?;
        Some(Self {
            keep: Keep::Outputs(outputs),
            layout: Vec::new(),
        })
    }

    pub(crate) fn reference(&self) -> Reference {
        Reference::from_spans(match &self.keep {
            Keep::Blocks(blocks) => block_spans(blocks, &self.layout),
            Keep::Outputs(outputs) => tensor_spans(outputs).unwrap_or_default(),
        })
    }
}

/// Spans of private output blocks at their layout offsets.
pub(super) fn block_spans(
    blocks: &Consist<Option<HeldBlock>>,
    layout: &[(usize, usize)],
) -> Vec<(*const u8, usize)> {
    blocks
        .as_ref()
        .iter()
        .zip(layout)
        .filter_map(|(block, (offset, bytes))| {
            block
                .as_ref()
                .map(|held| (held.as_ptr().wrapping_add(*offset), *bytes))
        })
        .collect()
}

/// The initialized bytes of one realized value, or `None` when it is not published.
pub(crate) fn value_span(value: &Value) -> Option<(*const u8, usize)> {
    let storage = value.storage.borrow();
    let StorageState::InTheClear(body) = &*storage else {
        return None;
    };

    let width = value.runtime().dtype(value.dtype())?.width();
    let layout = value.layout();

    Some((
        body.bytes().0.wrapping_add(layout.byte_offset()),
        layout.numel() * width,
    ))
}

/// Spans of realized tensors, or `None` when any is not published.
pub(crate) fn tensor_spans(outputs: &[Tensor]) -> Option<Vec<(*const u8, usize)>> {
    outputs
        .iter()
        .map(|output| value_span(output.value()))
        .collect()
}

/// One timed trial run.
pub(crate) struct TrialRun {
    pub(crate) nanos: u64,
    pub(crate) validation_nanos: u64,
    pub(crate) matches: bool,
    pub(crate) kept: Option<Retained>,
}

/// A reference for one step and what making it cost.
pub(crate) struct Referent {
    reference: Reference,
    nanos: u64,
    _kept: Option<Retained>,
}

impl Referent {
    /// The published outputs of the production call: free to make.
    pub(super) const fn published(reference: Reference) -> Self {
        Self {
            reference,
            nanos: 0,
            _kept: None,
        }
    }

    /// A reference run made for this step; `nanos` is what it cost.
    pub(crate) fn made(kept: Retained, nanos: u64) -> Self {
        Self {
            reference: kept.reference(),
            nanos,
            _kept: Some(kept),
        }
    }

    #[inline]
    pub(crate) const fn reference(&self) -> &Reference {
        &self.reference
    }

    #[inline]
    pub(crate) const fn nanos(&self) -> u64 {
        self.nanos
    }
}
