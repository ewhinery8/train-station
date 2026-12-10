//! Owner-local reuse of analytical eager selections; tuning remains independent.
//!
//! Exact layouts are required: provider eligibility and recorded work costs are
//! not established by a span class or size bucket. Entries own only metadata and
//! catalog indexes, never values, operand addresses, grants or tuning records.

use std::any::Any;
use std::cell::RefCell;
use std::ptr;

use crate::dtype::CatalogToken;
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, CostEstimate, FallbackReason, KernelConfiguration, KernelSignature,
    Proposal, SelectedSchedule, select_kernel,
};
use crate::operation::{CatalogOpId, Numerics, OperationKey, TensorSpec};
use crate::runtime::{Catalog, CpuFeatures, HardwareSnapshot};

const ENTRY_LIMIT: usize = 64;
const SPEC_LIMIT: usize = 8;
const RANK_LIMIT: usize = 8;
const ATTRIBUTE_LIMIT: usize = 256;

/// Bounded selection metadata owned by one Runtime, shared only by its clones.
/// Forks and new owners start empty. The table is allocated on first admission.
/// At most 64 entries retain eight inline-rank specs and 256 attribute bytes each;
/// higher ranks, arities and attribute keys use ordinary selection.
#[derive(Debug)]
pub(crate) struct SelectionMemo {
    state: RefCell<State>,
    #[cfg(any(test, feature = "validation"))]
    disabled: std::cell::Cell<bool>,
}

impl SelectionMemo {
    pub(crate) const fn new() -> Self {
        Self {
            state: RefCell::new(State {
                context: None,
                slots: Vec::new(),
            }),
            #[cfg(any(test, feature = "validation"))]
            disabled: std::cell::Cell::new(false),
        }
    }

    /// Hits retain the exact analytical choice. Dispatch still binds it against
    /// the actual grant and resolves tuning after this call, on hits and misses.
    #[allow(clippy::too_many_arguments)] // Same selection inputs as select_kernel, plus this owner.
    pub(crate) fn select<'a>(
        &self,
        catalog: &'a Catalog,
        invocation: (CatalogOpId, &dyn Any),
        query: ConfigurationQuery<'_>,
    ) -> Result<SelectedSchedule<'a>, TensorError> {
        #[cfg(any(test, feature = "validation"))]
        if self.disabled.get() {
            return select_kernel(catalog, invocation, query);
        }

        // Explicit force/replay and proposal enumeration keep their own rules.
        if !catalog.dispatch_mode().is_automatic() || query.proposal() != Proposal::SEED {
            return select_kernel(catalog, invocation, query);
        }

        let signature = query.signature();
        if signature
            .inputs
            .len()
            .saturating_add(signature.outputs.len())
            > SPEC_LIMIT
            || signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .any(|spec| spec.rank() > RANK_LIMIT)
        {
            return select_kernel(catalog, invocation, query);
        }

        // Extension callbacks always run without a cache borrow, including key().
        let descriptor = catalog
            .operation(invocation.0)
            .expect("validated operation id");
        let Some(attributes) = descriptor.key(invocation.1)? else {
            return select_kernel(catalog, invocation, query);
        };
        if attributes.as_bytes().len() > ATTRIBUTE_LIMIT {
            return select_kernel(catalog, invocation, query);
        }
        let slot = slot_for((invocation.0, &attributes), signature);

        {
            let mut state = self.state.borrow_mut();
            state.bind(catalog, query);
            if let Some(entry) = state.slots.get(slot).and_then(Option::as_ref)
                && entry.matches((invocation.0, &attributes), signature)
            {
                return Ok(entry.selection.bind(catalog));
            }
        }

        let selected = select_kernel(catalog, invocation, query)?;
        let entry = Entry {
            operation: invocation.0,
            attributes,
            numerics: signature.numerics,
            inputs: own_specs(signature.inputs),
            outputs: own_specs(signature.outputs),
            selection: RecordedSelection::from(selected),
        };

        let mut state = self.state.borrow_mut();
        // A reentrant provider can have populated the memo under another context.
        state.bind(catalog, query);
        if state.slots.is_empty() {
            state.slots.resize_with(ENTRY_LIMIT, || None);
        }
        state.slots[slot] = Some(entry);
        Ok(selected)
    }

    #[cfg(any(test, feature = "validation"))]
    pub(crate) fn without<T>(&self, body: impl FnOnce() -> T) -> T {
        struct Restore<'a>(&'a std::cell::Cell<bool>, bool);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }

        let _restore = Restore(&self.disabled, self.disabled.replace(true));
        body()
    }
}

impl Default for SelectionMemo {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
struct State {
    context: Option<Context>,
    slots: Vec<Option<Entry>>,
}

impl State {
    fn bind(&mut self, catalog: &Catalog, query: ConfigurationQuery<'_>) {
        if self.context.as_ref().is_some_and(|context| {
            context.catalog == catalog.token()
                && context.features == catalog.cpu_features()
                && context.workers == query.worker_limit()
                && match (context.hardware.as_ref(), query.hardware()) {
                    (None, None) => true,
                    (Some(cached), Some(current)) => ptr::eq(cached.profile(), current.profile()),
                    _ => false,
                }
        }) {
            return;
        }

        self.slots.clear();
        self.context = Some(Context {
            catalog: catalog.token(),
            features: catalog.cpu_features(),
            workers: query.worker_limit(),
            // Retaining the immutable snapshot makes profile address equality
            // an exact lifetime/epoch guard, without an Arc RMW on a warm hit.
            hardware: query.hardware().cloned(),
        });
    }
}

#[derive(Debug)]
struct Context {
    catalog: CatalogToken,
    features: CpuFeatures,
    workers: u32,
    hardware: Option<HardwareSnapshot>,
}

#[derive(Debug)]
struct Entry {
    operation: CatalogOpId,
    attributes: OperationKey,
    numerics: Numerics,
    inputs: Box<[TensorSpec]>,
    outputs: Box<[TensorSpec]>,
    selection: RecordedSelection,
}

impl Entry {
    fn matches(
        &self,
        invocation: (CatalogOpId, &OperationKey),
        signature: KernelSignature<'_>,
    ) -> bool {
        self.operation == invocation.0
            && &self.attributes == invocation.1
            && self.numerics == signature.numerics
            && same_specs(&self.inputs, signature.inputs)
            && same_specs(&self.outputs, signature.outputs)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct RecordedSelection {
    kernel_index: u32,
    configuration: KernelConfiguration,
    cost: CostEstimate,
    fallback: FallbackReason,
}

impl RecordedSelection {
    #[inline]
    fn bind(self, catalog: &Catalog) -> SelectedSchedule<'_> {
        SelectedSchedule {
            kernel: &catalog.kernels()[self.kernel_index as usize],
            kernel_index: self.kernel_index,
            configuration: self.configuration,
            cost: self.cost,
            fallback: self.fallback,
        }
    }
}

impl From<SelectedSchedule<'_>> for RecordedSelection {
    fn from(selected: SelectedSchedule<'_>) -> Self {
        Self {
            kernel_index: selected.kernel_index,
            configuration: selected.configuration,
            cost: selected.cost,
            fallback: selected.fallback,
        }
    }
}

fn slot_for(invocation: (CatalogOpId, &OperationKey), signature: KernelSignature<'_>) -> usize {
    let mut spread = Spread::new(invocation.0.index(), signature.numerics);

    let (words, rest) = invocation.1.as_bytes().as_chunks::<8>();
    for word in words {
        spread.pair(u64::from_le_bytes(*word), 8);
    }
    if !rest.is_empty() {
        // Fewer than eight trailing bytes spread as one word, tagged with their count.
        let tail = rest
            .iter()
            .fold(0, |word, &byte| word << 8 | u64::from(byte));
        spread.pair(tail, rest.len() as u64);
    }

    for specs in [signature.inputs, signature.outputs] {
        for spec in specs {
            let layout = spec.layout;
            spread.pair(
                text_mark(spec.dtype.name),
                text_mark(spec.device.name) ^ spec.device.context_instance.rotate_left(32),
            );
            spread.pair(layout.byte_offset() as u64, layout.element_stride() as u64);
            for (&extent, &stride) in layout.shape().iter().zip(layout.byte_strides()) {
                spread.pair(extent as u64, stride as u64);
            }
        }
        spread.pair(specs.len() as u64, 0);
    }

    spread.slot()
}

/// Two independent multiply lanes over word pairs. It only spreads signatures across
/// slots: a hit still compares the whole entry, so a collision costs one ordinary
/// selection and never a wrong one.
struct Spread {
    left: u64,
    right: u64,
}

impl Spread {
    const LEFT: u64 = 0x9E37_79B9_7F4A_7C15;
    const RIGHT: u64 = 0xC2B2_AE3D_27D4_EB4F;

    #[inline]
    fn new(operation: u32, numerics: Numerics) -> Self {
        Self {
            left: u64::from(operation),
            right: u64::from(numerics.bits()),
        }
    }

    #[inline]
    fn pair(&mut self, left: u64, right: u64) {
        self.left = (self.left ^ left).wrapping_mul(Self::LEFT);
        self.right = (self.right ^ right).wrapping_mul(Self::RIGHT);
    }

    /// The upper product bits carry every input bit; the low bits do not.
    #[inline]
    fn slot(self) -> usize {
        let mixed = (self.left ^ self.right.rotate_left(32)).wrapping_mul(Self::LEFT);
        (mixed >> 32) as usize % ENTRY_LIMIT
    }
}

/// Length and end bytes of a registered name: enough to separate dtypes and devices
/// across slots without walking the text.
#[inline]
fn text_mark(text: &str) -> u64 {
    let ends = match text.as_bytes() {
        [first, .., last] => u64::from(*first) << 8 | u64::from(*last),
        [only] => u64::from(*only),
        [] => 0,
    };

    ends << 16 | text.len() as u64
}

fn own_specs(specs: &[TensorSpec<&crate::layout::Layout>]) -> Box<[TensorSpec]> {
    specs
        .iter()
        .map(|spec| TensorSpec::new(spec.dtype, spec.layout.clone(), spec.device))
        .collect()
}

fn same_specs(owned: &[TensorSpec], borrowed: &[TensorSpec<&crate::layout::Layout>]) -> bool {
    owned.len() == borrowed.len()
        && owned.iter().zip(borrowed).all(|(left, right)| {
            left.dtype.same_as(right.dtype)
                && left.device.same_as(right.device)
                && left.layout.same_as(right.layout)
        })
}

// Layout ranks up to eight own no axis allocations. This bounds retained key
// and entry storage, excluding allocator bookkeeping and the shared snapshot.
const _: () = assert!(
    std::mem::size_of::<State>()
        + ENTRY_LIMIT
            * (std::mem::size_of::<Option<Entry>>()
                + SPEC_LIMIT * std::mem::size_of::<TensorSpec>()
                + ATTRIBUTE_LIMIT)
        <= 256 * 1024
);

#[cfg(test)]
mod tests;
