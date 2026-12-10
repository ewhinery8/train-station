//! Compile-time report and per-invocation explanation of compiled application.
use crate::kernel::{KernelConfiguration, SelectionKind};
use crate::plan::compile::work::Work;
use crate::plan::generator::GeneratorIdentity;
use crate::{ErrorKind, PackingChoice};

/// How a variant is selected.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum VariantKind {
    /// Fixed input layouts.
    Exact,
    /// Guarded runtime extents.
    Shape,
}

/// What produced a variant.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Producer {
    /// The default generator: interpreted tiles over the existing tile bodies.
    InterpretedTiles,
    /// A registered fusion lowering (exact variants only).
    Lowering,
    /// The private physical-layout schedule (exact variants only).
    PhysicalLayout,
    /// Strict producer reduction or matmul epilogue.
    Structured,
    /// A registered generator.
    Generator(GeneratorIdentity),
}

/// Why a candidate was skipped or no variant was kept for a specialization or class.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum DeclineReason {
    /// The definition has no canonical identity, so it only expands.
    Opaque,
    /// The policy disabled specialization.
    Disabled,
    /// The definition is outside the supported structure (chain, dtype, device, rank).
    Ineligible,
    /// The bounded shape program disagreed with ordinary inference on a probe.
    ShapeProgram,
    /// No candidate schedule was cheaper than the source operations.
    Unprofitable,
    /// Fusion, dispatch mode or numerics forbid compiled schedules on this runtime.
    Target,
    /// A registered generator declined before any effect.
    Generator {
        /// Generator that declined the request.
        identity: GeneratorIdentity,
        /// Generator-supplied decline description.
        reason: &'static str,
    },
    /// A registered generator failed or returned an executable that violates the request.
    GeneratorFailed {
        /// Generator whose request failed validation or construction.
        identity: GeneratorIdentity,
        /// Classification of the failure.
        kind: ErrorKind,
    },
    /// Only the priority-ordered prefix of registered lowerings was eligible for visits.
    LoweringLimit {
        /// Lowerings registered in the catalog.
        registered: usize,
        /// Maximum prefix eligible for this request.
        limit: usize,
    },
    /// The variant count limit was reached.
    Variants,
    /// The retained byte limit was reached.
    Bytes,
}

/// One declined variant request, retained within the configured bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Declined {
    kind: VariantKind,
    workers: u32,
    reason: DeclineReason,
}

impl Declined {
    #[inline]
    pub(crate) const fn new(kind: VariantKind, workers: u32, reason: DeclineReason) -> Self {
        Self {
            kind,
            workers,
            reason,
        }
    }

    #[inline]
    /// Exact-layout or guarded-shape request that was declined.
    pub const fn kind(&self) -> VariantKind {
        self.kind
    }

    #[inline]
    /// Worker count requested for the declined variant.
    pub const fn workers(&self) -> u32 {
        self.workers
    }

    #[inline]
    /// Recorded reason no variant was retained for this request.
    pub const fn reason(&self) -> DeclineReason {
        self.reason
    }
}

/// One resident variant, in selection order.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct VariantReport {
    pub(crate) kind: VariantKind,
    pub(crate) producer: Producer,
    pub(crate) floor: usize,
    pub(crate) workers: u32,
    pub(crate) bytes: usize,
}

impl VariantReport {
    #[inline]
    /// Whether the retained variant accepts exact layouts or guarded shapes.
    pub const fn kind(&self) -> VariantKind {
        self.kind
    }

    #[inline]
    /// Implementation path that constructed this variant.
    pub const fn producer(&self) -> Producer {
        self.producer
    }

    /// Smallest output element count a shape class admits; zero for an exact variant.
    #[inline]
    pub const fn floor(&self) -> usize {
        self.floor
    }

    /// Worker count the variant was sized for.
    #[inline]
    pub const fn workers(&self) -> u32 {
        self.workers
    }

    /// Retained bytes charged to this variant (shared definition excluded).
    #[inline]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Retained variants and bounded decline records of one compiled definition.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct CompileReport {
    pub(crate) variants: Box<[VariantReport]>,
    pub(crate) declined: Box<[Declined]>,
    pub(crate) omitted: usize,
    pub(crate) bytes: usize,
}

impl CompileReport {
    #[inline]
    /// Retained variants in invocation selection order.
    pub fn variants(&self) -> &[VariantReport] {
        &self.variants
    }

    #[inline]
    /// Retained decline records, bounded by compilation limits.
    pub fn declined(&self) -> &[Declined] {
        &self.declined
    }

    /// Decline records dropped beyond the configured retention bound.
    #[inline]
    pub const fn omitted_declines(&self) -> usize {
        self.omitted
    }

    /// Total retained bytes of the compiled artifact, the figure the byte limit bounds.
    /// A lower bound when an operation owns memory the catalog cannot size.
    #[inline]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Why a valid invocation did not run a compiled variant.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum MissReason {
    /// The artifact holds no variant.
    NoVariant,
    /// Runtime extents do not broadcast, or intermediates differ from the output.
    ShapeRelation,
    /// The output has no elements.
    Empty,
    /// Fewer output elements than the class minimum.
    BelowMinimum,
    /// More operands need gathering than the variant reserves, or it admits only packed.
    Gathered,
    /// An exact variant's layout, signed strides or offset differ.
    Layout,
    /// No device schedule admits the extent with supported resources.
    Schedule,
    /// Hardware epoch or worker limit changed since compilation.
    Stale,
}

/// The execution an invocation selects.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Choice {
    /// Variant index in [`CompileReport::variants`].
    Variant(usize),
    /// The entire original definition through ordinary application.
    Fallback,
    /// Tracked inputs: the original recording rules, never detached.
    TrackedExpansion,
    /// A demand-bound compositional derivative schedule. Forward configuration
    /// fields describe its private artifact; there is no index into this root's report.
    Training,
}

/// Operand layouts and preparation of the chosen variant.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Operands {
    /// No variant runs.
    None,
    /// Every operand is contiguous; tiled operands also have the output's shape.
    Packed,
    /// This many operands reserve tile gather buffers; aligned unit-stride windows
    /// may read directly.
    Gathered(usize),
    /// Nonpacked operands read through their live strides, without tile staging.
    StridedDirect(usize),
    /// External operands represented by whole-buffer packs, possibly already resident.
    Prepared(usize),
    /// Nonpacked operands whose internal movement the generated provider does not declare.
    ProviderDefined(usize),
}

/// Inspection of one invocation, without executing it.
///
/// # Stability
/// The inspection fields exposed by this type's accessors are preview in 0.4
/// and may change as step-level planning evolves. [`crate::Executable::explain`]
/// remains supported as the entry point for inspecting a compiled invocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Explanation {
    pub(crate) choice: Choice,
    pub(crate) miss: Option<MissReason>,
    pub(crate) workers: u32,
    pub(crate) tile_elements: u16,
    pub(crate) packing: PackingChoice,
    pub(crate) operands: Operands,
    pub(in crate::plan) configuration: Option<KernelConfiguration>,
    pub(in crate::plan) ordinal: Option<u8>,
    pub(in crate::plan) work: Work,
    pub(crate) selection: SelectionKind,
    pub(crate) break_even: Option<u64>,
}

impl Explanation {
    #[inline]
    /// Variant, source fallback or training path selected for this invocation.
    pub const fn choice(&self) -> Choice {
        self.choice
    }

    /// For a fallback, the miss of the last variant considered (the most general one).
    #[inline]
    pub const fn miss(&self) -> Option<MissReason> {
        self.miss
    }

    /// Preferred workers of the chosen variant; zero without one.
    #[inline]
    pub const fn workers(&self) -> u32 {
        self.workers
    }

    /// Tile elements of the chosen interpreted schedule; zero otherwise.
    #[inline]
    pub const fn tile_elements(&self) -> u16 {
        self.tile_elements
    }

    #[inline]
    /// Operand packing choice of the preferred interpreted schedule.
    pub const fn packing(&self) -> PackingChoice {
        self.packing
    }

    #[inline]
    /// Operand layouts and preparation required by the selected path.
    pub const fn operands(&self) -> Operands {
        self.operands
    }

    /// Source logical traffic, preserving repeated operand edges. Matmul counts one
    /// read of each matrix per batch and one output write. For unknown operations
    /// this is an input/output storage-stream proxy; see [`Self::logical_bytes_estimate`].
    #[inline]
    pub const fn logical_bytes(&self) -> u64 {
        self.work.logical
    }

    /// Source logical traffic when core owns the operation model. Unknown source
    /// semantics retain only the storage-stream proxy in [`Self::logical_bytes`].
    #[inline]
    pub const fn logical_bytes_estimate(&self) -> Option<u64> {
        if self.work.logical_known {
            Some(self.work.logical)
        } else {
            None
        }
    }

    /// Estimated issued bytes after fusion, including gather source reads and staging
    /// writes. This is an upper bound when aligned tile windows bypass gathering.
    /// Zero when provider traffic is unknown; use [`Self::issued_bytes_estimate`]
    /// to distinguish unknown work from an empty invocation.
    #[inline]
    pub const fn issued_bytes(&self) -> u64 {
        match self.work.issued {
            Some(bytes) => bytes,
            None => 0,
        }
    }

    /// Source scalar arithmetic (a multiply and add count as two), summed over every
    /// node. `None` when a source operation has no core-owned arithmetic model.
    #[inline]
    pub const fn operations(&self) -> Option<u64> {
        self.work.operations
    }

    /// Selected entry configuration. A physical region uses several node schedules;
    /// this identifies its terminal schedule, with aggregate work facts.
    #[inline]
    pub const fn configuration(&self) -> Option<KernelConfiguration> {
        self.configuration
    }

    /// Selected device-entry schedule ordinal; zero for other variants.
    #[inline]
    pub const fn schedule_ordinal(&self) -> Option<u8> {
        self.ordinal
    }

    /// Issued traffic when established by the schedule; physical plans include cold
    /// preparation. No memory hierarchy rate is implied. Generated providers without
    /// exact traffic facts return `None`.
    #[inline]
    pub const fn issued_bytes_estimate(&self) -> Option<u64> {
        self.work.issued
    }

    /// Planned scratch payload bound, including the selected tile gather frame.
    /// `None` when provider workspace or invocation pack retention is unknown.
    #[inline]
    pub const fn scratch_bytes(&self) -> Option<u64> {
        self.work.scratch
    }

    /// Numeric body calls (tile pairs count once), including cold physical pack jobs.
    /// Generated entries do not declare their internal launch count.
    #[inline]
    pub const fn launches(&self) -> Option<u64> {
        self.work.launches
    }

    /// Numeric calls when retainable input packs are resident; internal pack jobs
    /// still run. Equal to [`Self::launches`] for schedules without retained packs.
    #[inline]
    pub const fn resident_launches(&self) -> Option<u64> {
        self.work.resident_launches
    }

    /// Preparation read/write traffic with no retained input packs resident.
    /// Included in physical issued bytes, separate from source logical traffic.
    #[inline]
    pub const fn cold_preparation_bytes(&self) -> Option<u64> {
        self.work.cold_preparation
    }

    /// Preparation traffic if all retainable input packs are resident. Internal
    /// packs are still prepared per invocation. This is a scenario, not a cache probe.
    #[inline]
    pub const fn resident_preparation_bytes(&self) -> Option<u64> {
        self.work.resident_preparation
    }

    /// Core-scheduled transfer bytes; `None` for opaque generated entries.
    #[inline]
    pub const fn transfer_bytes(&self) -> Option<u64> {
        self.work.transfers
    }

    /// Additional gather source reads and staging writes. Body rereads are already
    /// part of issued traffic. Aligned unit-stride windows may bypass these bytes.
    #[inline]
    pub const fn staging_bytes(&self) -> u64 {
        self.work.staging
    }

    /// Addresses, actual team grants, pack residency or provider decisions can still
    /// change the realized schedule (including vector-width and gather bypass).
    #[inline]
    pub const fn binding_pending(&self) -> bool {
        self.work.binding_pending
    }

    /// How the choice was made: analytically, from a measured record, from a stale or
    /// inconclusive one, or with tuning disabled. Inspection never starts a session
    /// or counts a hit.
    #[inline]
    pub const fn selection(&self) -> SelectionKind {
        self.selection
    }

    /// Estimated invocations after which the measured choice repays its tuning cost:
    /// `ceil(extra / saving)`, present only when the matched saving exceeds the
    /// recorded uncertainty. An estimate, not a promise.
    #[inline]
    pub const fn break_even(&self) -> Option<u64> {
        self.break_even
    }
}
