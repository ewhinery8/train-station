//! Timing scope, ticket, and fenced kernel facts.

/// Which included interval the child fences with `std::time::Instant`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum TimingScope {
    ProcessCold = 1,
    ForwardCold = 2,
    ForwardWarm = 3,
    ForwardBackward = 4,
    BackwardOnly = 5,
    RetainedBackward = 6,
}

impl TimingScope {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::ProcessCold),
            2 => Some(Self::ForwardCold),
            3 => Some(Self::ForwardWarm),
            4 => Some(Self::ForwardBackward),
            5 => Some(Self::BackwardOnly),
            6 => Some(Self::RetainedBackward),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProcessCold => "process_cold",
            Self::ForwardCold => "forward_cold",
            Self::ForwardWarm => "forward_warm",
            Self::ForwardBackward => "forward_backward",
            Self::BackwardOnly => "backward_only",
            Self::RetainedBackward => "retained_backward",
        }
    }
}

/// Deliberate timing faults. Production tickets use [`TimingMutant::None`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum TimingMutant {
    None = 0,
    SkipWork = 1,
    ReuseReady = 2,
    OmitFence = 3,
    /// Plant materialization inside a scope that excludes prepare (forward_warm).
    MaterializeInsideTimer = 4,
}

/// Input sequence for a timed block. Both workers prepare all leaves first.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum TimingPattern {
    Repeated = 0,
    Transposed = 1,
    AlternatingShape = 2,
    AlternatingEqualShape = 3,
    PowVaried = 4,
    PowInteger = 5,
    PowRange = 6,
    PowSpecial = 7,
    FmodVaried = 8,
    FmodHuge = 9,
    FmodMixed8 = 10,
    FmodMixed128 = 11,
    FmodSubnormal = 12,
    FmodSpecial = 13,
    /// `gather` / `index_select`: an I64 index drawn uniformly from the selected axis extent.
    SelectIndex = 14,
    /// As `SelectIndex`, with the square rank-two source transposed.
    SelectIndexTransposed = 15,
    /// `masked_select` / `masked_fill`: a Bool mask that is true at 10 percent of positions.
    SelectMask10 = 16,
    /// A Bool mask that is true at 50 percent of positions.
    SelectMask50 = 17,
    /// A Bool mask that is true at 90 percent of positions.
    SelectMask90 = 18,
    /// A 50 percent mask over a transposed square rank-two source.
    SelectMask50Transposed = 19,
    /// Conv2d CHW logical input in physical HWC storage; repeated calls.
    ConvChannelsLast = 20,
    /// Repeated operands through one retained executable; capture is outside timing.
    Planned = 21,
    /// As `Planned`, with transposed rank-two operands.
    PlannedTransposed = 22,
}

impl TimingPattern {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Repeated),
            1 => Some(Self::Transposed),
            2 => Some(Self::AlternatingShape),
            3 => Some(Self::AlternatingEqualShape),
            4 => Some(Self::PowVaried),
            5 => Some(Self::PowInteger),
            6 => Some(Self::PowRange),
            7 => Some(Self::PowSpecial),
            8 => Some(Self::FmodVaried),
            9 => Some(Self::FmodHuge),
            10 => Some(Self::FmodMixed8),
            11 => Some(Self::FmodMixed128),
            12 => Some(Self::FmodSubnormal),
            13 => Some(Self::FmodSpecial),
            14 => Some(Self::SelectIndex),
            15 => Some(Self::SelectIndexTransposed),
            16 => Some(Self::SelectMask10),
            17 => Some(Self::SelectMask50),
            18 => Some(Self::SelectMask90),
            19 => Some(Self::SelectMask50Transposed),
            20 => Some(Self::ConvChannelsLast),
            21 => Some(Self::Planned),
            22 => Some(Self::PlannedTransposed),
            _ => None,
        }
    }

    #[inline]
    pub(crate) const fn is_planned(self) -> bool {
        matches!(self, Self::Planned | Self::PlannedTransposed)
    }
}

impl TimingMutant {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::None),
            1 => Some(Self::SkipWork),
            2 => Some(Self::ReuseReady),
            3 => Some(Self::OmitFence),
            4 => Some(Self::MaterializeInsideTimer),
            _ => None,
        }
    }
}

/// Shape and budget for one fenced block. Ranks of zero omit that operand.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TimingTicket {
    pub(super) scope: TimingScope,
    pub(super) mutant: TimingMutant,
    pub(super) warmup: u16,
    pub(super) iterations: u32,
    pub(super) workers: u32,
    /// Concurrent owner threads in one candidate process. `0` or `1` is serial.
    pub(super) owners: u32,
    pub(super) rank_a: u8,
    pub(super) rank_b: u8,
    pub(super) dims_a: [u32; 3],
    pub(super) dims_b: [u32; 3],
    /// Bit 0 tracks the left input; bit 1 tracks the right input.
    pub(super) tracking: u8,
    pub(super) pattern: TimingPattern,
}

impl TimingTicket {
    pub const fn new(scope: TimingScope, iterations: u32, workers: u32) -> Self {
        Self {
            scope,
            mutant: TimingMutant::None,
            warmup: 0,
            iterations: if iterations == 0 { 1 } else { iterations },
            workers,
            owners: 0,
            rank_a: 1,
            rank_b: 0,
            dims_a: [1, 1, 1],
            dims_b: [1, 1, 1],
            tracking: 3,
            pattern: TimingPattern::Repeated,
        }
    }

    #[inline]
    pub const fn with_warmup(mut self, warmup: u16) -> Self {
        self.warmup = warmup;
        self
    }

    #[inline]
    pub const fn with_mutant(mut self, mutant: TimingMutant) -> Self {
        self.mutant = mutant;
        self
    }

    #[inline]
    pub const fn with_owners(mut self, owners: u32) -> Self {
        self.owners = owners;
        self
    }

    pub const fn with_shape(mut self, left: (u8, [u32; 3]), right: (u8, [u32; 3])) -> Self {
        self.rank_a = left.0;
        self.dims_a = left.1;
        self.rank_b = right.0;
        self.dims_b = right.1;
        self
    }

    #[inline]
    pub const fn with_tracking(mut self, tracking: u8) -> Self {
        self.tracking = tracking;
        self
    }

    #[inline]
    pub const fn with_pattern(mut self, pattern: TimingPattern) -> Self {
        self.pattern = pattern;
        self
    }

    #[inline]
    pub const fn pattern(self) -> TimingPattern {
        self.pattern
    }

    #[inline]
    pub const fn tracks(self, index: usize) -> bool {
        index < u8::BITS as usize && self.tracking & (1 << index) != 0
    }

    #[inline]
    pub const fn tracking(self) -> u8 {
        self.tracking
    }

    #[inline]
    pub const fn scope(self) -> TimingScope {
        self.scope
    }

    #[inline]
    pub const fn mutant(self) -> TimingMutant {
        self.mutant
    }

    #[inline]
    pub const fn warmup(self) -> u16 {
        self.warmup
    }

    #[inline]
    pub const fn iterations(self) -> u32 {
        self.iterations
    }

    #[inline]
    pub const fn workers(self) -> u32 {
        self.workers
    }

    #[inline]
    pub const fn owners(self) -> u32 {
        self.owners
    }

    #[inline]
    pub const fn rank_a(self) -> u8 {
        self.rank_a
    }

    #[inline]
    pub const fn rank_b(self) -> u8 {
        self.rank_b
    }

    #[inline]
    pub const fn dims_a(self) -> [u32; 3] {
        self.dims_a
    }

    #[inline]
    pub const fn dims_b(self) -> [u32; 3] {
        self.dims_b
    }
}

#[cfg(test)]
mod tests;

/// Fenced kernel interval and path traffic from one child block.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TimedFacts {
    pub(super) kernel_ns: u64,
    pub(super) flops: u64,
    pub(super) logical_bytes: u64,
    pub(super) issued_bytes: u64,
    pub(super) cache_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) iterations: u32,
    /// Configured intra-op worker cap, not an observed executing team.
    pub(super) worker_budget: u32,
    /// Maximum selected admission; zero means unobserved or no selected path.
    pub(super) admitted_workers: u32,
    pub(super) isa: u8,
    pub(super) flags: u8,
}

impl TimedFacts {
    pub const fn new(kernel_ns: u64, traffic: (u64, u64, u64, u64)) -> Self {
        let (flops, logical_bytes, issued_bytes, cache_bytes) = traffic;
        Self {
            kernel_ns,
            flops,
            logical_bytes,
            issued_bytes,
            cache_bytes,
            output_bytes: 0,
            iterations: 1,
            worker_budget: 1,
            admitted_workers: 1,
            isa: 0,
            flags: 0,
        }
    }

    #[inline]
    pub const fn with_output(mut self, output_bytes: u64, iterations: u32) -> Self {
        self.output_bytes = output_bytes;
        self.iterations = iterations;
        self
    }

    #[inline]
    pub const fn with_grant(mut self, worker_budget: u32, admitted_workers: u32) -> Self {
        self.worker_budget = worker_budget;
        self.admitted_workers = admitted_workers;
        self
    }

    #[inline]
    pub const fn with_isa(mut self, isa: u8) -> Self {
        self.isa = isa;
        self
    }

    #[inline]
    pub const fn with_flags(mut self, flags: u8) -> Self {
        self.flags = flags;
        self
    }

    #[inline]
    pub const fn kernel_ns(self) -> u64 {
        self.kernel_ns
    }

    #[inline]
    pub const fn flops(self) -> u64 {
        self.flops
    }

    #[inline]
    pub const fn logical_bytes(self) -> u64 {
        self.logical_bytes
    }

    #[inline]
    pub const fn issued_bytes(self) -> u64 {
        self.issued_bytes
    }

    #[inline]
    pub const fn cache_bytes(self) -> u64 {
        self.cache_bytes
    }

    #[inline]
    pub const fn output_bytes(self) -> u64 {
        self.output_bytes
    }

    #[inline]
    pub const fn iterations(self) -> u32 {
        self.iterations
    }

    #[inline]
    /// Configured cap shared by candidate and reference; not observed usage.
    pub const fn worker_budget(self) -> u32 {
        self.worker_budget
    }

    #[inline]
    pub const fn admitted_workers(self) -> u32 {
        self.admitted_workers
    }

    #[inline]
    pub const fn isa(self) -> u8 {
        self.isa
    }

    #[inline]
    pub const fn bandwidth_known(self) -> bool {
        self.flags & 1 != 0
    }

    #[inline]
    pub const fn peak_known(self) -> bool {
        self.flags & 2 != 0
    }

    #[inline]
    pub const fn fence_observed(self) -> bool {
        self.flags & 4 != 0
    }

    #[inline]
    pub const fn work_skipped(self) -> bool {
        self.flags & 8 != 0
    }

    #[inline]
    pub const fn reused_ready(self) -> bool {
        self.flags & 16 != 0
    }

    #[inline]
    pub const fn debug_build(self) -> bool {
        self.flags & 32 != 0
    }

    /// True when the MaterializeInsideTimer mutant planted prepare inside the fence.
    #[inline]
    pub const fn materialized_inside(self) -> bool {
        self.flags & 64 != 0
    }
}
