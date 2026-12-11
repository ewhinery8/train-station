//! Construction, fusion rebinding and accessors of a complete kernel schedule.
use super::{
    CONFIG_VERSION, ConfigurationIdentity, ConfigurationParts, IsaLane, KernelConfiguration,
    PackingChoice, ResourceRequirements, TailStrategy, Traversal, WorkFacts,
};
use crate::error::TensorError;
use crate::kernel::matmul_blocking::PartitionMode;

impl KernelConfiguration {
    pub(crate) fn fusion_body(self, bound: Self) -> Self {
        Self {
            isa: self.isa,
            work: self.work,
            ..bound
        }
    }

    pub(crate) fn fusion_tile(self, elements: u16, (nodes, slots): (usize, usize)) -> Self {
        Self {
            identity: ConfigurationIdentity::new(
                match (elements, self.workers()) {
                    (512, 1) => "fusion512-serial",
                    (512, 2) => "fusion512-team2",
                    (512, _) => "fusion512-team4",
                    (_, 1) => "fusion1024-serial",
                    (_, 2) => "fusion1024-team2",
                    _ => "fusion1024-team4",
                },
                "1.0.0",
            ),
            resources: ResourceRequirements {
                scratch_bytes: u64::from(elements) * 4 * slots as u64 * u64::from(self.workers()),
                ..self.resources
            },
            work: WorkFacts {
                cache_bytes: self
                    .work
                    .cache_bytes
                    .saturating_add(u64::from(elements) * 4 * slots as u64),
                ..self.work
            },
            tile_m: nodes as u16,
            tile_n: elements,
            ..self
        }
    }

    /// Reserves per-worker tile buffers beyond the interpreter's own scratch.
    /// Cost facts are unchanged: unused buffers add no traffic.
    pub(crate) fn reserve_tile_buffers(self, slots: usize) -> Self {
        let extra = u64::from(self.tile_n) * 4 * slots as u64 * u64::from(self.workers());
        Self {
            resources: ResourceRequirements {
                scratch_bytes: self.resources.scratch_bytes + extra,
                ..self.resources
            },
            ..self
        }
    }

    /// One-worker opaque serial schedule, used when a kernel enumerates no configurations.
    pub const OPAQUE: Self = Self {
        identity: ConfigurationIdentity {
            name: "opaque-serial",
            version: CONFIG_VERSION,
        },
        resources: ResourceRequirements {
            workers: 1,
            scratch_bytes: 0,
            barrier: false,
        },
        isa: IsaLane::Scalar,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: Traversal::StridedDirect,
        replay: false,
        tile_m: 0,
        tile_n: 0,
        tile_k: 0,
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        work: WorkFacts::NONE,
        force_only: false,
    };

    /// Builds a checked schedule for an external provider. Hardware rates cannot be claimed
    /// known.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if the identity is empty, no worker is
    /// required, the tail strategy is not implemented for the ISA, the work facts claim known
    /// hardware rates, or the lane or dtype facts are inconsistent with the ISA.
    pub fn try_new(parts: ConfigurationParts) -> Result<Self, TensorError> {
        if parts.identity.name.is_empty() || parts.identity.version.is_empty() {
            return Err(TensorError::catalog("configuration identity is empty"));
        }
        if parts.resources.workers == 0 {
            return Err(TensorError::catalog("configuration requires a worker"));
        }
        if !tail_allowed(parts.isa, parts.tail) {
            return Err(TensorError::catalog(
                "tail strategy is not implemented for this isa",
            ));
        }
        if parts.work.peak_known || parts.work.bandwidth_known {
            return Err(TensorError::catalog("hardware rates are unknown"));
        }

        let lanes = parts.isa.lanes(usize::from(parts.work.dtype_bytes));
        if usize::from(parts.work.lane_width) != lanes {
            return Err(TensorError::catalog("lane width does not match the isa"));
        }
        if parts.work.useful_lanes == 0 || parts.work.useful_lanes > parts.work.lane_width {
            return Err(TensorError::catalog("useful lanes exceed the isa width"));
        }
        if (parts.work.flops > 0 || parts.work.issued_bytes > 0) && parts.work.dtype_bytes == 0 {
            return Err(TensorError::catalog("work facts require a dtype width"));
        }

        Ok(Self {
            identity: parts.identity,
            resources: parts.resources,
            isa: parts.isa,
            tail: parts.tail,
            packing: parts.packing,
            traversal: parts.traversal,
            replay: parts.replay,
            tile_m: parts.tiles.0,
            tile_n: parts.tiles.1,
            tile_k: parts.tiles.2,
            mr: parts.mr,
            nr: parts.nr,
            partition: parts.partition,
            work: parts.work,
            force_only: false,
        })
    }

    /// Keep a nested-force alias without changing the body's traffic.
    pub(crate) fn force_alias(self, name: &'static str) -> Self {
        Self {
            identity: ConfigurationIdentity::new(name, self.identity.version),
            force_only: true,
            ..self
        }
    }

    /// Retain a checked team for forcing when coordination cannot repay its cost.
    pub(crate) const fn for_force(self) -> Self {
        Self {
            force_only: true,
            ..self
        }
    }

    #[inline]
    pub(crate) const fn force_only(self) -> bool {
        self.force_only
    }

    /// Stable name and version of this complete schedule.
    #[inline]
    pub const fn identity(self) -> ConfigurationIdentity {
        self.identity
    }

    /// Worker, scratch and barrier requirements used at binding.
    #[inline]
    pub const fn resources(self) -> ResourceRequirements {
        self.resources
    }

    /// ISA lane group of the configured body.
    #[inline]
    pub const fn isa(self) -> IsaLane {
        self.isa
    }

    /// Strategy for elements outside full vectors or tiles.
    #[inline]
    pub const fn tail(self) -> TailStrategy {
        self.tail
    }

    /// Operand representation and panel-sharing policy.
    #[inline]
    pub const fn packing(self) -> PackingChoice {
        self.packing
    }

    /// Live layout traversal used by the body.
    #[inline]
    pub const fn traversal(self) -> Traversal {
        self.traversal
    }

    /// Whether this configuration carries the replay marker.
    #[inline]
    pub const fn replay(self) -> bool {
        self.replay
    }

    /// First tile parameter: matrix rows or fused-region node count.
    #[inline]
    pub const fn tile_m(self) -> u16 {
        self.tile_m
    }

    /// Second tile parameter: matrix columns or elementwise block width.
    #[inline]
    pub const fn tile_n(self) -> u16 {
        self.tile_n
    }

    /// Third tile parameter: matrix contraction extent or reduction chunk exponent.
    #[inline]
    pub const fn tile_k(self) -> u16 {
        self.tile_k
    }

    /// Row extent of the register microkernel.
    #[inline]
    pub const fn mr(self) -> u16 {
        self.mr
    }

    /// Column extent of the register microkernel.
    #[inline]
    pub const fn nr(self) -> u16 {
        self.nr
    }

    /// Assignment of output macro tiles to workers.
    #[inline]
    pub const fn partition(self) -> PartitionMode {
        self.partition
    }

    /// Team size required by this complete schedule.
    #[inline]
    pub const fn workers(self) -> u32 {
        self.resources.workers
    }

    /// Kernel-owned arithmetic and traffic estimates for the bound work.
    #[inline]
    pub const fn work(self) -> WorkFacts {
        self.work
    }

    #[inline]
    pub(crate) const fn with_work(mut self, work: WorkFacts) -> Self {
        self.work = work;
        self
    }
}

const fn tail_allowed(isa: IsaLane, tail: TailStrategy) -> bool {
    match tail {
        TailStrategy::ScalarCleanup | TailStrategy::SmallerEdgeTile => true,
        TailStrategy::NarrowerVector => matches!(isa, IsaLane::Avx2 | IsaLane::Avx512),
        TailStrategy::MaskedEdge => matches!(isa, IsaLane::Avx2 | IsaLane::Avx512),
    }
}
