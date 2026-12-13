//! The searchable parameter identity of a schedule and its wire encoding.
use super::{
    ConfigurationIdentity, IsaLane, KernelConfiguration, PackingChoice, PartitionMode,
    TailStrategy, Traversal,
};

/// The searchable identity of a complete schedule.
///
/// Two configurations with equal parameters run the same body with the same team, tile, blocking,
/// packing and partition. It excludes the derived [`super::WorkFacts`], the replay flag and the
/// force-only flag, so it is the key a tuning record stores and the equality proposals are
/// deduplicated by. [`DispatchMode::force_exact`](crate::kernel::DispatchMode::force_exact)
/// revalidates this tuple with the registered provider before replay; it never reconstructs
/// unchecked resource requirements or work estimates from the tuple.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConfigurationParameters {
    identity: ConfigurationIdentity,
    workers: u32,
    isa: IsaLane,
    tail: TailStrategy,
    packing: PackingChoice,
    traversal: Traversal,
    partition: PartitionMode,
    tile_m: u16,
    tile_n: u16,
    tile_k: u16,
    mr: u16,
    nr: u16,
}

impl KernelConfiguration {
    /// Parameters that identify this schedule for measurement and deduplication.
    #[inline]
    pub const fn parameters(self) -> ConfigurationParameters {
        ConfigurationParameters {
            identity: self.identity,
            workers: self.resources.workers,
            isa: self.isa,
            tail: self.tail,
            packing: self.packing,
            traversal: self.traversal,
            partition: self.partition,
            tile_m: self.tile_m,
            tile_n: self.tile_n,
            tile_k: self.tile_k,
            mr: self.mr,
            nr: self.nr,
        }
    }
}

impl ConfigurationParameters {
    /// Stable name and version of this complete schedule.
    #[inline]
    pub const fn identity(self) -> ConfigurationIdentity {
        self.identity
    }

    /// Team size required by the schedule.
    #[inline]
    pub const fn workers(self) -> u32 {
        self.workers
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

    /// Assignment of output macro tiles to workers.
    #[inline]
    pub const fn partition(self) -> PartitionMode {
        self.partition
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
}

impl ConfigurationParameters {
    /// Appends a self-delimiting, process-independent encoding: the identity text,
    /// then one code per enumeration and the numeric fields in little-endian order.
    ///
    /// Two parameter sets have equal encodings exactly when they are equal, so a
    /// persisted schedule can be matched against a freshly enumerated one without
    /// naming any `'static` identity string it cannot reconstruct.
    pub(crate) fn write_wire(self, out: &mut Vec<u8>) {
        for text in [self.identity.name(), self.identity.version()] {
            out.extend_from_slice(&(text.len() as u16).to_le_bytes());
            out.extend_from_slice(text.as_bytes());
        }

        out.extend_from_slice(&self.workers.to_le_bytes());
        out.push(match self.isa {
            IsaLane::Scalar => 0,
            IsaLane::Sse => 1,
            IsaLane::Avx2 => 2,
            IsaLane::Avx512 => 3,
        });
        out.push(match self.tail {
            TailStrategy::ScalarCleanup => 0,
            TailStrategy::NarrowerVector => 1,
            TailStrategy::MaskedEdge => 2,
            TailStrategy::SmallerEdgeTile => 3,
        });
        out.push(match self.packing {
            PackingChoice::Direct => 0,
            PackingChoice::SharedPanel => 1,
            PackingChoice::PrivatePanel => 2,
        });
        out.push(match self.traversal {
            Traversal::PackedElementwise => 0,
            Traversal::ScalarSplat => 1,
            Traversal::RowBroadcast => 2,
            Traversal::ContiguousInner => 3,
            Traversal::StridedDirect => 4,
            Traversal::MatmulMnk => 5,
            Traversal::ReductionSerial => 6,
        });
        out.push(match self.partition {
            PartitionMode::Static => 0,
            PartitionMode::Dynamic => 1,
        });

        for field in [self.tile_m, self.tile_n, self.tile_k, self.mr, self.nr] {
            out.extend_from_slice(&field.to_le_bytes());
        }
    }
}
