//! Analytic matmul blocking defaults from profile caches.
//!
//! \(K_c\) so an A micro-panel \(M_r \times K_c\) and a B micro-panel \(K_c \times N_r\)
//! fit L1 with room for C; \(M_c \times K_c\) in L2; \(K_c \times N_c\) in the
//! per-worker L3 share.

use crate::kernel::configuration::{IsaLane, PackingChoice};

/// How Mc×Nc output tiles are claimed across a team.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PartitionMode {
    /// Fixed contiguous job ranges per rank.
    Static,
    /// Job-local atomic claim (≥ 4 tiles per worker when mixed/unknown cores).
    Dynamic,
}

impl PartitionMode {
    /// Stable diagnostic name of the tile-claim policy.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Dynamic => "dynamic",
        }
    }
}

/// Complete matmul blocking schedule facts.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MatmulBlocking {
    /// Rows computed by one register microkernel.
    pub mr: u16,
    /// Columns computed by one register microkernel.
    pub nr: u16,
    /// Contraction extent of one packed panel.
    pub kc: u16,
    /// Rows in one output macro tile.
    pub mc: u16,
    /// Columns in one output macro tile.
    pub nc: u16,
    /// Operand representation and panel-sharing policy.
    pub packing: PackingChoice,
    /// Assignment of output macro tiles to workers.
    pub partition: PartitionMode,
}

/// Cache sizes used to pick defaults. Missing levels fall back to fixed tiles.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct CacheBudget {
    pub l1_bytes: Option<u64>,
    pub l2_bytes: Option<u64>,
    pub l3_bytes: Option<u64>,
    pub workers: u32,
    /// Bytes per element of the operands: 4 (F32) or 8 (F64).
    pub element_bytes: u32,
}

impl MatmulBlocking {
    /// Register microkernel shape as `(rows, columns)`.
    #[inline]
    pub const fn microkernel(self) -> (u16, u16) {
        (self.mr, self.nr)
    }

    /// Macro tile shape as `(rows, columns, contraction extent)`.
    #[inline]
    pub const fn macro_tiles(self) -> (u16, u16, u16) {
        (self.mc, self.nc, self.kc)
    }

    /// Pack buffer bytes for one worker with F32 operands: one B panel plus one A panel,
    /// each rounded up to 64 bytes.
    #[inline]
    pub const fn scratch_bytes(self) -> u64 {
        self.team_scratch_bytes(1)
    }

    /// Pack buffer bytes for a team with F32 operands: one A panel per worker and one
    /// shared B panel, each rounded up to 64 bytes.
    #[inline]
    pub const fn team_scratch_bytes(self, workers: u32) -> u64 {
        self.team_scratch_bytes_for(workers, 4)
    }

    /// As [`Self::team_scratch_bytes`], for operands of `element_bytes` bytes per element.
    #[inline]
    pub const fn team_scratch_bytes_for(self, workers: u32, element_bytes: u64) -> u64 {
        gemm_scratch_bytes_for(
            (self.mc as u64, self.kc as u64, self.nc as u64),
            (workers, element_bytes),
        )
    }
}

/// Bytes [`matmul`](crate::ops::matmul) checks out for `team.0` A panels and one B of `team.1`-byte
/// elements.
#[inline]
pub(crate) const fn gemm_scratch_bytes_for(panel: (u64, u64, u64), team: (u32, u64)) -> u64 {
    let (mc, kc, nc) = panel;
    let (workers, element_bytes) = team;
    let team = if workers == 0 { 1 } else { workers as u64 };
    aligned_bytes(mc.saturating_mul(kc).saturating_mul(team), element_bytes)
        .saturating_add(aligned_bytes(kc.saturating_mul(nc), element_bytes))
}

/// 64-byte roundup of an element count. Padding is not an FMA input.
#[inline]
pub(crate) const fn aligned_bytes(elements: u64, element_bytes: u64) -> u64 {
    let bytes = elements.saturating_mul(element_bytes);
    bytes.saturating_add(63) & !63
}

/// ISA register microkernel sizes for operands of `element_bytes` each: the same register
/// tile holds half as many 8-byte columns. SSE is labeled scalar (no real SSE body).
pub(crate) const fn microkernel_for_bytes(isa: IsaLane, element_bytes: u32) -> (u16, u16) {
    match (isa, element_bytes) {
        (IsaLane::Avx512, 8) => (14, 16),
        (IsaLane::Avx2, 8) => (6, 8),
        (IsaLane::Avx512, _) => (14, 32),
        (IsaLane::Avx2, _) => (6, 16),
        (IsaLane::Sse | IsaLane::Scalar, _) => (1, 1),
    }
}

/// Alternate AVX-512 microkernel enumerated beside 14×32.
#[inline]
pub(crate) const fn avx512_wide() -> (u16, u16) {
    (6, 64)
}

/// Analytic defaults from cache sizes. Falls back when a level is unknown.
pub(crate) fn default_blocking(isa: IsaLane, budget: CacheBudget) -> MatmulBlocking {
    let bytes = u64::from(budget.element_bytes.max(1));
    let (mr, nr) = microkernel_for_bytes(isa, budget.element_bytes);

    if mr == 1 && nr == 1 {
        return MatmulBlocking {
            mr: 1,
            nr: 1,
            kc: 64,
            mc: 32,
            nc: 32,
            packing: PackingChoice::Direct,
            partition: PartitionMode::Static,
        };
    }

    let l1 = budget.l1_bytes.unwrap_or(32 * 1024);
    let l2 = budget.l2_bytes.unwrap_or(256 * 1024);
    let l3 = budget.l3_bytes.unwrap_or(8 * 1024 * 1024);
    let workers = budget.workers.max(1);

    // Leave ~25% of L1 for C and spill room: A panel + B panel ≤ 0.75 L1.
    let l1_budget = (l1 * 3) / 4;
    let mut kc = pick_kc(mr, nr, (l1_budget, bytes));
    let mut mc = pick_mc(mr, kc, (l2, bytes));
    let l3_share = (l3 / u64::from(workers)).max(64 * 1024);
    let mut nc = pick_nc(nr, kc, (l3_share, bytes));

    // Clamp to keep panels finite for tiny caches.
    kc = kc.clamp(8, 512);
    mc = round_multiple(mc.clamp(mr, 512).max(mr), mr);
    nc = round_multiple(nc.clamp(nr, 512).max(nr), nr);

    MatmulBlocking {
        mr,
        nr,
        kc,
        mc,
        nc,
        packing: PackingChoice::SharedPanel,
        partition: PartitionMode::Static,
    }
}

fn pick_kc(mr: u16, nr: u16, budget: (u64, u64)) -> u16 {
    let (l1_budget, bytes) = budget;
    let denom = bytes * (u64::from(mr) + u64::from(nr));

    if denom == 0 {
        return 64;
    }

    let kc = (l1_budget / denom).max(8);
    round_down_pow2(kc.min(512)) as u16
}

fn pick_mc(mr: u16, kc: u16, budget: (u64, u64)) -> u16 {
    let (l2, bytes) = budget;
    let row_bytes = bytes * u64::from(kc.max(1));

    if row_bytes == 0 {
        return mr;
    }

    let rows = ((l2 / 2) / row_bytes).max(u64::from(mr));
    let mc = (rows / u64::from(mr.max(1))) * u64::from(mr.max(1));
    mc.min(512).max(u64::from(mr)) as u16
}

fn pick_nc(nr: u16, kc: u16, budget: (u64, u64)) -> u16 {
    let (l3_share, bytes) = budget;
    let col_bytes = bytes * u64::from(kc.max(1));

    if col_bytes == 0 {
        return nr;
    }

    let cols = (l3_share / col_bytes).max(u64::from(nr));
    let nc = (cols / u64::from(nr.max(1))) * u64::from(nr.max(1));
    nc.min(512).max(u64::from(nr)) as u16
}

fn round_down_pow2(value: u64) -> u64 {
    if value < 8 {
        return 8;
    }
    1u64 << value.ilog2()
}

fn round_multiple(value: u16, unit: u16) -> u16 {
    if unit <= 1 {
        return value.max(1);
    }

    let unit = u32::from(unit);
    let rounded = (u32::from(value) / unit) * unit;
    rounded.max(unit) as u16
}

/// Shrink Mc/Nc until the Mc×Nc grid gives each worker at least four tiles.
pub(crate) fn fit_team_tiles(
    mut blocking: MatmulBlocking,
    shape: (usize, usize, usize),
    workers: u32,
) -> MatmulBlocking {
    let (rows, columns, batch) = shape;
    blocking.mc = round_multiple(blocking.mc, blocking.mr);
    blocking.nc = round_multiple(blocking.nc, blocking.nr);

    if workers <= 1 || rows == 0 || columns == 0 {
        return blocking;
    }

    let need = (workers as usize).saturating_mul(4);
    for _ in 0..16 {
        if tile_jobs((rows, columns, batch), blocking) >= need {
            break;
        }

        if blocking.mc > blocking.mr {
            let half = (blocking.mc / 2).max(blocking.mr);
            blocking.mc = round_multiple(half, blocking.mr);
        } else if blocking.nc > blocking.nr {
            let half = (blocking.nc / 2).max(blocking.nr);
            blocking.nc = round_multiple(half, blocking.nr);
        } else {
            break;
        }
    }

    blocking
}

fn tile_jobs(shape: (usize, usize, usize), blocking: MatmulBlocking) -> usize {
    let (rows, columns, batch) = shape;
    let mc = (blocking.mc as usize).max(1);
    let nc = (blocking.nc as usize).max(1);
    rows.div_ceil(mc)
        .max(1)
        .saturating_mul(columns.div_ceil(nc).max(1))
        .saturating_mul(batch.max(1))
}

/// Shape and microkernel height used to decide SharedPanel vs Direct.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct PackGate {
    pub rows: usize,
    pub columns: usize,
    pub k: usize,
    pub mr: u16,
}

/// Skip packing when the problem is GEMV-like or below the dispatch floor.
pub(crate) fn should_pack(gate: PackGate) -> bool {
    // One output column is summed on its tree from the operands where they lie.
    if gate.rows == 0 || gate.columns <= 1 || gate.k == 0 {
        return false;
    }
    if gate.rows <= gate.mr as usize {
        return false;
    }

    // Structural: tiny GEMMs are dominated by step-53 dispatch (~4k units).
    let flops = (gate.rows as u64)
        .saturating_mul(gate.columns as u64)
        .saturating_mul(gate.k as u64)
        .saturating_mul(2);

    flops >= 64 * 64 * 64 * 2
}

const _: () = {
    const fn assert_copy_hash<T: Copy + Eq + PartialEq + core::hash::Hash + core::fmt::Debug>() {}
    assert_copy_hash::<PartitionMode>();
    assert_copy_hash::<MatmulBlocking>();
    assert_copy_hash::<CacheBudget>();
    assert_copy_hash::<PackGate>();
};
