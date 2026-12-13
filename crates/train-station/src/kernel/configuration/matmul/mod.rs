//! Candidate schedules and the work model for matrix-multiply kernels.
use self::column::matmul_config;
use self::whole::{
    blocking_for, kept_slots, matmul_teams, pack_scratch, packed_alternative, refit, repacked,
    sweeps_live, team_tiles, widens,
};
use super::{
    ConfigurationIdentity, ConfigurationMode, ConfigurationSet, IsaLane, KernelConfiguration,
    MATMUL_CONFIG_VERSION, MAX_CANDIDATES, PackingChoice, Proposal, ResourceRequirements,
    TailStrategy, Traversal, WorkFacts,
};
use crate::kernel::matmul_blocking::{
    CacheBudget, MatmulBlocking, PackGate, PartitionMode, avx512_wide, default_blocking,
    fit_team_tiles, should_pack,
};
pub(super) mod column;
pub(super) mod whole;

/// Rows of a one-column product that share each block of the right vector.
const COLUMN_ROW_GROUP: u64 = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum MatmulBody {
    /// One ascending-K chain per output, or the scalar leaf of a one-column tree.
    Scalar,
    /// One output column: the canonical tree over K with fused leaves, SIMD across K.
    Gemv,
    /// SIMD across N with every row resident (`rows ≤ mr`).
    ShortM,
    /// `mr × nr` register panel, packed or on live strides.
    Panel,
}

#[derive(Clone, Copy)]
pub(crate) struct MatmulSpec {
    pub isa: IsaLane,
    pub jobs: usize,
    pub worker_limit: u32,
    pub batch: usize,
    pub rows: usize,
    pub columns: usize,
    pub k: usize,
    pub dtype_bytes: u16,
    /// Vector/packed panels reload C between K panels. Scalar writes C once.
    pub blocked: bool,
    pub l1_bytes: Option<u64>,
    pub l2_bytes: Option<u64>,
    pub l3_bytes: Option<u64>,
    /// Prefer dynamic Mc×Nc tiles when the team spans mixed/unknown core classes.
    pub hybrid_or_unknown: bool,
    /// Seed enumeration, or a page of the wider tuning shortlist.
    pub proposal: Proposal,
    /// Which drivers run the product and how its operands reach their tiles.
    pub feed: crate::kernel::matmul_whole::TileFeed,
}

pub(super) fn contraction_config(
    workers: u32,
    spec: MatmulSpec,
    blocking: MatmulBlocking,
) -> KernelConfiguration {
    let tail = if workers > 1 {
        TailStrategy::SmallerEdgeTile
    } else if matches!(spec.isa, IsaLane::Avx2 | IsaLane::Avx512) {
        TailStrategy::MaskedEdge
    } else {
        TailStrategy::ScalarCleanup
    };
    let partition = if blocking.partition == PartitionMode::Dynamic || spec.hybrid_or_unknown {
        PartitionMode::Dynamic
    } else {
        PartitionMode::Static
    };
    let blocking = MatmulBlocking {
        partition,
        ..blocking
    };

    let (mr, nr) = blocking.microkernel();
    let (mc, nc, kc) = blocking.macro_tiles();
    let scratch = pack_scratch(workers, spec, blocking);
    let body = body_of(spec, blocking);

    KernelConfiguration {
        identity: ConfigurationIdentity::new(
            super::names::matmul_name(
                spec.isa,
                CostBody {
                    workers,
                    blocking,
                    body,
                },
            ),
            MATMUL_CONFIG_VERSION,
        ),
        resources: ResourceRequirements::new(workers).with_scratch(scratch, workers > 1),
        isa: spec.isa,
        tail,
        packing: blocking.packing,
        traversal: Traversal::MatmulMnk,
        replay: true,
        tile_m: mc,
        tile_n: nc,
        tile_k: kc,
        mr,
        nr,
        partition: blocking.partition,
        force_only: false,
        work: matmul_work(
            spec,
            CostBody {
                workers,
                blocking,
                body,
            },
        ),
    }
}

pub(super) fn matmul_blocking_for(workers: u32, spec: MatmulSpec) -> MatmulBlocking {
    blocking_for(workers, spec, None)
        .unwrap_or_else(|| team_tiles(workers, spec, tile_blocking(workers, spec)))
}

/// Blocking of the per-tile drivers, before it is fitted to how a team shares the product.
pub(super) fn tile_blocking(workers: u32, spec: MatmulSpec) -> MatmulBlocking {
    let mut blocking = default_blocking(
        spec.isa,
        CacheBudget {
            l1_bytes: spec.l1_bytes,
            l2_bytes: spec.l2_bytes,
            l3_bytes: spec.l3_bytes,
            workers,
            element_bytes: u32::from(spec.dtype_bytes.max(1)),
        },
    );

    if !spec.blocked
        || !should_pack(PackGate {
            rows: spec.rows,
            columns: spec.columns,
            k: spec.k,
            mr: blocking.mr,
        })
        || spec.isa == IsaLane::Scalar
        || spec.isa == IsaLane::Sse
    {
        blocking.packing = PackingChoice::Direct;
        if spec.isa == IsaLane::Scalar || spec.isa == IsaLane::Sse {
            blocking.mr = 1;
            blocking.nr = 1;
        }
    }

    if spec.hybrid_or_unknown && workers > 1 {
        blocking.partition = PartitionMode::Dynamic;
    }

    blocking
}

pub(crate) fn matmul_candidates(spec: MatmulSpec) -> ConfigurationSet {
    let seed = seed_candidates(spec);
    match spec.proposal.mode {
        ConfigurationMode::Seed => seed,
        ConfigurationMode::Propose { page } => {
            super::proposals_matmul::matmul(spec, seed).page(page)
        }
    }
}

fn seed_candidates(spec: MatmulSpec) -> ConfigurationSet {
    let mut set = ConfigurationSet::EMPTY;
    let serial = matmul_blocking_for(1, spec);

    if spec.jobs == 0 {
        let serial_config = matmul_config(1, spec, serial);
        set.store(serial_config);
        store_force_aliases(&mut set, serial_config, spec);
        store_omitted_teams(&mut set, spec);
        return set;
    }

    let serial_config = matmul_config(1, spec, serial);
    set.store(serial_config);
    store_force_aliases(&mut set, serial_config, spec);

    if serial.packing == PackingChoice::SharedPanel && set.len() < MAX_CANDIDATES {
        let direct = repacked(1, spec, PackingChoice::Direct);
        set.store(matmul_config(1, spec, direct));
    } else if let Some((packed, force_only)) = packed_alternative(spec)
        && set.len() < MAX_CANDIDATES
    {
        let packed = matmul_config(1, spec, packed);
        set.store(if force_only {
            packed.for_force()
        } else {
            packed
        });
    }

    for workers in matmul_teams(spec) {
        if workers == 1 {
            continue;
        }
        if set.len() >= MAX_CANDIDATES {
            break;
        }
        set.store(matmul_config(
            workers,
            spec,
            matmul_blocking_for(workers, spec),
        ));
    }

    store_omitted_teams(&mut set, spec);
    store_wide(spec, &mut set);
    set
}

fn store_omitted_teams(set: &mut ConfigurationSet, spec: MatmulSpec) {
    let extra = if spec.blocked
        && spec.columns > 1
        && matches!(spec.isa, IsaLane::Avx2 | IsaLane::Avx512)
    {
        PackingChoice::SharedPanel
    } else {
        PackingChoice::Direct
    };

    for workers in [2u32, 4] {
        for packing in [PackingChoice::Direct, extra] {
            if workers > spec.worker_limit || set.len() >= MAX_CANDIDATES {
                continue;
            }

            let config = matmul_config(workers, spec, repacked(workers, spec, packing));
            let name = config.identity().name();
            let found = set
                .as_slice()
                .iter()
                .any(|item| item.identity().name() == name && item.workers() == config.workers());

            if !found {
                set.store(config.for_force());
            }
        }
    }
}

fn store_wide(spec: MatmulSpec, set: &mut ConfigurationSet) {
    // The 6×64 tile is an F32 alternative; the F64 6×32 tile is not implemented.
    if spec.isa != IsaLane::Avx512 || spec.dtype_bytes != 4 {
        return;
    }
    let slots = MAX_CANDIDATES - kept_slots(spec, set);
    if set.len() >= slots {
        return;
    }

    let (mr, nr) = avx512_wide();
    let mut wide = matmul_blocking_for(1, spec);

    if wide.packing != PackingChoice::SharedPanel || (wide.mr, wide.nr) == (mr, nr) {
        return;
    }

    wide.mr = mr;
    wide.nr = nr;
    wide = fit_team_tiles(wide, (spec.rows, spec.columns, spec.batch), 1);
    set.store(matmul_config(1, spec, wide));

    for workers in matmul_teams(spec) {
        if workers == 1 || set.len() >= slots {
            continue;
        }
        let mut team = matmul_blocking_for(workers, spec);
        team.mr = mr;
        team.nr = nr;
        set.store(matmul_config(workers, spec, refit(workers, spec, team)));
    }
}

pub(super) fn body_of(spec: MatmulSpec, blocking: MatmulBlocking) -> MatmulBody {
    if !spec.blocked || spec.isa == IsaLane::Scalar || spec.isa == IsaLane::Sse {
        return MatmulBody::Scalar;
    }
    if spec.columns <= 1 {
        return MatmulBody::Gemv;
    }
    if spec.rows <= blocking.mr as usize {
        MatmulBody::ShortM
    } else {
        MatmulBody::Panel
    }
}

/// Stores the serial schedule `source` under the names of the one-column and short
/// products, so that either can be forced. A product with a team above four ([`widens`])
/// keeps that team's slot instead of the short-product name, under every worker limit.
fn store_force_aliases(set: &mut ConfigurationSet, source: KernelConfiguration, spec: MatmulSpec) {
    let names: &[&str] = match source.isa() {
        IsaLane::Avx2 => &["serial-mnk-avx2-gemv", "serial-mnk-avx2-short-m"],
        IsaLane::Avx512 => &["serial-mnk-avx512-gemv", "serial-mnk-avx512-short-m"],
        _ => return,
    };
    let names = if widens(spec) { &names[..1] } else { names };

    for name in names {
        if source.identity().name() == *name || set.len() >= MAX_CANDIDATES {
            continue;
        }

        let stored = set
            .as_slice()
            .iter()
            .any(|candidate| candidate.identity().name() == *name && candidate.workers() == 1);

        if !stored {
            set.store(source.force_alias(name));
        }
    }
}

fn panel_bytes(blocking: MatmulBlocking, dtype: u16) -> u64 {
    let width = u64::from(dtype.max(1));
    width
        * (u64::from(blocking.mc) * u64::from(blocking.kc)
            + u64::from(blocking.kc) * u64::from(blocking.nc)
            + u64::from(blocking.mc) * u64::from(blocking.nc))
}

pub(super) struct CostBody {
    pub(super) workers: u32,
    pub(super) blocking: MatmulBlocking,
    pub(super) body: MatmulBody,
}

fn matmul_work(spec: MatmulSpec, cost: CostBody) -> WorkFacts {
    let (useful, lane) = lane_use(spec, &cost);
    let CostBody {
        workers,
        blocking,
        body,
    } = cost;

    let width = u64::from(spec.dtype_bytes.max(1));
    let batch = spec.batch.max(1) as u64;
    let rows = spec.rows as u64;
    let columns = spec.columns as u64;
    let k = spec.k as u64;

    let flops = batch
        .saturating_mul(rows)
        .saturating_mul(columns)
        .saturating_mul(k)
        .saturating_mul(2);

    let logical = batch.saturating_mul(width).saturating_mul(
        rows.saturating_mul(k)
            .saturating_add(k.saturating_mul(columns))
            .saturating_add(rows.saturating_mul(columns)),
    );
    let issued = if body != MatmulBody::Gemv && sweeps_live(spec, blocking) {
        logical
    } else {
        issued_bytes((batch, rows, columns, k, width), blocking, body)
    };

    let cache = if spec.blocked {
        panel_bytes(blocking, spec.dtype_bytes)
    } else {
        let team_rows = rows.div_ceil(u64::from(workers.max(1))).max(1);
        width.saturating_mul(
            team_rows
                .saturating_mul(k)
                .saturating_add(k.saturating_mul(columns))
                .saturating_add(team_rows.saturating_mul(columns)),
        )
    };

    WorkFacts::analytical(
        (flops, logical, issued, cache),
        (spec.dtype_bytes.max(1), useful, lane),
        spec.l2_bytes.is_some(),
    )
}

fn issued_bytes(
    shape: (u64, u64, u64, u64, u64),
    blocking: MatmulBlocking,
    body: MatmulBody,
) -> u64 {
    let (batch, rows, columns, k, width) = shape;
    if k == 0 {
        return batch
            .saturating_mul(rows)
            .saturating_mul(columns)
            .saturating_mul(width);
    }

    let output = output_bytes((batch, rows, columns, k, width), blocking);
    match body {
        // A one-column output is written once, however many leaf blocks its tree has.
        MatmulBody::Gemv => gemv_bytes((batch, rows, k, width)),
        MatmulBody::Scalar => scalar_bytes((batch, rows, columns, k, width)).saturating_add(output),
        MatmulBody::ShortM | MatmulBody::Panel if blocking.packing != PackingChoice::Direct => {
            pack_once((batch, rows, columns, k, width)).saturating_add(output)
        }
        MatmulBody::ShortM | MatmulBody::Panel => {
            panel_live((batch, rows, columns, k, width), blocking).saturating_add(output)
        }
    }
}

fn output_bytes(shape: (u64, u64, u64, u64, u64), blocking: MatmulBlocking) -> u64 {
    let (batch, rows, columns, k, width) = shape;
    let panels = k.div_ceil(u64::from(blocking.kc.max(1))).max(1);
    let passes = if panels <= 1 {
        1
    } else {
        panels.saturating_mul(2) - 1
    };

    batch
        .saturating_mul(rows)
        .saturating_mul(columns.max(1))
        .saturating_mul(width)
        .saturating_mul(passes)
}

/// One output column: every left row once, the right vector once per group of rows that
/// shares each of its blocks, and each output once.
fn gemv_bytes(shape: (u64, u64, u64, u64)) -> u64 {
    let (batch, rows, k, width) = shape;
    let groups = rows.div_ceil(COLUMN_ROW_GROUP).max(1);
    let left = rows.saturating_mul(k);
    let right = k.saturating_mul(groups);

    batch
        .saturating_mul(width)
        .saturating_mul(left.saturating_add(right).saturating_add(rows))
}

/// `mr` resident rows, B loaded once per row block, A rebroadcast per N tile.
fn panel_live(shape: (u64, u64, u64, u64, u64), blocking: MatmulBlocking) -> u64 {
    let (batch, rows, columns, k, width) = shape;
    let mr = u64::from(blocking.mr.max(1));
    let lane = u64::from(blocking.nr.max(1));
    let vectors = columns.div_ceil(lane).max(1);
    let blocks = rows.div_ceil(mr).max(1);
    let left = batch
        .saturating_mul(rows)
        .saturating_mul(k)
        .saturating_mul(width)
        .saturating_mul(vectors);
    let right = batch
        .saturating_mul(k)
        .saturating_mul(columns)
        .saturating_mul(width)
        .saturating_mul(blocks);

    left.saturating_add(right)
}

fn pack_once(shape: (u64, u64, u64, u64, u64)) -> u64 {
    let (batch, rows, columns, k, width) = shape;
    batch.saturating_mul(width).saturating_mul(
        rows.saturating_mul(k)
            .saturating_add(k.saturating_mul(columns)),
    )
}

fn scalar_bytes(shape: (u64, u64, u64, u64, u64)) -> u64 {
    let (batch, rows, columns, k, width) = shape;
    let left = batch
        .saturating_mul(rows)
        .saturating_mul(k)
        .saturating_mul(columns.max(1))
        .saturating_mul(width);
    let right = batch
        .saturating_mul(k)
        .saturating_mul(columns)
        .saturating_mul(rows.max(1))
        .saturating_mul(width);

    left.saturating_add(right)
}

fn lane_use(spec: MatmulSpec, cost: &CostBody) -> (u16, u16) {
    let width = (spec.isa.lanes(usize::from(spec.dtype_bytes)) as u16).max(1);

    match cost.body {
        MatmulBody::Scalar => (1, 1),
        // The lanes run along K, so a short contraction fills only some of them.
        MatmulBody::Gemv => (super::access::useful_lanes(width, spec.k), width),
        MatmulBody::ShortM | MatmulBody::Panel => (width, width),
    }
}
