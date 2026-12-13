//! Matmul tuning shortlist: class teams, blocking neighbours and packing flips.

use super::{ConfigurationSet, IsaLane, MATMUL_GRAIN, PackingChoice, PartitionMode};
use crate::kernel::configuration::matmul::column::matmul_config;
use crate::kernel::configuration::matmul::{MatmulBody, MatmulSpec, body_of, matmul_blocking_for};
use crate::kernel::configuration::proposals::Proposals;
use crate::kernel::matmul_blocking::{MatmulBlocking, PackGate, fit_team_tiles, should_pack};

/// Provisional proposal floor per extra worker: a quarter of the analytical team
/// floors (16 and 32 MiFLOP for two and four workers).
const FLOPS_PER_WORKER: u64 = 2 * 1024 * 1024;
/// Widest team a proposal draws from the worker classes. The analytical enumeration
/// offers the teams above it (`matmul::whole::team`), which leave a quarter of the limit
/// free; a proposal of every core would not.
const CLASS_TEAM: u32 = 8;
const KC_LIMITS: (u16, u16) = (8, 512);
const NC_LIMIT: u16 = 512;
const L1_DEFAULT: u64 = 32 * 1024;
const L3_DEFAULT: u64 = 8 * 1024 * 1024;
const L3_SHARE_FLOOR: u64 = 64 * 1024;

/// Seed schedules, class teams, then neighbours of the serial and the widest team.
pub(super) fn matmul(spec: MatmulSpec, seed: ConfigurationSet) -> Proposals {
    let mut list = Proposals::seeded(seed);
    if spec.jobs == 0 {
        return list;
    }

    for workers in class_teams(spec) {
        list.push(matmul_config(
            workers,
            spec,
            matmul_blocking_for(workers, spec),
        ));
    }

    let widest = list
        .as_slice()
        .iter()
        .map(|configuration| configuration.workers())
        .max()
        .unwrap_or(1);
    let bases: &[u32] = if widest > 1 { &[1, widest] } else { &[1] };
    for &workers in bases {
        let base = matmul_blocking_for(workers, spec);
        if body_of(spec, base) != MatmulBody::Panel {
            continue;
        }

        for neighbour in neighbours(spec, (base, workers)) {
            let tiled = fit_team_tiles(neighbour, shape(spec), workers);
            list.push(matmul_config(workers, spec, tiled));
        }
    }

    for &workers in bases {
        let base = matmul_blocking_for(workers, spec);
        if body_of(spec, base) == MatmulBody::Panel
            && let Some(flipped) = flip_packing(spec, (base, workers))
        {
            list.push(matmul_config(workers, spec, flipped));
        }
    }

    list
}

const fn shape(spec: MatmulSpec) -> (usize, usize, usize) {
    (spec.rows, spec.columns, spec.batch)
}

fn class_teams(spec: MatmulSpec) -> impl Iterator<Item = u32> {
    let (jobs, batch) = super::matmul::whole::team_work(spec);

    let flops = (batch as u64)
        .saturating_mul(spec.rows as u64)
        .saturating_mul(spec.columns as u64)
        .saturating_mul(spec.k as u64)
        .saturating_mul(2);

    spec.proposal
        .teams(spec.worker_limit)
        .filter(move |&workers| {
            workers <= CLASS_TEAM
                && jobs >= workers as usize * (MATMUL_GRAIN / 4)
                && flops >= FLOPS_PER_WORKER.saturating_mul(u64::from(workers))
        })
}

/// Cache-fit neighbours of one blocking: K panel halved or doubled, M tile halved,
/// N tile doubled and the partition mode flipped. Each stays on an implemented
/// microkernel (`mr` and `nr` are untouched), inside the cache fit the analytical
/// default already respects, and only when it changes a tile the problem actually
/// uses: a panel already larger than the problem extent has no distinct neighbour.
fn neighbours(
    spec: MatmulSpec,
    base: (MatmulBlocking, u32),
) -> impl Iterator<Item = MatmulBlocking> {
    let (blocking, workers) = base;
    let bytes = u64::from(spec.dtype_bytes.max(1));
    let l1_budget = spec.l1_bytes.unwrap_or(L1_DEFAULT) * 3 / 4;
    let l3_share =
        (spec.l3_bytes.unwrap_or(L3_DEFAULT) / u64::from(workers.max(1))).max(L3_SHARE_FLOOR);
    let panel = u64::from(blocking.mr) + u64::from(blocking.nr);
    let mr = blocking.mr.max(1);

    let kc_less = (blocking.kc >= 2 * KC_LIMITS.0 && usize::from(blocking.kc / 2) < spec.k)
        .then_some(blocking.kc / 2);
    let kc_more = blocking.kc.checked_mul(2).filter(|&kc| {
        usize::from(blocking.kc) < spec.k
            && kc <= KC_LIMITS.1
            && panel * u64::from(kc) * bytes <= l1_budget
    });
    let mc_less = Some(blocking.mc / 2 / mr * mr)
        .filter(|&mc| mc >= blocking.mr && usize::from(mc) < spec.rows);
    let nc_more = blocking.nc.checked_mul(2).filter(|&nc| {
        usize::from(blocking.nc) < spec.columns
            && nc <= NC_LIMIT
            && u64::from(blocking.kc) * u64::from(nc) * bytes <= l3_share
    });
    let partition = (workers > 1).then_some(MatmulBlocking {
        partition: match blocking.partition {
            PartitionMode::Static => PartitionMode::Dynamic,
            PartitionMode::Dynamic => PartitionMode::Static,
        },
        ..blocking
    });

    [
        kc_less.map(|kc| MatmulBlocking { kc, ..blocking }),
        kc_more.map(|kc| MatmulBlocking { kc, ..blocking }),
        mc_less.map(|mc| MatmulBlocking { mc, ..blocking }),
        nc_more.map(|nc| MatmulBlocking { nc, ..blocking }),
        partition,
    ]
    .into_iter()
    .flatten()
}

/// The other legal packing for a panel body, when the shape clears the packing gate.
fn flip_packing(spec: MatmulSpec, base: (MatmulBlocking, u32)) -> Option<MatmulBlocking> {
    let (base, workers) = base;
    let packable = spec.blocked
        && matches!(spec.isa, IsaLane::Avx2 | IsaLane::Avx512)
        && should_pack(PackGate {
            rows: spec.rows,
            columns: spec.columns,
            k: spec.k,
            mr: base.mr,
        });

    let other = match base.packing {
        PackingChoice::SharedPanel => PackingChoice::Direct,
        _ => PackingChoice::SharedPanel,
    };
    packable.then(|| super::matmul::whole::repacked(workers, spec, other))
}
