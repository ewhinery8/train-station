//! Implicit convolution uses GEMM blocking with a bounded contiguous store tile.
use crate::kernel::configuration::matmul::{MatmulSpec, contraction_config};
use crate::kernel::configuration::{
    ConfigurationIdentity, ConfigurationSet, IsaLane, PackingChoice, PartitionMode,
};
use crate::kernel::matmul_blocking::{CacheBudget, default_blocking, fit_team_tiles};

pub(crate) fn convolution_candidates(spec: MatmulSpec) -> ConfigurationSet {
    let mut set = ConfigurationSet::EMPTY;

    for workers in [1, 2, 4] {
        if workers > spec.worker_limit {
            continue;
        }

        let mut blocking = default_blocking(
            spec.isa,
            CacheBudget {
                l1_bytes: spec.l1_bytes,
                l2_bytes: spec.l2_bytes,
                l3_bytes: spec.l3_bytes,
                workers,
                element_bytes: 4,
            },
        );
        let packed = matches!(spec.isa, IsaLane::Avx2 | IsaLane::Avx512);
        blocking.packing = if packed {
            PackingChoice::SharedPanel
        } else {
            PackingChoice::Direct
        };
        if !packed {
            blocking.mr = 1;
            blocking.nr = 1;
        }
        blocking.partition = if spec.hybrid_or_unknown {
            PartitionMode::Dynamic
        } else {
            PartitionMode::Static
        };

        blocking = fit_team_tiles(blocking, (spec.rows, spec.columns, spec.batch), workers);
        let mut candidate = configuration(workers, spec, blocking);
        let flops = candidate.work.flops;

        if (packed && flops < 4096)
            || (workers > 1
                && flops
                    < if workers == 2 {
                        16 * 1024 * 1024
                    } else {
                        32 * 1024 * 1024
                    })
        {
            candidate = candidate.for_force();
        }

        set.store(candidate);

        if packed && workers == 1 && blocking.kc > 64 {
            blocking.kc = 64;
            let mut narrow = configuration(workers, spec, blocking);
            narrow.identity = ConfigurationIdentity::new(
                if spec.isa == IsaLane::Avx2 {
                    "conv-serial-avx2-k64"
                } else {
                    "conv-serial-avx512-k64"
                },
                "1.0.0",
            );
            set.store(narrow.for_force());
        }
    }

    set
}

fn configuration(
    workers: u32,
    spec: MatmulSpec,
    blocking: crate::MatmulBlocking,
) -> super::KernelConfiguration {
    let packed = matches!(spec.isa, IsaLane::Avx2 | IsaLane::Avx512);
    let mut candidate = contraction_config(workers, spec, blocking);

    candidate.identity = ConfigurationIdentity::new(
        match (spec.isa, workers) {
            (IsaLane::Avx2, 1) => "conv-serial-avx2",
            (IsaLane::Avx2, 2) => "conv-team2-avx2",
            (IsaLane::Avx2, _) => "conv-team4-avx2",
            (IsaLane::Avx512, 1) => "conv-serial-avx512",
            (IsaLane::Avx512, 2) => "conv-team2-avx512",
            (IsaLane::Avx512, _) => "conv-team4-avx512",
            (_, 1) => "conv-serial-scalar",
            (_, 2) => "conv-team2-scalar",
            _ => "conv-team4-scalar",
        },
        "1.0.0",
    );

    if packed {
        let tile_bytes =
            (u64::from(blocking.mr) * u64::from(blocking.nr) * u64::from(workers) * 4 + 63) & !63;
        candidate.resources.scratch_bytes =
            candidate.resources.scratch_bytes.saturating_add(tile_bytes);

        let copies = (spec.batch as u64)
            .saturating_mul(spec.rows as u64)
            .saturating_mul(spec.columns as u64)
            .saturating_mul((spec.k as u64).div_ceil(u64::from(blocking.kc)))
            .saturating_mul(8);
        candidate.work.issued_bytes = candidate.work.issued_bytes.saturating_add(copies);
        candidate.work.logical_bytes = candidate.work.logical_bytes.saturating_add(copies);
    }

    candidate
}
