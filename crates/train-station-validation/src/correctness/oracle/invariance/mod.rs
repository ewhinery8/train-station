//! Canonical invariance across forced ISA, workers, and live layouts.

mod attention;
mod catalog;
mod complex_matmul;
mod conv;
mod copy_tiles;
mod cross_entropy;
mod force_config;
mod reduce;
mod run;
mod select;
mod softmax_rows;
mod stats;
#[cfg(test)]
mod tests;
use crate::ValidationError;
use crate::correctness::cases::RegisteredPath;
use crate::fixture::Fixture;
use crate::worker::{EncodedTensor, GradSlot};
#[cfg(test)]
use catalog::{advertised_labels, coverage_missing, ledger_gaps};

/// Legal force configs for this fixture. A tiny fixture does not inherit large-team names.
///
/// Family coverage is separate: an assigned large fixture must still list every
/// advertised configuration. A required config the kernel rejects stays `ineligible`.
pub fn enumerate_force_configs(
    family: &str,
    max_workers: u32,
    fixture: &Fixture,
) -> Result<Vec<ForceConfig>, ValidationError> {
    enumerate_force_configs_with(family, max_workers, fixture, &[])
}

/// As [`enumerate_force_configs`] for a case whose attributes decide the schedules
/// (the axis of `index_select`).
pub fn enumerate_force_configs_with(
    family: &str,
    max_workers: u32,
    fixture: &Fixture,
    attributes: &[u8],
) -> Result<Vec<ForceConfig>, ValidationError> {
    if matches!(family, "isfinite" | "isnan" | "isinf") {
        return Ok(crate::correctness::dtype_int::classification_configs(
            family,
            fixture,
            max_workers,
        ));
    }

    catalog::force_configs(family, max_workers, fixture, attributes)
}

fn feature_available(path: &RegisteredPath, host: &train_station::runtime::CpuFeatures) -> bool {
    match path.feature.as_deref() {
        None => true,
        Some("avx512f") => host.avx512f(),
        // Isa::Avx2 registration requires both AVX2 and FMA.
        Some("avx2") => host.avx2() && host.fma(),
        Some("sse2") => host.sse2(),
        Some("fma") => host.fma() && host.avx2(),
        _ => true,
    }
}

#[cfg(all(test, feature = "parallel"))]
pub(super) fn family_schedules(family: &str) -> &'static [(&'static str, u32)] {
    match family {
        "sum" | "sum_to" => &[
            ("serial-reduction-tree", 1),
            ("team2-reduction-tree", 2),
            ("team4-reduction-tree", 4),
        ],
        "matmul" => &[
            ("serial-mnk-scalar-cleanup", 1),
            ("serial-mnk-avx2-6x16-packed", 1),
            ("serial-mnk-avx2-6x16-direct", 1),
            ("team2-mnk-edge-tile", 2),
            ("team2-mnk-packed-static", 2),
            ("team2-mnk-packed-dynamic", 2),
            ("team4-mnk-edge-tile", 4),
            ("team4-mnk-packed-static", 4),
            ("team4-mnk-packed-dynamic", 4),
        ],
        _ => &[],
    }
}

/// Baseline gradient slots for a sum or matmul VJP invariance sweep.
pub struct GradBaseline<'a> {
    pub slots: &'a [GradSlot],
    pub seed: &'a EncodedTensor,
}

pub use force_config::ForceConfig;
pub(in crate::correctness) use force_config::{
    keeps_concrete_schedules, keeps_every_schedule, keeps_non_opaque_schedules, listed_schedules,
};
pub use run::{run_invariance, run_with_configs};
