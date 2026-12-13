//! Convolution configurations consume the shipped GEMM blocking and admission model.

use super::{kernels::pack::Kind, kernels::pack::dimensions, shape::Geometry};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, KernelConfiguration, MatmulSpec, Proposal,
    cap_workers, convolution_candidates, detected_l1, detected_l2, detected_l3,
    hybrid_or_unknown_cores,
};

pub(super) fn configurations(
    (geo, kind, bias): (Geometry, Kind, bool),
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
) -> ConfigurationSet {
    if super::kernels::complex::is_complex(Some(query.signature().inputs[0].dtype)) {
        return super::kernels::complex::configurations((geo, kind, bias), query);
    }
    if query.signature().inputs[0].dtype != crate::F32_DTYPE.identity() {
        return super::kernels::typed_configuration::configurations((geo, kind, bias), query, isa);
    }

    let (rows, columns, k) = dimensions(geo, kind);
    let candidates = convolution_candidates(MatmulSpec {
        isa,
        jobs: rows * geo.groups,
        worker_limit: if cfg!(feature = "parallel") {
            cap_workers(query)
        } else {
            1
        },
        batch: geo.groups,
        rows,
        columns,
        k,
        dtype_bytes: 4,
        blocked: isa != IsaLane::Scalar,
        l1_bytes: detected_l1(query),
        l2_bytes: detected_l2(query),
        l3_bytes: detected_l3(query),
        hybrid_or_unknown: hybrid_or_unknown_cores(query),
        proposal: Proposal::SEED,
        feed: crate::kernel::TileFeed::PerTile,
    });

    let mut adjusted = ConfigurationSet::EMPTY;
    let signature = query.signature();
    let empty = signature.outputs[0].layout.numel() == 0;
    // The live image, weights and outputs exist; a full virtual patch matrix does
    // not. Footprint includes bounded scratch, with rates and alias overlap unknown.
    let footprint = if empty {
        0
    } else {
        signature
            .inputs
            .iter()
            .chain(signature.outputs)
            .fold(0u64, |bytes, spec| {
                bytes.saturating_add(
                    crate::kernel::layout_access(spec.layout, spec.layout.numel() as u64).1,
                )
            })
    };
    let epilogue = if bias {
        signature.outputs[0].layout.numel() as u64
    } else {
        0
    };

    for &candidate in candidates.as_slice() {
        let previous = candidate.work();
        let traffic = if empty {
            (0, 0, 0, 0)
        } else {
            (
                previous.flops().saturating_add(epilogue),
                previous
                    .logical_bytes()
                    .saturating_add(epilogue.saturating_mul(4)),
                previous
                    .issued_bytes()
                    .saturating_add(epilogue.saturating_mul(4)),
                footprint.saturating_add(candidate.resources().scratch_bytes()),
            )
        };

        let work = crate::kernel::WorkFacts::analytical(
            traffic,
            (4, previous.useful_lanes(), previous.lane_width()),
            false,
        );
        let admission = adjusted.push(candidate.with_work(work));
        debug_assert_eq!(admission, crate::kernel::CandidateAdmission::Admitted);
    }

    adjusted
}

pub(super) fn schedule(configuration: Option<KernelConfiguration>) -> KernelConfiguration {
    configuration.unwrap_or(KernelConfiguration::OPAQUE)
}
