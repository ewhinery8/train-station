//! Static configuration names. Teams of two and four keep their historical names;
//! any other team size uses the `teamn-*` family, with the worker count recorded
//! beside the name in [`ConfigurationParameters`](super::ConfigurationParameters).

use super::{IsaLane, LiveSpan, PackingChoice, TailStrategy};
use crate::kernel::configuration::matmul::{CostBody, MatmulBody};
use crate::kernel::matmul_blocking::{MatmulBlocking, PartitionMode};

pub(super) const fn span_name(span: LiveSpan, workers: u32, tail: TailStrategy) -> &'static str {
    match span {
        LiveSpan::Packed => elementwise_name(workers, tail),
        LiveSpan::General => "strided-direct-serial",
        LiveSpan::ScalarSplat => match workers {
            1 => "serial-splat-scalar-cleanup",
            2 => "team2-splat-scalar-cleanup",
            4 => "team4-splat-scalar-cleanup",
            _ => "teamn-splat-scalar-cleanup",
        },
        LiveSpan::RowBroadcast => match workers {
            1 => "serial-row-scalar-cleanup",
            2 => "team2-row-scalar-cleanup",
            4 => "team4-row-scalar-cleanup",
            _ => "teamn-row-scalar-cleanup",
        },
        LiveSpan::ContiguousInner => match workers {
            1 => "serial-inner-scalar-cleanup",
            2 => "team2-inner-scalar-cleanup",
            4 => "team4-inner-scalar-cleanup",
            _ => "teamn-inner-scalar-cleanup",
        },
    }
}

pub(super) const fn elementwise_name(workers: u32, tail: TailStrategy) -> &'static str {
    let masked = matches!(tail, TailStrategy::MaskedEdge);
    match workers {
        0 | 1 if masked => "serial-masked-edge",
        0 | 1 => "serial-scalar-cleanup",
        2 if masked => "team2-masked-edge",
        2 => "team2-scalar-cleanup",
        4 if masked => "team4-masked-edge",
        4 => "team4-scalar-cleanup",
        _ if masked => "teamn-masked-edge",
        _ => "teamn-scalar-cleanup",
    }
}

pub(super) const fn reduction_name(workers: u32) -> &'static str {
    match workers {
        0 | 1 => "serial-reduction-tree",
        2 => "team2-reduction-tree",
        4 => "team4-reduction-tree",
        _ => "teamn-reduction-tree",
    }
}

pub(super) const fn matmul_name(isa: IsaLane, cost: CostBody) -> &'static str {
    let CostBody {
        workers,
        blocking,
        body,
    } = cost;
    if workers <= 1 {
        return serial_name(isa, blocking, body);
    }

    let dynamic = matches!(blocking.partition, PartitionMode::Dynamic);
    let packed = matches!(blocking.packing, PackingChoice::SharedPanel);
    match (workers, packed, dynamic) {
        (2, true, true) => "team2-mnk-packed-dynamic",
        (2, true, false) => "team2-mnk-packed-static",
        (2, false, _) => "team2-mnk-edge-tile",
        (4, true, true) => "team4-mnk-packed-dynamic",
        (4, true, false) => "team4-mnk-packed-static",
        (4, false, _) => "team4-mnk-edge-tile",
        (_, true, true) => "teamn-mnk-packed-dynamic",
        (_, true, false) => "teamn-mnk-packed-static",
        (_, false, _) => "teamn-mnk-edge-tile",
    }
}

const fn serial_name(isa: IsaLane, blocking: MatmulBlocking, body: MatmulBody) -> &'static str {
    match (isa, body, blocking.packing, blocking.mr, blocking.nr) {
        (IsaLane::Avx2, MatmulBody::Gemv, _, _, _) => "serial-mnk-avx2-gemv",
        (IsaLane::Avx2, MatmulBody::ShortM, _, _, _) => "serial-mnk-avx2-short-m",
        (IsaLane::Avx2, _, PackingChoice::SharedPanel, 6, 16) => "serial-mnk-avx2-6x16-packed",
        (IsaLane::Avx2, _, PackingChoice::Direct, 6, 16) => "serial-mnk-avx2-6x16-direct",
        (IsaLane::Avx2, _, PackingChoice::SharedPanel, 6, 8) => "serial-mnk-avx2-6x8-packed",
        (IsaLane::Avx2, _, PackingChoice::Direct, 6, 8) => "serial-mnk-avx2-6x8-direct",
        (IsaLane::Avx512, MatmulBody::Gemv, _, _, _) => "serial-mnk-avx512-gemv",
        (IsaLane::Avx512, MatmulBody::ShortM, _, _, _) => "serial-mnk-avx512-short-m",
        (IsaLane::Avx512, _, PackingChoice::SharedPanel, 14, 32) => {
            "serial-mnk-avx512-14x32-packed"
        }
        (IsaLane::Avx512, _, PackingChoice::SharedPanel, 14, 16) => {
            "serial-mnk-avx512-14x16-packed"
        }
        (IsaLane::Avx512, _, PackingChoice::SharedPanel, 6, 64) => "serial-mnk-avx512-6x64-packed",
        (IsaLane::Avx512, _, PackingChoice::Direct, _, _) => "serial-mnk-avx512-direct",
        _ => "serial-mnk-scalar-cleanup",
    }
}
