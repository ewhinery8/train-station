//! Portable incumbents and force-only native-width integer SIMD candidates.

use train_station::kernel::Kernel;
use train_station::kernels::{
    AbsIntCpuAvx2Kernel, AbsIntCpuPortableKernel, AbsIntCpuSseKernel, ClampIntCpuAvx2Kernel,
    ClampIntCpuPortableKernel, ClampIntCpuSseKernel, MaximumIntCpuAvx2Kernel,
    MaximumIntCpuPortableKernel, MaximumIntCpuSseKernel, MinimumIntCpuAvx2Kernel,
    MinimumIntCpuPortableKernel, MinimumIntCpuSseKernel, NegIntCpuAvx2Kernel,
    NegIntCpuPortableKernel, NegIntCpuSseKernel, ReluIntCpuAvx2Kernel, ReluIntCpuPortableKernel,
    ReluIntCpuSseKernel, SignIntCpuAvx2Kernel, SignIntCpuPortableKernel, SignIntCpuSseKernel,
    SquareIntCpuAvx2Kernel, SquareIntCpuPortableKernel, SquareIntCpuSseKernel,
};
use train_station::ops::ClampBounds;

use super::{Call, Probe, probe_with, row};

/// Bounds are applied by the body; exact integral bounds retain the integer call domain.
fn probe_clamp<K: Kernel<Attributes = ClampBounds> + Default>(
    call: &Call,
    limit: u32,
) -> (bool, Vec<(String, u32)>) {
    probe_with::<K>(&ClampBounds::new(0i64, 1i64), call, limit)
}

pub(super) fn probes(family: &str) -> Option<Vec<(&'static str, Probe)>> {
    Some(match family {
        "abs_int" => vec![
            row::<AbsIntCpuPortableKernel>("abs_int_cpu_portable"),
            row::<AbsIntCpuSseKernel>("abs_int_cpu_sse"),
            row::<AbsIntCpuAvx2Kernel>("abs_int_cpu_avx2"),
        ],
        "neg_int" => vec![
            row::<NegIntCpuPortableKernel>("neg_int_cpu_portable"),
            row::<NegIntCpuSseKernel>("neg_int_cpu_sse"),
            row::<NegIntCpuAvx2Kernel>("neg_int_cpu_avx2"),
        ],
        "sign_int" => vec![
            row::<SignIntCpuPortableKernel>("sign_int_cpu_portable"),
            row::<SignIntCpuSseKernel>("sign_int_cpu_sse"),
            row::<SignIntCpuAvx2Kernel>("sign_int_cpu_avx2"),
        ],
        "square_int" => vec![
            row::<SquareIntCpuPortableKernel>("square_int_cpu_portable"),
            row::<SquareIntCpuSseKernel>("square_int_cpu_sse"),
            row::<SquareIntCpuAvx2Kernel>("square_int_cpu_avx2"),
        ],
        "relu_int" => vec![
            row::<ReluIntCpuPortableKernel>("relu_int_cpu_portable"),
            row::<ReluIntCpuSseKernel>("relu_int_cpu_sse"),
            row::<ReluIntCpuAvx2Kernel>("relu_int_cpu_avx2"),
        ],
        "clamp_int" => vec![
            (
                "clamp_int_cpu_portable",
                probe_clamp::<ClampIntCpuPortableKernel> as Probe,
            ),
            (
                "clamp_int_cpu_sse",
                probe_clamp::<ClampIntCpuSseKernel> as Probe,
            ),
            (
                "clamp_int_cpu_avx2",
                probe_clamp::<ClampIntCpuAvx2Kernel> as Probe,
            ),
        ],
        "maximum_int" => vec![
            row::<MaximumIntCpuPortableKernel>("maximum_int_cpu_portable"),
            row::<MaximumIntCpuSseKernel>("maximum_int_cpu_sse"),
            row::<MaximumIntCpuAvx2Kernel>("maximum_int_cpu_avx2"),
        ],
        "minimum_int" => vec![
            row::<MinimumIntCpuPortableKernel>("minimum_int_cpu_portable"),
            row::<MinimumIntCpuSseKernel>("minimum_int_cpu_sse"),
            row::<MinimumIntCpuAvx2Kernel>("minimum_int_cpu_avx2"),
        ],
        _ => return None,
    })
}
