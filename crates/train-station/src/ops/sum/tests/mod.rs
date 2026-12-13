//! Sum identities, rank-1 values, the streaming combiner, signed-zero rounding, worker and layout agreement and strided reads.

pub(super) mod dtype;
pub(super) mod dtype_gradient;
pub(super) mod dtype_pair;

use crate::tensor::Tensor;

#[test]
fn sum_empty_identity_is_zero() {
    let out = Tensor::zeros(&[0, 3]).unwrap().sum().unwrap();
    assert_eq!(out.shape(), &[] as &[usize]);
    assert_eq!(out.to_vec::<f32>().unwrap(), vec![0.0]);
}

#[test]
fn sum_rank1_values() {
    let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let out = input.sum().unwrap();
    assert_eq!(out.shape(), &[] as &[usize]);
    assert_eq!(out.to_vec::<f32>().unwrap(), vec![6.0]);
}

#[test]
fn streaming_combiner_matches_direct_tree() {
    use crate::ops::shared::canonical::{
        block_spans, combine_block_sums, combine_planned, spans_cover, split_point,
    };

    fn direct(sums: &[f32], lo: usize, hi: usize) -> f32 {
        if hi - lo <= 1 {
            return if hi == lo { 0.0 } else { sums[lo] };
        }
        let mid = lo + split_point(hi - lo);
        direct(sums, lo, mid) + direct(sums, mid, hi)
    }

    for blocks in [0usize, 1, 2, 3, 5, 6, 7, 8, 15] {
        let sums: Vec<f32> = (0..blocks)
            .map(|index| match index {
                0 => 1.0e8,
                4 => -0.0,
                _ => index as f32 + 0.5,
            })
            .collect();

        let streamed = combine_block_sums(&sums);
        let tree = if blocks == 0 {
            0.0
        } else {
            direct(&sums, 0, blocks)
        };

        assert_eq!(streamed.to_bits(), tree.to_bits(), "m={blocks}");
        if blocks >= 2 {
            let exp = split_point(blocks).ilog2().saturating_sub(1);
            if spans_cover(blocks, 4, exp) {
                let (spans, count) = block_spans(blocks, 4, exp);
                let parts: Vec<(usize, usize, f32)> = spans[..count]
                    .iter()
                    .map(|span| {
                        (
                            span.lo,
                            span.hi,
                            combine_block_sums(&sums[span.lo..span.hi]),
                        )
                    })
                    .collect();

                assert_eq!(
                    combine_planned(blocks, &parts).to_bits(),
                    tree.to_bits(),
                    "parallel m={blocks}"
                );
            }
        }
    }
}

#[test]
fn singleton_negative_zero_follows_declared_rounding() {
    let input = Tensor::from_slice(&[f32::from_bits(0x8000_0000)]).unwrap();
    let bits = input.sum().unwrap().to_vec::<f32>().unwrap()[0].to_bits();
    assert_eq!(bits, 0);
}

/// The most workers a forced team schedule can use on this host: the executor's client grant,
/// capped at the physical core count.
fn worker_limit() -> usize {
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let granted = probe.cpu_executor().client_worker_limit(probe.cpu_client());
    let cores = probe
        .cpu_executor()
        .hardware()
        .physical_core_count()
        .map(|count| count as usize)
        .unwrap_or(granted);

    granted.min(cores)
}

#[test]
fn sum_workers_and_strided_layouts_match() {
    use crate::kernel::DispatchMode;
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    let values: Vec<f32> = (0..64 * 1024)
        .map(|index| ((index % 17) as f32 - 8.0) * 0.125)
        .collect();
    let mut base = values;
    base[100] = f32::from_bits(0x8000_0000);

    let packed = Tensor::from_slice(&base)
        .unwrap()
        .sum()
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0]
        .to_bits();

    let matrix = Tensor::from_iter(base.iter().copied(), &[64, 1024]).unwrap();
    let transposed = matrix.transpose(0, 1).unwrap();

    assert_eq!(
        transposed.sum().unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
        packed
    );

    let offset = Tensor::from_iter(
        std::iter::once(0.0).chain(base.iter().copied()),
        &[base.len() + 1],
    )
    .unwrap()
    .slice(0, crate::SliceRange::new(1, base.len() + 1))
    .unwrap();

    assert_eq!(
        offset.sum().unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
        packed
    );

    let limit = worker_limit();
    for (name, workers) in [
        ("serial-reduction-tree", 1u32),
        ("team2-reduction-tree", 2),
        ("team4-reduction-tree", 4),
    ] {
        if workers as usize > limit {
            continue;
        }

        for kernel in ["sum_cpu_scalar", "sum_cpu_sse", "sum_cpu_avx2"] {
            if kernel.ends_with("avx2") && !crate::ops::shared::simd::Isa::Avx2.host_available() {
                continue;
            }
            if kernel.ends_with("sse") && !crate::runtime::CpuFeatures::detect().sse2() {
                continue;
            }

            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .dispatch_mode(DispatchMode::force_schedule(
                    (kernel, "1.0.0"),
                    (name, workers),
                ))
                .build()
                .unwrap();

            runtime.enter(|| {
                let summed = Tensor::from_slice(&base).unwrap().sum().unwrap();
                let values = summed
                    .to_vec::<f32>()
                    .unwrap_or_else(|error| panic!("{kernel} {name}/{workers}: {error}"));
                let bits = values[0].to_bits();
                assert_eq!(bits, packed, "{kernel} {name}");
            });
        }
    }
}

/// Occupied slots `S_big, S2, S1` fold as `S_big + (S2 + S1)`; left to right
/// rounds `1e8 + 4 + 4` to `1e8`.
#[test]
fn partial_block_tail_matches_team_schedules() {
    use crate::kernel::DispatchMode;
    use crate::ops::shared::simd::Isa;
    use crate::runtime::{BuiltinCpuProvider, Runtime};
    let limit = worker_limit();
    for blocks in [7usize, 15, 39, 47, 71, 79] {
        let mut values = vec![0.0f32; blocks * 1024];
        values[0] = 1.0e8;
        values[(blocks - 3) * 1024] = 4.0;
        values[(blocks - 1) * 1024] = 4.0;

        let team = [
            (32, "team2-reduction-tree", 2u32),
            (64, "team4-reduction-tree", 4),
        ]
        .into_iter()
        .filter(|(least, _, workers)| blocks >= *least && *workers as usize <= limit);

        for (name, workers) in
            std::iter::once(("serial-reduction-tree", 1)).chain(team.map(|(_, n, w)| (n, w)))
        {
            for (kernel, isa) in [
                ("sum_cpu_scalar", None),
                ("sum_cpu_sse", Some(Isa::Sse)),
                ("sum_cpu_avx2", Some(Isa::Avx2)),
            ] {
                // ARM64 hosts have neither SSE nor AVX2.
                if !Isa::optional_available(isa) {
                    continue;
                }

                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_mode(DispatchMode::force_schedule(
                        (kernel, "1.0.0"),
                        (name, workers),
                    ))
                    .build()
                    .unwrap();

                let total = runtime.enter(|| {
                    Tensor::from_slice(&values)
                        .unwrap()
                        .sum()
                        .unwrap()
                        .to_vec::<f32>()
                });

                assert_eq!(
                    total.unwrap()[0].to_bits(),
                    100_000_008.0f32.to_bits(),
                    "m={blocks} {kernel} {name}"
                );
            }
        }
    }
}

#[test]
fn sum_strided_reads() {
    let input = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let transposed = input.transpose(0, 1).unwrap();
    let out = transposed.sum().unwrap();
    assert_eq!(out.shape(), &[] as &[usize]);
    assert_eq!(out.to_vec::<f32>().unwrap(), vec![10.0]);
}
