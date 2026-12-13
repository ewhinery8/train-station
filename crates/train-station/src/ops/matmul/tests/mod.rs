#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod across;
pub(super) mod int_tests;
#[cfg(feature = "parallel")]
pub(super) mod team;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod whole_tests;

use crate::error::ErrorKind;
use crate::tensor::Tensor;

#[test]
fn tile_teams_are_balanced_and_cover_every_job() {
    for jobs in 0..130 {
        for workers in [1, 2, 4] {
            let mut previous_end = 0;
            for rank in 0..workers {
                let (start, end) = super::kernels::cpu::partition_tiles(jobs, rank, workers);
                assert_eq!(start, previous_end);
                assert!(end - start == jobs / workers || end - start == jobs / workers + 1);
                previous_end = end;
            }
            assert_eq!(previous_end, jobs);
        }
    }
}

#[test]
fn matmul_scalar_operand_errors() {
    let scalar = Tensor::zeros(&[]).unwrap();
    let vector = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let error = match scalar.matmul(&vector) {
        Err(error) => error,
        Ok(_) => panic!("expected a shape error"),
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
    let error = match vector.matmul(&scalar) {
        Err(error) => error,
        Ok(_) => panic!("expected a shape error"),
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn matmul_empty_k_yields_zeros() {
    let left = Tensor::zeros(&[3, 0]).unwrap();
    let right = Tensor::zeros(&[0, 7]).unwrap();
    let out = left.matmul(&right).unwrap();
    assert_eq!(out.shape(), &[3, 7]);
    assert_eq!(out.to_vec::<f32>().unwrap(), vec![0.0; 21]);
}

#[test]
fn matmul_vector_vector_values() {
    let left = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let right = Tensor::from_slice(&[4.0f32, 5.0, 6.0]).unwrap();
    let out = left.matmul(&right).unwrap();
    assert_eq!(out.shape(), &[] as &[usize]);
    assert_eq!(out.to_vec::<f32>().unwrap(), vec![32.0]);
}

#[test]
fn matmul_vector_batched_matrix_values() {
    let left = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let right = Tensor::from_iter(
        [
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
        &[2, 2, 3],
    )
    .unwrap();
    let out = left.matmul(&right).unwrap();
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(
        out.to_vec::<f32>().unwrap(),
        vec![9.0, 12.0, 15.0, 27.0, 30.0, 33.0]
    );
}

#[test]
fn matmul_batched_matrix_vector_values() {
    let left = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]).unwrap();
    let right = Tensor::from_slice(&[1.0f32, 0.0]).unwrap();
    let out = left.matmul(&right).unwrap();
    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(out.to_vec::<f32>().unwrap(), vec![1.0, 3.0, 5.0, 7.0]);
}

#[test]
fn matmul_broadcast_batch_values() {
    let left_vals: Vec<f32> = (1..=30).map(|value| value as f32).collect();
    let right_vals: Vec<f32> = (1..=140).map(|value| value as f32).collect();
    let left = Tensor::from_iter(left_vals.clone(), &[2, 1, 3, 5]).unwrap();
    let right = Tensor::from_iter(right_vals.clone(), &[1, 4, 5, 7]).unwrap();
    let out = left.matmul(&right).unwrap();
    assert_eq!(out.shape(), &[2, 4, 3, 7]);
    assert_eq!(
        out.to_vec::<f32>().unwrap(),
        expected_broadcast_batch(&left_vals, &right_vals)
    );
}

#[test]
fn matmul_empty_batch_values() {
    let left = Tensor::zeros(&[0, 3, 5]).unwrap();
    let right = Tensor::ones(&[1, 5, 7]).unwrap();
    let out = left.matmul(&right).unwrap();
    assert_eq!(out.shape(), &[0, 3, 7]);
    assert_eq!(out.numel(), 0);
    assert!(out.to_vec::<f32>().unwrap().is_empty());
}

#[test]
fn matmul_unequal_k_errors() {
    let left = Tensor::zeros(&[2, 3]).unwrap();
    let right = Tensor::zeros(&[4, 5]).unwrap();
    let error = match left.matmul(&right) {
        Err(error) => error,
        Ok(_) => panic!("expected a shape error"),
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn matmul_strided_matrix_values() {
    let left = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let right = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let out = left.matmul(&right).unwrap();
    assert_eq!(out.shape(), &[3, 2]);
    assert_eq!(
        out.to_vec::<f32>().unwrap(),
        vec![13.0, 18.0, 17.0, 24.0, 21.0, 30.0]
    );
}

fn expected_broadcast_batch(left: &[f32], right: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; 2 * 4 * 3 * 7];
    for batch0 in 0..2 {
        for batch1 in 0..4 {
            for row in 0..3 {
                for col in 0..7 {
                    let mut total = 0.0;
                    for inner in 0..5 {
                        let left_index = (batch0 * 3 + row) * 5 + inner;
                        let right_index = (batch1 * 5 + inner) * 7 + col;
                        total += left[left_index] * right[right_index];
                    }
                    out[((batch0 * 4 + batch1) * 3 + row) * 7 + col] = total;
                }
            }
        }
    }
    out
}

#[test]
fn matmul_offset_transpose_and_negative_strides() {
    use crate::SliceRange;
    use crate::execution::Value;
    use crate::tensor::Layout;

    let storage = Tensor::from_iter((0..8).map(|value| value as f32), &[8]).unwrap();
    let left = storage
        .slice(0, SliceRange::new(1, 7))
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    let right = Tensor::from_iter((7..13).map(|value| value as f32), &[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    assert_eq!(
        left.matmul(&right).unwrap().to_vec::<f32>().unwrap(),
        [50., 68., 122., 167.]
    );
    let reversed = Tensor::from_value(Value::alias_layout(
        left.value(),
        Layout::with_offset_strides(&[2, 3], 24, &[-12, -4], 4).unwrap(),
    ));
    let right = Tensor::from_iter((1..7).map(|value| value as f32), &[3, 2]).unwrap();
    // Equivalent logical values to LibTorch flip; our fallback reads signed strides.
    assert_eq!(
        reversed.matmul(&right).unwrap().to_vec::<f32>().unwrap(),
        [41., 56., 14., 20.]
    );
}

#[test]
fn matmul_heap_batch_broadcast_and_vector_projection() {
    let left = Tensor::from_iter([1f32, 2., 3., 4.], &[2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2]).unwrap();
    let right = Tensor::from_iter(
        [5f32, 6., 7., 8., 9., 10.],
        &[1, 1, 1, 1, 1, 1, 1, 1, 3, 2, 1],
    )
    .unwrap();
    let output = left.matmul(&right).unwrap();
    assert_eq!(output.shape(), &[2, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1]);
    assert_eq!(
        output.to_vec::<f32>().unwrap(),
        [17., 23., 29., 39., 53., 67.]
    );
    let output = Tensor::from_slice(&[1f32, 2.])
        .unwrap()
        .matmul(&right)
        .unwrap();
    assert_eq!(output.shape(), &[1, 1, 1, 1, 1, 1, 1, 1, 3, 1]);
    assert_eq!(output.to_vec::<f32>().unwrap(), [17., 23., 29.]);
    let output = left
        .matmul(&Tensor::from_slice(&[5f32, 6.]).unwrap())
        .unwrap();
    assert_eq!(output.shape(), &[2, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(output.to_vec::<f32>().unwrap(), [17., 39.]);
}

#[test]
fn matmul_empty_vectors_and_incompatible_batches() {
    let empty = Tensor::zeros(&[0]).unwrap();
    let output = empty.matmul(&empty).unwrap();
    assert_eq!(output.shape(), &[] as &[usize]);
    assert_eq!(output.to_vec::<f32>().unwrap(), [0.]);
    let left = Tensor::zeros(&[2, 0, 3]).unwrap();
    let right = Tensor::zeros(&[3, 3, 0]).unwrap();
    // Invalid batch shapes must be rejected even when the result would be empty.
    assert!(matches!(left.matmul(&right), Err(error) if error.kind() == ErrorKind::Shape));
}

#[test]
fn force_serial_and_parallel_matmul_schedules() {
    use crate::kernel::{DispatchMode, FallbackReason};
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    let left_vals: Vec<f32> = (0..64).map(|value| (value % 5) as f32).collect();
    let right_vals: Vec<f32> = (0..64).map(|value| (value % 7) as f32).collect();
    let runtime = Runtime::builder()
        .dispatch_trace_limit(8)
        .dispatch_mode(DispatchMode::force_schedule(
            ("matmul_cpu_scalar", "1.0.0"),
            ("serial-mnk-scalar-cleanup", 1),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let left = Tensor::from_iter(left_vals.clone(), &[8, 8]).unwrap();
        let right = Tensor::from_iter(right_vals.clone(), &[8, 8]).unwrap();
        let _ = left.matmul(&right).unwrap().to_vec::<f32>().unwrap();
    });
    let path = runtime.selected_paths()[0];
    assert_eq!(path.configuration().name(), "serial-mnk-scalar-cleanup");
    assert_eq!(path.workers(), 1);
    assert_eq!(path.fallback(), FallbackReason::Force);
}

#[test]
fn rank_zero_matmul_uses_inline_batch_metadata() {
    let left = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let right = Tensor::from_slice(&[4.0f32, 5.0, 6.0]).unwrap();
    let out = left.matmul(&right).unwrap();
    assert_eq!(out.shape(), &[] as &[usize]);
    assert_eq!(out.to_vec::<f32>().unwrap(), [32.0]);
}

pub(super) fn host_runs_avx2() -> bool {
    let host = crate::runtime::CpuFeatures::detect();
    host.avx2() && host.fma()
}

pub(super) fn scalar_bits(shape: (usize, usize, usize), left: &[f32], right: &[f32]) -> Vec<f32> {
    use crate::kernel::DispatchMode;
    use crate::runtime::{BuiltinCpuProvider, Runtime};
    let (rows, k, columns) = shape;
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .dispatch_mode(DispatchMode::force_schedule(
            ("matmul_cpu_scalar", "1.0.0"),
            ("serial-mnk-scalar-cleanup", 1),
        ))
        .build()
        .expect("runtime");
    runtime.enter(|| {
        let left = Tensor::from_iter(left.to_vec(), &[rows, k]).expect("left");
        let right = Tensor::from_iter(right.to_vec(), &[k, columns]).expect("right");
        left.matmul(&right)
            .expect("scalar")
            .to_vec::<f32>()
            .expect("values")
    })
}

#[test]
fn avx2_gemv_short_m_and_direct_match_scalar_bodies() {
    use crate::kernel::DispatchMode;
    use crate::runtime::{BuiltinCpuProvider, Runtime};
    if !host_runs_avx2() {
        return;
    }
    let cases = [
        ("serial-mnk-avx2-gemv", (8, 32, 1)),
        ("serial-mnk-avx2-gemv", (256, 1024, 1)),
        ("serial-mnk-avx2-short-m", (4, 32, 32)),
        ("serial-mnk-avx2-6x16-direct", (32, 32, 32)),
    ];
    for (schedule, shape) in cases {
        let (rows, k, columns) = shape;
        let mut left: Vec<f32> = (0..rows * k)
            .map(|index| (index % 7) as f32 - 3.0)
            .collect();
        left[0] = -0.0;
        let right: Vec<f32> = (0..k * columns)
            .map(|index| (index % 5) as f32 * 0.5)
            .collect();
        let runtime = Runtime::builder()
            .dispatch_trace_limit(4)
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .dispatch_mode(DispatchMode::force_schedule(
                ("matmul_cpu_avx2", "1.0.0"),
                (schedule, 1),
            ))
            .build()
            .expect("runtime");
        let values = runtime.enter(|| {
            let left = Tensor::from_iter(left.clone(), &[rows, k]).expect("left");
            let right = Tensor::from_iter(right.clone(), &[k, columns]).expect("right");
            left.matmul(&right)
                .expect(schedule)
                .to_vec::<f32>()
                .expect("values")
        });
        let path = runtime.selected_paths()[0];
        assert_eq!(path.name, "matmul_cpu_avx2", "{schedule}");
        assert_eq!(path.configuration().name(), schedule);
        assert_eq!(values, scalar_bits(shape, &left, &right));
    }
}

#[test]
fn declared_scratch_equals_checked_out_bytes() {
    let (mc, kc, nc, workers) = (48u64, 64, 64, 4u32);
    let checked_out = (super::kernels::pack::pack_bytes((mc * kc * u64::from(workers)) as usize, 4)
        + super::kernels::pack::pack_bytes((kc * nc) as usize, 4)) as u64;
    let declared = crate::kernel::gemm_scratch_bytes_for((mc, kc, nc), (workers, 4));
    assert_eq!(declared, checked_out);
    let shared_b = super::kernels::pack::pack_bytes((kc * nc) as usize, 4) as u64;
    let per_worker_b =
        super::kernels::pack::pack_bytes((kc * nc * u64::from(workers)) as usize, 4) as u64;
    assert!(per_worker_b > shared_b);
}

#[test]
fn team_packs_b_once_per_kc() {
    use crate::kernel::DispatchMode;
    use crate::runtime::{BuiltinCpuProvider, Runtime};
    if !host_runs_avx2() {
        return;
    }
    let n = 128usize;
    let k = 32usize;
    let left_vals: Vec<f32> = (0..n * k).map(|index| (index % 3) as f32).collect();
    let right_vals: Vec<f32> = (0..k * n).map(|index| (index % 5) as f32).collect();
    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .dispatch_mode(DispatchMode::force_schedule(
            ("matmul_cpu_avx2", "1.0.0"),
            ("team2-mnk-packed-dynamic", 2),
        ))
        .build()
        .expect("runtime");
    if runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        < 2
    {
        return;
    }
    super::kernels::pack::begin_pack_count();
    let values = runtime.enter(|| {
        let left = Tensor::from_iter(left_vals.clone(), &[n, k]).expect("left");
        let right = Tensor::from_iter(right_vals.clone(), &[k, n]).expect("right");
        left.matmul(&right)
            .expect("team")
            .to_vec::<f32>()
            .expect("values")
    });
    let path = runtime.selected_paths()[0];
    assert_eq!(path.configuration().name(), "team2-mnk-packed-dynamic");
    let mc_tiles = n.div_ceil(path.tile_m() as usize);
    assert!(mc_tiles > 1, "tile_m {}", path.tile_m());
    let packed = super::kernels::pack::end_pack_count();
    assert_eq!(packed, k * n);
    assert!(packed < k * n * mc_tiles);
    assert_eq!(values, scalar_bits((n, k, n), &left_vals, &right_vals));
}

#[test]
fn gemv_short_m_and_direct_costs_name_the_simd_body() {
    use crate::kernel::{IsaLane, MatmulSpec, PackingChoice, Proposal, matmul_candidates};
    fn named(shape: (usize, usize, usize), name: &str) -> crate::kernel::KernelConfiguration {
        let (rows, columns, k) = shape;
        let spec = MatmulSpec {
            isa: IsaLane::Avx2,
            jobs: rows.max(1),
            worker_limit: 4,
            batch: 1,
            rows,
            columns,
            k,
            dtype_bytes: 4,
            blocked: true,
            l1_bytes: None,
            l2_bytes: None,
            l3_bytes: None,
            hybrid_or_unknown: true,
            proposal: Proposal::SEED,
            feed: crate::kernel::TileFeed::PerTile,
        };
        matmul_candidates(spec)
            .as_slice()
            .iter()
            .copied()
            .find(|item| item.identity().name() == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    }
    // A one-column product runs its lanes along K.
    let gemv = named((8, 1, 32), "serial-mnk-avx2-gemv");
    assert_eq!(
        (gemv.work().useful_lanes(), gemv.work().lane_width()),
        (8, 8)
    );
    assert_eq!(
        named((8, 1, 5), "serial-mnk-avx2-gemv")
            .work()
            .useful_lanes(),
        5
    );
    assert_eq!(
        named((4, 32, 32), "serial-mnk-avx2-short-m")
            .work()
            .useful_lanes(),
        8
    );
    let direct = named((32, 32, 32), "serial-mnk-avx2-6x16-direct");
    assert_eq!(direct.work().useful_lanes(), 8);
    assert_eq!(direct.packing(), PackingChoice::Direct);
}
