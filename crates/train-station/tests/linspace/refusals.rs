//! Nonfinite endpoints and the layout limit are refused at the call, the output is a detached
//! rank-1 F32 tensor, and large counts are bit identical across worker budgets.
use train_station::runtime::CpuExecutionOptions;
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor};

use super::{bits, definition, of};

#[test]
fn nonfinite_endpoints_are_shape_errors_at_every_count() {
    for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for steps in [0, 1, 2, 3, 1000] {
            for (start, end) in [(bad, 1.0), (1.0, bad), (bad, bad), (bad, f32::NAN)] {
                let error = Tensor::linspace(start, end, steps).err().unwrap();
                assert_eq!(error.kind(), ErrorKind::Shape, "{start} {end} {steps}");
            }
        }
    }
}

#[test]
fn counts_beyond_the_layout_limit_are_layout_errors() {
    for steps in [
        usize::MAX,
        usize::MAX - 1,
        usize::MAX / 2 + 1,
        usize::MAX / 4 + 1,
    ] {
        let error = Tensor::linspace(-1.0, 1.0, steps).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Layout, "{steps}");
        let error = Tensor::linspace(0.0, 0.0, steps).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Layout, "{steps}");
    }

    // The endpoint check comes first: a nonfinite endpoint with an impossible count is Shape.
    let error = Tensor::linspace(f32::NAN, 1.0, usize::MAX).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn output_is_a_detached_contiguous_rank_one_f32_tensor() {
    for steps in [0usize, 1, 2, 5, 4097] {
        let tensor = Tensor::linspace(-1.0, 1.0, steps).unwrap();
        assert_eq!(tensor.shape(), [steps]);
        assert_eq!(tensor.numel(), steps);
        assert_eq!(tensor.dtype(), &F32_DTYPE);
        assert!(tensor.layout().is_contiguous());
        assert!(tensor.grad().is_none());
        assert!(tensor.retain_grad().is_err());
    }
}

fn lanes(workers: u32, (start, end, steps): (f32, f32, usize)) -> Vec<u32> {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| bits(start, end, steps))
}

#[test]
fn large_counts_are_bitwise_identical_across_worker_budgets_and_the_definition() {
    for (start, end, steps) in [
        (-1.0f32, 1.0f32, 66_049usize),
        (0.1, 0.3, 1_000_001),
        (1.0e9, -1.0e9, 300_001),
        (-f32::MAX, f32::MAX, 200_001),
        (-0.0, 0.0, 100_003),
    ] {
        let single = lanes(1, (start, end, steps));
        assert_eq!(single.len(), steps);
        assert_eq!(
            lanes(2, (start, end, steps)),
            single,
            "{start} {end} {steps} x2"
        );
        assert_eq!(
            lanes(4, (start, end, steps)),
            single,
            "{start} {end} {steps} x4"
        );
        assert_eq!(
            single,
            of(&definition(start, end, steps)),
            "{start} {end} {steps}"
        );
    }
}
