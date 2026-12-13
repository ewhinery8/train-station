pub(super) mod scalar;

use crate::error::ErrorKind;
use crate::tensor::Tensor;
use crate::tests::Arm;

#[test]
fn add_broadcasts_trailing_dim() {
    let left = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let right = Tensor::from_slice(&[10.0f32, 20.0, 30.0]).unwrap();
    let out = left.add(&right).unwrap();
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(
        out.to_vec::<f32>().unwrap(),
        vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
    );
}

#[test]
fn add_shape_mismatch_errors() {
    let left = Tensor::zeros(&[2, 3]).unwrap();
    let right = Tensor::zeros(&[4]).unwrap();
    let error = match left.add(&right) {
        Err(error) => error,
        Ok(_) => panic!("expected a shape error"),
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn add_empty_axis_broadcasts_to_zero() {
    let left = Tensor::zeros(&[0, 3]).unwrap();
    let right = Tensor::ones(&[1, 3]).unwrap();
    let out = left.add(&right).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);
    assert!(out.to_vec::<f32>().unwrap().is_empty());
}

#[test]
fn view_add_inplace_leaves_base_values() {
    let base = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let mut view = base.transpose(0, 1).unwrap();
    let other = Tensor::from_iter([10.0f32, 20.0, 30.0, 40.0], &[2, 2]).unwrap();
    view.add_(&other).unwrap();
    assert_eq!(base.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn failed_add_inplace_preserves_target() {
    let mut target = Tensor::from_iter([1.0f32, 2.0, 3.0], &[1, 3]).unwrap();
    let original = target.to_vec::<f32>().unwrap();
    let other = Tensor::from_iter([10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0], &[2, 3]).unwrap();
    let error = match target.add_(&other) {
        Err(error) => error,
        Ok(()) => panic!("expected a shape error"),
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(target.to_vec::<f32>().unwrap(), original);
}

#[test]
fn force_serial_and_parallel_elementwise_schedules() {
    use crate::kernel::{DispatchMode, FallbackReason, IsaLane};
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    let data: Vec<f32> = (0..16).map(|value| value as f32).collect();
    let runtime = Runtime::builder()
        .dispatch_trace_limit(8)
        .dispatch_mode(DispatchMode::force_schedule(
            ("add_cpu_scalar", "1.0.0"),
            ("serial-scalar-cleanup", 1),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let left = Tensor::from_slice(&data).unwrap();
        let right = Tensor::from_slice(&data).unwrap();
        let out = left.add(&right).unwrap();
        assert_eq!(
            out.to_vec::<f32>().unwrap(),
            data.iter().map(|value| value + value).collect::<Vec<_>>()
        );
    });
    let path = runtime.selected_paths()[0];
    assert_eq!(path.name, "add_cpu_scalar");
    assert_eq!(path.configuration().name(), "serial-scalar-cleanup");
    assert_eq!(path.workers(), 1);
    assert_eq!(path.isa(), IsaLane::Scalar);
    assert_eq!(path.fallback(), FallbackReason::Force);

    let runtime = Runtime::builder()
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let left = Tensor::from_iter(data.clone(), &[4, 4])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let right = Tensor::from_iter(data.clone(), &[4, 4])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let _ = left.add(&right).unwrap().to_vec::<f32>().unwrap();
    });
    let path = runtime.selected_paths()[0];
    assert_eq!(path.workers(), 1);
    assert!(path.estimated_bytes() > 0 || !path.bandwidth_known());
}

#[test]
fn tiny_invocation_counts_construction_realization_and_drop() {
    use crate::runtime::{CpuExecutionOptions, CpuExecutor};
    use crate::{BuiltinCpuProvider, Runtime};
    let executor = CpuExecutor::isolated(CpuExecutionOptions::new().with_max_workers(1))
        .expect("private executor");
    let runtime = Runtime::builder()
        .cpu_executor(std::sync::Arc::new(executor))
        .install(BuiltinCpuProvider)
        .expect("install")
        .build()
        .expect("runtime");
    runtime.enter(|| {
        let left = Tensor::from_slice(&[1.0f32; 8]).expect("left");
        let right = Tensor::from_slice(&[2.0f32; 8]).expect("right");
        let warm = left.add(&right).expect("warm");
        warm.eval().expect("ready");
        drop(warm);
        // The test-only numeric-affinity probe reads procfs; production does not.
        let probe = Arm::new();
        crate::runtime::note_numeric_affinity();
        let probe_allocations = probe.hits();
        drop(probe);
        let before = runtime.memory_stats();
        let arm = Arm::new();
        let output = left.add(&right).expect("add");
        let constructed = arm.hits();
        output.eval().expect("eval");
        let realized = arm.hits();
        drop(output);
        let dropped = arm.hits();
        drop(arm);
        assert_eq!(
            constructed, 0,
            "warm ready inputs reuse inline inference and parked shells"
        );
        assert_eq!(
            realized - constructed,
            probe_allocations,
            "no escaping storage Arc"
        );
        assert_eq!(dropped - realized, 0, "completed inputs already released");
        assert_eq!(
            runtime.memory_stats(),
            before,
            "live and cached bytes restored"
        );
    });
}
