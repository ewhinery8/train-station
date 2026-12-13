//! Warm untracked public calls must not allocate invocation metadata or storage.

use std::sync::Arc;

use crate::runtime::{CpuExecutionOptions, CpuExecutor};
use crate::tests::Arm;
use crate::{Bool, BuiltinCpuProvider, Runtime, Tensor};

fn in_private_runtime(test: impl FnOnce(&Runtime)) {
    let executor = CpuExecutor::isolated(CpuExecutionOptions::new().with_max_workers(1))
        .expect("private executor");
    let runtime = Runtime::builder()
        .cpu_executor(Arc::new(executor))
        .install(BuiltinCpuProvider)
        .expect("install")
        .build()
        .expect("runtime");
    runtime.enter(|| test(&runtime));
}

fn assert_tiny_invocation(
    runtime: &Runtime,
    operation: impl Fn() -> Tensor,
    affinity_probes: usize,
) {
    let reference = operation().to_vec::<f32>().expect("reference");
    for _ in 0..2 {
        let warm = operation();
        warm.eval().expect("warm ready");
        drop(warm);
    }

    // Match Add's existing compensation for test-only procfs instrumentation.
    let probe = Arm::new();
    for _ in 0..affinity_probes {
        crate::runtime::note_numeric_affinity();
    }
    let instrumentation = probe.hits();
    drop(probe);

    let before = runtime.memory_stats();
    let probe = Arm::new();
    let output = operation();
    let constructed = probe.hits();
    output.eval().expect("eval");
    let realized = probe.hits();
    drop(output);
    let dropped = probe.hits();
    drop(probe);

    assert_eq!(constructed, 0, "construction");
    // Analytical selection holds a short `OperationKey` inline, so it allocates nothing.
    assert_eq!(realized - constructed, instrumentation, "evaluation");
    assert_eq!(dropped - realized, 0, "drop");
    assert_eq!(runtime.memory_stats(), before, "memory restored");

    let actual = operation().to_vec::<f32>().expect("values");
    assert_eq!(actual.len(), reference.len());
    for (actual, reference) in actual.into_iter().zip(reference) {
        assert_eq!(actual.to_bits(), reference.to_bits());
    }
}

#[test]
fn tiny_linear_counts_construction_realization_and_drop() {
    in_private_runtime(|runtime| {
        let input = Tensor::from_iter([1.0f32; 8], &[2, 4]).unwrap();
        let weight = Tensor::from_iter([0.5f32; 16], &[4, 4]).unwrap();
        let bias = Tensor::from_slice(&[0.25f32; 4]).unwrap();
        assert_tiny_invocation(runtime, || input.linear(&weight, Some(&bias)).unwrap(), 0);
    });
}

#[test]
fn tiny_softmax_counts_construction_realization_and_drop() {
    in_private_runtime(|runtime| {
        let input = Tensor::from_iter([1.0f32; 8], &[2, 4]).unwrap();
        assert_tiny_invocation(runtime, || input.softmax(-1).unwrap(), 0);
    });
}

#[test]
fn tiny_add_scalar_counts_construction_realization_and_drop() {
    in_private_runtime(|runtime| {
        let input = Tensor::from_slice(&[1.0f32; 8]).unwrap();
        assert_tiny_invocation(runtime, || input.add_scalar(0.5f32).unwrap(), 1);
    });
}

#[test]
fn tiny_where_cond_counts_construction_realization_and_drop() {
    in_private_runtime(|runtime| {
        let input = Tensor::from_slice(&[1.0f32; 8]).unwrap();
        let other = Tensor::from_slice(&[-0.0f32; 8]).unwrap();
        let condition = Tensor::from_slice(&[Bool::from_bool(true); 8]).unwrap();
        assert_tiny_invocation(runtime, || input.where_cond(&condition, &other).unwrap(), 0);
    });
}

#[test]
fn tiny_layer_norm_counts_construction_realization_and_drop() {
    in_private_runtime(|runtime| {
        let input = Tensor::from_iter([1.0f32; 8], &[2, 4]).unwrap();
        let weight = Tensor::from_slice(&[0.5f32; 4]).unwrap();
        let bias = Tensor::from_slice(&[0.25f32; 4]).unwrap();
        assert_tiny_invocation(
            runtime,
            || input.layer_norm(&[4], Some(&weight), Some(&bias)).unwrap(),
            0,
        );
    });
}
