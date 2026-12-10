//! X8 qualification of the incumbent; no additional VJP family is admitted.
//!
//! The consuming graph is `((square(x) * scale + bias) - shift) / divisor`.
//! Count actual pending admissions and the Square callback boundary, rather than assuming
//! every eligible callback emits deferred work. Saved payloads below are logical bytes,
//! not deduplicated backing capacity or peak runtime memory.
//!
//! B1–B5 own the future experiment: repeat this graph at lengths 17, 1023, 1024, 1025
//! and 1_048_576, with a nonunit seed and matched caller-only CPU resources. Compare
//! completed backward through publication and teardown, eager versus a separately audited
//! Square candidate, using the existing paired release harness and separate peak-memory runs.
//! Include retained/repeated backward and the failed-cotangent control. Extending eligibility
//! requires replicated material time and storage savings without an incumbent regression.
//! Square currently uses a direct eager adjoint, so changing its gate alone proves no saving.

use crate::gradtrack::backhaul::{AirBrake, Backhaul};
use crate::gradtrack::{DifferentiationVTable, GradientOptions, dark_territory};
use crate::ops::{Add, Div, Matmul, Mul, Square, Sub, Sum};
use crate::{BuiltinCpuProvider, CpuExecutionOptions, CpuExecutor, CpuThreading, Runtime, Tensor};

#[test]
fn deferred_eligibility_stays_with_the_four_audited_callbacks() {
    for rule in [
        DifferentiationVTable::of::<Add>(),
        DifferentiationVTable::of::<Mul>(),
        DifferentiationVTable::of::<Sub>(),
        DifferentiationVTable::of::<Div>(),
    ] {
        assert!((rule.can_defer)());
        assert!(rule.requested_vjp.is_some());
    }

    for rule in [
        DifferentiationVTable::of::<Square>(),
        DifferentiationVTable::of::<Matmul>(),
        DifferentiationVTable::of::<Sum>(),
        DifferentiationVTable::view(),
    ] {
        assert!(!(rule.can_defer)());
    }
}

#[test]
fn tracked_arithmetic_consumers_qualify_the_square_flush_boundary() {
    let options = CpuExecutionOptions::new()
        .with_max_workers(1)
        .with_threading(CpuThreading::CallerOnly);
    let runtime = Runtime::builder()
        .cpu_executor(std::sync::Arc::new(
            CpuExecutor::try_new(options.clone()).unwrap(),
        ))
        .cpu_execution(options)
        .dispatch_trace_limit(32)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for length in [17, 1023, 1024, 1025] {
            qualify_consuming_graph(&runtime, length);
        }
    });
}

#[allow(clippy::print_stdout)]
fn qualify_consuming_graph(runtime: &Runtime, length: usize) {
    let values: Vec<_> = (0..length).map(|index| (index % 5) as f32 - 2.0).collect();
    let seeds: Vec<_> = (0..length).map(|index| (index % 7) as f32 - 3.0).collect();
    let leaf = Tensor::from_slice(&values)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let square = leaf.square().unwrap();
    square.retain_grad().unwrap();
    let scale = Tensor::from_iter(std::iter::repeat_n(2.0f32, length), &[length]).unwrap();
    let divisor = Tensor::from_iter(std::iter::repeat_n(4.0f32, length), &[length]).unwrap();
    let output = square
        .mul(&scale)
        .unwrap()
        .add(&Tensor::ones(&[length]).unwrap())
        .unwrap()
        .sub(&Tensor::from_iter(std::iter::repeat_n(3.0f32, length), &[length]).unwrap())
        .unwrap()
        .div(&divisor)
        .unwrap();
    output.eval().unwrap();
    let seed = Tensor::from_slice(&seeds).unwrap();

    // The functional first-order path evaluates each contribution and retains the primal saves.
    let eager = Tensor::gradients(
        &[&output],
        &[&leaf],
        GradientOptions {
            seeds: Some(vec![seed.clone()]),
            create_graph: false,
        },
    )
    .unwrap()
    .remove(0)
    .unwrap()
    .to_vec::<f32>()
    .unwrap();
    assert!(leaf.grad().is_none() && square.grad().is_none());
    runtime.clear_selected_paths();

    dark_territory(|| {
        let _brake = AirBrake::engage(runtime).unwrap();
        let track = output.track().unwrap();
        let mut pass = Backhaul::discover(&[track], false, false).unwrap();
        // No new tape is recorded in this pass: initial logical saves are its peak.
        let saved_peak_bytes: usize = pass
            .nodes
            .values()
            .map(|work| work.node.saved_payload_bytes())
            .sum();

        assert_eq!(saved_peak_bytes, 3 * length * size_of::<f32>());
        pass.deposit(track, seed).unwrap();
        pass.apply().unwrap();

        assert_eq!(pass.deferred.admission_count, usize::from(length >= 1024));
        assert_eq!(
            pass.deferred.flush_count, 1,
            "only Square crosses a callback boundary"
        );
        assert!(
            pass.nodes
                .values()
                .all(|work| work.node.saved_payload_bytes() == 0)
        );
        assert!(leaf.grad().is_none() && square.grad().is_none());
        pass.commit().unwrap();

        println!(
            "x8_incumbent\tlength={length}\tadmissions={}\tflushes={}\tflush=before_square_vjp\tlogical_saved_peak_bytes={saved_peak_bytes}\tdispatches={}",
            pass.deferred.admission_count,
            pass.deferred.flush_count,
            runtime.selected_paths().len(),
        );
    });

    let expected: Vec<_> = values
        .iter()
        .zip(&seeds)
        .map(|(value, seed)| value * seed)
        .collect();
    let gradient = leaf.grad().unwrap().to_vec::<f32>().unwrap();

    assert_eq!(gradient, expected);
    assert_eq!(gradient, eager);
    let retained: Vec<_> = seeds.iter().map(|seed| seed * 0.5).collect();
    assert_eq!(square.grad().unwrap().to_vec::<f32>().unwrap(), retained);
}
