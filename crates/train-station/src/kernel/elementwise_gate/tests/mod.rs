use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{active, teams, with_elementwise_gate};
use crate::runtime::{CpuExecutionOptions, CpuThreading};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

const COUNTS: [usize; 8] = [8192, 8193, 16383, 16384, 16385, 32768, 65535, 65536];

#[test]
fn total_element_gates_cover_every_frozen_boundary_and_restore_nested_scopes() {
    assert!(!active());

    for threshold in [8192, 16384, 32768, 65536] {
        with_elementwise_gate(threshold, || {
            for count in COUNTS {
                for limit in [1, 2, 4] {
                    let expected = if count < threshold { 1 } else { limit };
                    assert_eq!(
                        teams((count, limit), [1].into_iter()).last(),
                        Some(expected)
                    );
                }
            }

            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    with_elementwise_gate(usize::MAX, || panic!("nested gate"));
                }))
                .is_err()
            );
            assert_eq!(teams((threshold, 4), [1].into_iter()).last(), Some(4));
        });
        assert!(!active());
    }

    assert_eq!(teams((65536, 4), [1, 2].into_iter()).last(), Some(2));
}

#[test]
fn gated_preference_retains_complete_smaller_grant_fallbacks_and_serial_geometry() {
    use crate::kernel::{
        ElementwiseSpec, IsaLane, LiveSpan, Proposal, bind_configuration, elementwise_candidates,
    };

    let spec = |numel, span| ElementwiseSpec {
        isa: IsaLane::Scalar,
        span,
        numel,
        worker_limit: 4,
        flops_per_element: 1,
        logical_bytes: numel as u64 * 12,
        issued_bytes: numel as u64 * 12,
        cache_bytes: numel as u64 * 12,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    };

    with_elementwise_gate(8192, || {
        let candidates = elementwise_candidates(spec(8192, LiveSpan::Packed));
        let preferred =
            crate::ops::shared::adjoint::schedule::prefer_schedule(candidates.as_slice());

        assert_eq!(preferred.workers(), 4);

        for grant in [1, 2, 4] {
            let (bound, _) =
                bind_configuration(preferred, candidates.as_slice(), (grant, None)).unwrap();
            assert_eq!(bound.workers() as usize, grant);
        }

        for (numel, span) in [(0, LiveSpan::Packed), (65536, LiveSpan::General)] {
            let candidates = elementwise_candidates(spec(numel, span));
            assert!(
                candidates
                    .as_slice()
                    .iter()
                    .all(|configuration| configuration.workers() == 1)
            );
        }
    });
}

fn runtime(permission: CpuThreading, workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(workers)
                .with_threading(permission),
        )
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn gated_forward_and_seeded_adjoint_preserve_bits_and_record_actual_admitted_teams() {
    for (permission, workers) in [
        (CpuThreading::CallerOnly, 1),
        (CpuThreading::HelpersAllowed, 1),
        (CpuThreading::HelpersAllowed, 2),
        (CpuThreading::HelpersAllowed, 4),
    ] {
        let runtime = runtime(permission, workers);

        runtime.enter(|| {
            for threshold in [8192, 16384, 32768, 65536] {
                for count in COUNTS {
                    runtime.clear_selected_paths();
                    runtime.without_selection_memo(|| {
                        with_elementwise_gate(threshold, || qualify(&runtime, count));
                    });

                    let expected = if count < threshold { 1 } else { workers };
                    let paths = runtime.selected_paths();
                    let add = paths.iter().find(|path| path.name.starts_with("add_cpu"));
                    assert_eq!(add.expect("forward Add selected").workers(), expected);
                    assert!(paths.iter().any(|path| {
                        path.name == "adjoint_pointwise_cpu" && path.workers() == expected
                    }));
                }
            }
        });
    }
}

fn qualify(runtime: &Runtime, count: usize) {
    let left_values: Vec<_> = (0..count).map(|index| (index % 17) as f32 / 16.0).collect();
    let right_values: Vec<_> = (0..count)
        .map(|index| ((index % 11) as f32 - 5.0) / 8.0)
        .collect();
    let seed_values: Vec<_> = (0..count)
        .map(|index| ((index % 7) as f32 - 3.0) / 8.0)
        .collect();

    let left = Tensor::from_slice(&left_values)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&right_values)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let sum = left.add(&right).unwrap();

    assert_eq!(
        sum.to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        left_values
            .iter()
            .zip(&right_values)
            .map(|(left, right)| (left + right).to_bits())
            .collect::<Vec<_>>()
    );

    // Div exercises the shared pointwise adjoint schedule; Add's equal-shape
    // derivative may legally return its cotangent without launching a body.
    let divisor = Tensor::from_iter(std::iter::repeat_n(2.0f32, count), &[count])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let product = left.div(&divisor).unwrap();

    product
        .backward_with(BackwardOptions::new().with_seed(Tensor::from_slice(&seed_values).unwrap()))
        .unwrap();

    for (gradient, expected) in [
        (
            left.grad().unwrap(),
            seed_values
                .iter()
                .map(|seed| (seed / 2.0).to_bits())
                .collect::<Vec<_>>(),
        ),
        (
            divisor.grad().unwrap(),
            left_values
                .iter()
                .zip(&seed_values)
                .map(|(value, seed)| (-seed * value / 4.0).to_bits())
                .collect::<Vec<_>>(),
        ),
    ] {
        assert_eq!(
            gradient
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            expected
        );
    }

    assert!(!runtime.selected_paths().is_empty());
}
