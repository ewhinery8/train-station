use std::sync::Arc;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::support::*;
use crate::runtime::tests::support::builtin_runtime;
#[cfg(feature = "parallel")]
use crate::runtime::tests::support::isolate_quiet_process;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, CpuExecutor, Runtime};

#[test]
fn forced_team_schedules_run_on_shared_executor() {
    const PROBE: &str = "sched76";
    const EXACT: &str =
        "runtime::tests::executor_tests::teams::forced_team_schedules_run_on_shared_executor";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, None);
        return;
    }
    use crate::kernel::{DispatchMode, ELEMENTWISE_GRAIN};
    use crate::tensor::Tensor;

    let n = ELEMENTWISE_GRAIN * 4;
    let values: Vec<f32> = (0..n).map(|value| (value % 17) as f32).collect();
    let expected: Vec<f32> = values.iter().map(|value| value + value).collect();

    let runtime = Runtime::builder()
        .dispatch_trace_limit(8)
        .dispatch_mode(DispatchMode::force_schedule(
            ("add_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime");

    if runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        < 2
    {
        return;
    }

    runtime.enter(|| {
        let left = Tensor::from_slice(&values).expect("left");
        let right = Tensor::from_slice(&values).expect("right");
        let out = left.add(&right).expect("add");
        assert_eq!(out.to_vec::<f32>().expect("values"), expected);
    });

    let path = runtime.selected_paths()[0];
    assert_eq!(path.configuration().name(), "team2-scalar-cleanup");
    assert_eq!(path.workers(), 2);

    let n = 128;
    let left_vals: Vec<f32> = (0..n * n).map(|value| (value % 5) as f32).collect();
    let right_vals: Vec<f32> = (0..n * n).map(|value| (value % 7) as f32).collect();

    let runtime = Runtime::builder()
        .dispatch_trace_limit(8)
        .dispatch_mode(DispatchMode::force_schedule(
            ("matmul_cpu_scalar", "1.0.0"),
            ("team2-mnk-edge-tile", 2),
        ))
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime");

    runtime.enter(|| {
        let left = Tensor::from_iter(left_vals, &[n, n]).expect("left");
        let right = Tensor::from_iter(right_vals, &[n, n]).expect("right");
        let _ = left
            .matmul(&right)
            .expect("matmul")
            .to_vec::<f32>()
            .expect("values");
    });

    let path = runtime.selected_paths()[0];
    assert_eq!(path.configuration().name(), "team2-mnk-edge-tile");
    assert_eq!(path.workers(), 2);
    assert_eq!(path.tile_m(), 32);
}

#[test]
#[cfg(feature = "parallel")]
fn reduce_then_grow_completes() {
    // Needs the whole process capacity: another test's persistent shared worker would
    // shrink it under a four-CPU view, so run in a fresh process.
    #[cfg(feature = "parallel")]
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_TEAMS_REDUCE_GROW",
        "runtime::tests::executor_tests::teams::reduce_then_grow_completes",
    ) {
        return;
    }
    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );

    exec.scoped(2, |grant| grant.run(|_| {}).expect("prime"))
        .expect("prime");

    exec.set_capacity(1).expect("reduce");
    exec.set_capacity(2).expect("grow");

    deadline(3_000, {
        let exec = Arc::clone(&exec);
        move || {
            exec.scoped(2, |grant| {
                assert_eq!(grant.team_size(), 2);
                grant.run(|_| {}).expect("regrown")
            })
            .expect("after grow")
        }
    });
}

#[test]
fn thirty_two_default_runtimes_register() {
    const PROBE: &str = "owners32";
    const EXACT: &str =
        "runtime::tests::executor_tests::teams::thirty_two_default_runtimes_register";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, None);
        return;
    }
    let mut runtimes = Vec::new();

    for _ in 0..40 {
        runtimes.push(builtin_runtime());
    }

    assert_eq!(runtimes.len(), 40);
}

#[test]
fn restricted_constructor_does_not_freeze_process_cap() {
    const PROBE: &str = "capfreeze";
    const EXACT: &str =
        "runtime::tests::executor_tests::teams::restricted_constructor_does_not_freeze_process_cap";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1"));
        return;
    }
    let profile = crate::runtime::HardwareProfile::detect();
    if !profile.cpu_ids_known() || !profile.allowed_cpus().contains(&0) {
        return;
    }

    drop(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_allowed_cpus(&[0]))
            .expect("restricted"),
    );

    let default = CpuExecutor::process_default().expect("default");
    assert!(
        default.worker_capacity() >= 2 || CpuExecutor::process_capacity() >= 2,
        "capacity={} process={}",
        default.worker_capacity(),
        CpuExecutor::process_capacity()
    );
}

#[test]
#[cfg(feature = "parallel")]
fn disjoint_teams_run_together() {
    if isolate_quiet_process(
        "TS_TEAMS_DISJOINT",
        "runtime::tests::executor_tests::teams::disjoint_teams_run_together",
    ) {
        return;
    }
    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor"),
    );
    // Two disjoint teams of two need four workers, which a three-core host does not grant.
    if CpuExecutor::process_capacity() < 4 {
        return;
    }

    let barrier = Arc::new(std::sync::Barrier::new(4));
    let teams = Arc::new(AtomicUsize::new(0));

    deadline(3_000, {
        let exec = Arc::clone(&exec);
        let barrier = Arc::clone(&barrier);
        let teams = Arc::clone(&teams);
        move || {
            thread::scope(|scope| {
                for _ in 0..2 {
                    let exec = Arc::clone(&exec);
                    let barrier = Arc::clone(&barrier);
                    let teams = Arc::clone(&teams);
                    scope.spawn(move || {
                        exec.scoped(2, |grant| {
                            assert_eq!(grant.team_size(), 2);
                            teams.fetch_add(1, Ordering::AcqRel);
                            grant
                                .run(|_| {
                                    barrier.wait();
                                })
                                .expect("team")
                        })
                        .expect("scoped");
                    });
                }
            });
        }
    });

    assert_eq!(teams.load(Ordering::Acquire), 2);
}

#[test]
fn waiter_publication_reuse_and_teardown() {
    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1)).expect("executor"),
    );

    deadline(3_000, {
        let exec = Arc::clone(&exec);
        move || {
            thread::scope(|scope| {
                for _ in 0..16 {
                    let exec = Arc::clone(&exec);
                    scope.spawn(move || {
                        exec.scoped(1, |grant| grant.run(|_| {}).expect("wait"))
                            .expect("scoped");
                    });
                }
            });
        }
    });
}
