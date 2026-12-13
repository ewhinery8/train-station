use crate::Tensor;

use super::support::builtin_runtime;
#[cfg(feature = "parallel")]
use super::support::isolate_quiet_process;
#[test]
fn simultaneous_owners_share_executor() {
    use std::sync::Arc;

    use crate::runtime::{CpuExecutionOptions, CpuExecutor};

    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );

    std::thread::scope(|scope| {
        for _ in 0..2 {
            let exec = Arc::clone(&exec);
            scope.spawn(move || {
                let runtime = crate::runtime::Runtime::builder()
                    .install(crate::runtime::BuiltinCpuProvider)
                    .expect("builtin")
                    .cpu_executor(exec)
                    .build()
                    .expect("owner");
                runtime.enter(|| {
                    runtime
                        .cpu_executor()
                        .scoped(2, |grant| grant.run(|_| {}).expect("ranked"))
                        .expect("scoped");

                    let value = Tensor::from_slice(&[1.0f32, 2.0]).expect("tensor");
                    assert_eq!(value.to_vec::<f32>().expect("eval"), [1.0, 2.0]);
                });
            });
        }
    });
}

#[test]
fn serial_ops_still_run_on_owner() {
    let runtime = builtin_runtime();
    runtime.enter(|| {
        let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
        let right = Tensor::from_slice(&[3.0f32, 4.0]).expect("right");
        let output = left.add(&right).expect("add");
        assert_eq!(output.to_vec::<f32>().expect("values"), [4.0, 6.0]);
    });
}

#[test]
fn nested_scoped_from_worker_completes() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::runtime::{CpuExecutionOptions, CpuExecutor};

    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );
    let nested_team = Arc::new(AtomicUsize::new(0));
    let nested_rank = Arc::new(AtomicUsize::new(99));
    let (send, recv) = std::sync::mpsc::channel();

    let worker = {
        let exec = Arc::clone(&exec);
        let nested_team = Arc::clone(&nested_team);
        let nested_rank = Arc::clone(&nested_rank);
        std::thread::spawn(move || {
            exec.scoped(2, |outer| {
                outer
                    .run(|_| {
                        let call = crate::kernel::KernelCall::new(
                            &[],
                            &mut [],
                            crate::operation::Numerics::STRICT,
                        );
                        call.run_ranked(1, |rank| assert_eq!(rank, 0))
                            .expect("nested kernel rank is local to its one-worker team");
                        assert!(call.run_ranked(0, |_| panic!("empty team ran")).is_err());
                        exec.scoped(1, |inner| {
                            nested_team.store(inner.team_size(), Ordering::Release);
                            inner
                                .run(|rank| nested_rank.store(rank, Ordering::Release))
                                .expect("inner run")
                        })
                        .expect("inner scoped")
                    })
                    .expect("outer run")
            })
            .expect("outer scoped");
            send.send(()).expect("done");
        })
    };

    recv.recv_timeout(std::time::Duration::from_secs(3))
        .expect("nested worker");
    worker.join().expect("join");

    assert_eq!(nested_team.load(Ordering::Acquire), 1);
    assert_eq!(nested_rank.load(Ordering::Acquire), 0);
}

#[test]
#[cfg(feature = "parallel")]
fn exact_team_reentry_is_local_from_every_outer_rank() {
    if isolate_quiet_process(
        "TS_SCOPE_REENTRY",
        "runtime::tests::executor_scope::exact_team_reentry_is_local_from_every_outer_rank",
    ) {
        return;
    }

    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use crate::runtime::{ClientId, CpuExecutionOptions, CpuExecutor};

    let exec =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor");

    // A three-core host grants no team of four.
    let limit = CpuExecutor::process_capacity();
    for parent in [2usize, 3, 4].into_iter().filter(|&parent| parent <= limit) {
        let seen_outers = AtomicUsize::new(0);
        let wrote = AtomicBool::new(false);
        exec.scoped(parent, |grant| {
            grant
                .run(|outer| {
                    seen_outers.fetch_or(1 << outer, Ordering::Relaxed);
                    let call = crate::kernel::KernelCall::new(
                        &[],
                        &mut [],
                        crate::operation::Numerics::STRICT,
                    );
                    call.run_ranked(1, |rank| assert_eq!(rank, 0, "outer {outer}"))
                        .expect("kernel local rank");
                    assert!(
                        call.run_ranked(0, |_| wrote.store(true, Ordering::Relaxed))
                            .is_err()
                    );
                    assert!(
                        call.run_ranked(2, |_| wrote.store(true, Ordering::Relaxed))
                            .is_err()
                    );
                    // Reenter through the safe executor API; each worker owns its
                    // inline grant. Sharing the owner's grant would race its Cells.
                    exec.scoped(1, |inner| {
                        let serial = inner.exact_team(ClientId::HOME, 1).expect("serial");
                        serial
                            .run(|local| assert_eq!(local, 0, "outer {outer}"))
                            .expect("team local rank");
                        assert!(serial.exact_team(ClientId::HOME, 2).is_err());
                        let current = std::thread::current().id();
                        assert_eq!(
                            serial
                                .place_serial(|| std::thread::current().id())
                                .expect("inline"),
                            current
                        );
                    })
                    .expect("worker-local scope");
                })
                .expect("parent ranks");
        })
        .expect("scoped");

        assert_eq!(seen_outers.load(Ordering::Relaxed), (1usize << parent) - 1);
        assert!(!wrote.load(Ordering::Relaxed));
    }
}

#[test]
#[cfg(feature = "parallel")]
fn sibling_exact_teams_reject_writes_before_launch() {
    if isolate_quiet_process(
        "TS_SCOPE_SIBLING",
        "runtime::tests::executor_scope::sibling_exact_teams_reject_writes_before_launch",
    ) {
        return;
    }

    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::runtime::{ClientId, CpuExecutionOptions, CpuExecutor};

    let exec =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor");
    let wrote = AtomicBool::new(false);

    exec.scoped(4, |grant| {
        let left = grant.exact_team(ClientId::HOME, 2).expect("left");
        let right = grant.exact_team(ClientId::HOME, 1).expect("right");
        assert!(grant.exact_team(ClientId::HOME, 5).is_err());
        left.run(|rank| assert!(rank < 2)).expect("left");
        right.run(|rank| assert_eq!(rank, 0)).expect("right");
        let call = crate::kernel::KernelCall::new(&[], &mut [], crate::operation::Numerics::STRICT)
            .with_grant(&left);
        assert!(
            call.run_ranked(0, |_| wrote.store(true, Ordering::Relaxed))
                .is_err()
        );
        assert!(
            call.run_ranked(3, |_| wrote.store(true, Ordering::Relaxed))
                .is_err()
        );
        assert!(!wrote.load(Ordering::Relaxed));
    })
    .expect("siblings");
}

#[test]
#[cfg(feature = "parallel")]
fn restricted_serial_job_uses_requested_cpu() {
    use crate::runtime::{CpuExecutionOptions, Runtime};

    let profile = crate::runtime::HardwareProfile::detect();

    if !profile.cpu_ids_known() || !profile.allowed_cpus().contains(&1) {
        return;
    }

    let runtime = Runtime::builder()
        .install(crate::runtime::BuiltinCpuProvider)
        .expect("builtin")
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_affinity(crate::runtime::AffinityPolicy::Automatic)
                .with_allowed_cpus(&[1]),
        )
        .build()
        .expect("restricted");

    runtime.enter(|| {
        runtime
            .cpu_executor()
            .scoped_with(
                crate::runtime::AdmissionRequest::new(
                    runtime.cpu_client(),
                    1,
                    crate::runtime::AdmissionPriority::Production,
                ),
                |grant| {
                    grant
                        .run(|_| {
                            let status = std::fs::read_to_string("/proc/thread-self/status")
                                .expect("status");
                            let line = status
                                .lines()
                                .find(|line| line.starts_with("Cpus_allowed_list:"))
                                .expect("allowed list");
                            let list = line.split(':').nth(1).expect("value").trim();
                            assert!(
                                list == "1" || list.ends_with(",1") || list.contains("1"),
                                "{list}"
                            );
                            assert!(!list.contains("0-1") && list != "0-1", "{list}");
                            assert_eq!(list, "1");
                        })
                        .expect("run")
                },
            )
            .expect("scoped");
    });
}
