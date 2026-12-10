use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(feature = "parallel")]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::ErrorKind;
use crate::runtime::{
    AdmissionPriority, AdmissionRequest, ClientId, CpuExecutionOptions, CpuExecutor,
};

struct JoinProbe<'a>(&'a AtomicBool);

impl Drop for JoinProbe<'_> {
    fn drop(&mut self) {
        assert!(
            self.0.load(Ordering::Acquire),
            "lease dropped before worker join"
        );
    }
}

pub(super) fn production(client: ClientId, requested: usize) -> AdmissionRequest {
    AdmissionRequest::new(client, requested, AdmissionPriority::Production)
}

#[cfg(feature = "parallel")]
pub(super) fn child(flag: &str, exact: &str) -> bool {
    crate::runtime::tests::support::run_in_child(("TS_STEP75_CHILD", flag), exact)
}

#[test]
#[cfg(feature = "parallel")]
fn caught_worker_panic_preserves_all_ranks_on_reuse() {
    // Needs the whole process capacity: another test's persistent shared worker would
    // shrink it under a four-CPU view, so run in a fresh process.
    #[cfg(feature = "parallel")]
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_R1002A_PANIC_REUSE",
        "runtime::tests::executor_tests::scope::caught_worker_panic_preserves_all_ranks_on_reuse",
    ) {
        return;
    }
    let executor =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor");

    executor
        .scoped(2, |grant| {
            assert_eq!(grant.team_size(), 2);

            let failed = catch_unwind(AssertUnwindSafe(|| {
                grant.run(|rank| {
                    if rank == 0 {
                        panic!("worker failure");
                    }
                })
            }));
            assert!(failed.is_err());

            for _ in 0..2 {
                let ranks = [AtomicUsize::new(0), AtomicUsize::new(0)];
                grant
                    .run(|rank| {
                        ranks[rank].fetch_add(1, Ordering::Relaxed);
                    })
                    .expect("reuse after unwind");
                assert_eq!(ranks.map(AtomicUsize::into_inner), [1, 1]);
            }
        })
        .expect("scoped");
}

#[test]
fn invalid_clients_are_rejected_before_admission_and_nested_reuse() {
    let executor = CpuExecutor::try_new(CpuExecutionOptions::new()).expect("executor");
    let foreign = CpuExecutor::try_new(CpuExecutionOptions::new()).expect("foreign executor");

    let stale = executor
        .register_client(CpuExecutionOptions::new())
        .expect("client");
    executor.release_client(stale);

    let live = executor
        .register_client(CpuExecutionOptions::new())
        .expect("replacement");

    assert_eq!(stale.index(), live.index());
    assert_ne!(stale.generation(), live.generation());

    let reject = || {
        for (target, client) in [(&executor, stale), (&foreign, live)] {
            let request = AdmissionRequest::new(client, 1, AdmissionPriority::Production);
            let error = target
                .scoped_with(request, |_| panic!("invalid client reached body"))
                .expect_err("invalid client");
            assert_eq!(error.kind(), ErrorKind::Catalog);
        }
    };

    reject();
    executor.scoped(1, |_| reject()).expect("nested owner");
    executor
        .scoped(2, |grant| grant.run(|_| reject()).expect("nested worker"))
        .expect("worker scope");

    executor.release_client(live);
}

#[test]
#[cfg(feature = "parallel")]
fn nested_subgrant_honors_inner_client_limit() {
    const FLAG: &str = "inner-client-limit";
    const EXACT: &str =
        "runtime::tests::executor_tests::scope::nested_subgrant_honors_inner_client_limit";
    if child(FLAG, EXACT) {
        return;
    }
    let executor =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(3)).expect("executor");

    let narrow = executor
        .register_client(CpuExecutionOptions::new().with_max_workers(1))
        .expect("narrow");
    let wider = executor
        .register_client(CpuExecutionOptions::new().with_max_workers(2))
        .expect("wider");

    executor
        .scoped(3, |outer| {
            assert_eq!(outer.team_size(), 3);

            executor
                .scoped_with(production(narrow, 3), |inner| {
                    assert_eq!(inner.client(), narrow);
                    assert_eq!(inner.team_size(), 1);

                    let ranks = AtomicUsize::new(0);
                    inner
                        .run(|rank| {
                            ranks.fetch_or(1 << rank, Ordering::Relaxed);
                        })
                        .expect("narrow run");

                    assert_eq!(ranks.load(Ordering::Relaxed), 1);
                })
                .expect("narrow scope");

            executor
                .scoped_with(production(wider, 3), |inner| {
                    assert_eq!(inner.client(), wider);
                    assert_eq!(inner.team_size(), 2);

                    let ranks = AtomicUsize::new(0);
                    inner
                        .run(|rank| {
                            ranks.fetch_or(1 << rank, Ordering::Relaxed);
                        })
                        .expect("wider run");

                    assert_eq!(ranks.load(Ordering::Relaxed), 0b11);
                })
                .expect("wider scope");

            outer
                .run(|_| {
                    executor
                        .scoped_with(production(wider, 3), |inner| {
                            assert_eq!(inner.team_size(), 1);
                            inner.run(|_| {}).expect("inline");
                        })
                        .expect("worker nested");
                })
                .expect("parent run");
        })
        .expect("outer");

    executor.release_client(narrow);
    executor.release_client(wider);
}

#[test]
fn nested_unregister_and_panic_release_the_inner_lease() {
    let executor =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor");
    let client = executor
        .register_client(CpuExecutionOptions::new().with_max_workers(1))
        .expect("client");

    executor
        .scoped(2, |_| {
            executor
                .scoped_with(production(client, 1), |inner| {
                    executor.unregister_client(client).expect("unregister");
                    inner.run(|_| {}).expect("still leased");
                })
                .expect("nested");
        })
        .expect("outer");

    let request = production(client, 1);
    assert_eq!(
        executor
            .scoped_with(request, |_| ())
            .expect_err("released")
            .kind(),
        ErrorKind::Catalog
    );

    let joined = AtomicBool::new(false);
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let probe = JoinProbe(&joined);

        let replacement = executor
            .register_client(CpuExecutionOptions::new().with_max_workers(1))
            .expect("replacement");

        executor
            .scoped(2, |_| {
                executor
                    .scoped_with(production(replacement, 1), |inner| {
                        inner
                            .run(|_| {
                                joined.store(true, Ordering::Release);
                                panic!("nested worker");
                            })
                            .expect("run");
                    })
                    .expect("scope");
            })
            .expect("outer");

        drop(probe);
    }));
    assert!(panicked.is_err());

    let again = executor
        .register_client(CpuExecutionOptions::new())
        .expect("after panic");
    executor
        .scoped_with(production(again, 1), |_| {})
        .expect("reused after panic");
    executor.release_client(again);
}

#[test]
fn generation_exhaustion_does_not_revive_stale_ids() {
    let executor = CpuExecutor::try_new(CpuExecutionOptions::new()).expect("executor");
    let id = executor
        .register_client(CpuExecutionOptions::new())
        .expect("client");
    executor.unregister_client(id).expect("unregister");

    executor.force_idle_generation(id, 0xffff_fffe);
    let boundary = executor
        .register_client(CpuExecutionOptions::new())
        .expect("boundary");
    assert_eq!(boundary.index(), id.index());
    assert_eq!(boundary.generation(), 0xffff_ffff);

    executor
        .unregister_client(boundary)
        .expect("unregister boundary");

    let next = executor
        .register_client(CpuExecutionOptions::new())
        .expect("next slot");
    assert_ne!(next.index(), id.index());

    let forged = ClientId::from_parts(id.executor_key(), id.index(), 1);
    assert_eq!(
        executor
            .scoped_with(production(forged, 1), |_| ())
            .expect_err("wrapped generation")
            .kind(),
        ErrorKind::Catalog
    );

    let stale_max = ClientId::from_parts(id.executor_key(), id.index(), 0xffff_ffff);
    assert_eq!(
        executor
            .scoped_with(production(stale_max, 1), |_| ())
            .expect_err("exhausted generation")
            .kind(),
        ErrorKind::Catalog
    );

    executor.release_client(next);
}
