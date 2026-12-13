use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use super::scope::{child, production};
use crate::error::ErrorKind;
use crate::runtime::{AffinityPolicy, CpuExecutionOptions, CpuExecutor, HardwareProfile};

#[test]
#[cfg(feature = "parallel")]
fn restricted_client_startup_pin_failure_rejects_the_grant() {
    // macOS and Windows have no hard affinity, so a required-pinning client is refused there.
    if HardwareProfile::detect().pinning() != crate::runtime::PinningSupport::HardAffinity {
        return;
    }
    let executor = CpuExecutor::try_new(
        CpuExecutionOptions::new()
            .with_affinity(crate::runtime::AffinityPolicy::Automatic)
            .with_max_workers(1),
    )
    .expect("executor");
    let client = executor
        .register_client(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_affinity(AffinityPolicy::Required),
        )
        .expect("required client");

    executor.inject_pin_failure(true);
    let calls = AtomicUsize::new(0);

    let error = executor
        .scoped_with(production(client, 1), |grant| {
            grant
                .run(|_| {
                    calls.fetch_add(1, Ordering::Relaxed);
                })
                .expect("run");
        })
        .expect_err("pin");

    assert_eq!(error.kind(), ErrorKind::Catalog);
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    executor.inject_pin_failure(false);
    executor
        .scoped(1, |grant| grant.run(|_| {}).expect("owner"))
        .expect("unrestricted still runs");
    executor.release_client(client);
}

#[test]
#[cfg(feature = "parallel")]
fn unverified_worker_pin_rejects_nested_restricted_client() {
    const FLAG: &str = "unverified-pin";
    const EXACT: &str = "runtime::tests::executor_tests::scope_team::unverified_worker_pin_rejects_nested_restricted_client";
    if child(FLAG, EXACT) {
        return;
    }
    let profile = HardwareProfile::detect();
    if !profile.cpu_ids_known() || profile.allowed_cpus().is_empty() {
        return;
    }

    let cpu = profile.allowed_cpus()[0];

    let executor = CpuExecutor::try_new(
        CpuExecutionOptions::new()
            .with_affinity(crate::runtime::AffinityPolicy::Automatic)
            .with_max_workers(2),
    )
    .expect("executor");

    let client = executor
        .register_client(
            CpuExecutionOptions::new()
                .with_affinity(crate::runtime::AffinityPolicy::Automatic)
                .with_allowed_cpus(&[cpu]),
        )
        .expect("client");

    executor.inject_pin_failure(true);
    let saw_worker = AtomicUsize::new(0);

    // A team of "up to 2" may be admitted as the caller alone (a worker still starting, or a
    // loaded host), so retry until a worker joins; only a worker carries the unverified pin.
    let deadline = Instant::now() + Duration::from_secs(10);
    while saw_worker.load(Ordering::Relaxed) == 0 {
        assert!(
            Instant::now() < deadline,
            "no CPU worker joined a two-worker team within 10 s"
        );
        executor
            .scoped(2, |grant| {
                grant
                    .run(|_| {
                        if !crate::runtime::admission::in_cpu_worker() {
                            return;
                        }
                        saw_worker.fetch_add(1, Ordering::Relaxed);
                        let error = executor
                            .scoped_with(production(client, 1), |_| panic!("unverified pin ran"))
                            .expect_err("nested");
                        assert_eq!(error.kind(), ErrorKind::Catalog);
                    })
                    .expect("run");
            })
            .expect("scoped");
    }

    executor.release_client(client);
}

#[test]
#[cfg(feature = "parallel")]
fn rebind_between_eligibility_and_claim_does_not_run() {
    const FLAG: &str = "rebind-claim";
    const EXACT: &str = "runtime::tests::executor_tests::scope_team::rebind_between_eligibility_and_claim_does_not_run";
    if child(FLAG, EXACT) {
        return;
    }
    let profile = HardwareProfile::detect();
    if !profile.cpu_ids_known() || profile.allowed_cpus().len() < 2 {
        return;
    }

    let cpu = profile.allowed_cpus()[0];
    let other = profile.allowed_cpus()[1];

    let executor = Arc::new(
        CpuExecutor::try_new(
            CpuExecutionOptions::new()
                .with_affinity(AffinityPolicy::Automatic)
                .with_max_workers(1)
                .with_allowed_cpus(&[cpu]),
        )
        .expect("executor"),
    );

    executor
        .scoped(1, |grant| grant.run(|_| {}).expect("prime"))
        .expect("prime");

    let calls = Arc::new(AtomicUsize::new(0));
    executor.hold_eligibility(true);

    let running = {
        let executor = Arc::clone(&executor);
        let calls = Arc::clone(&calls);
        thread::spawn(move || {
            executor.scoped(1, |grant| {
                grant
                    .run(|_| {
                        calls.fetch_add(1, Ordering::Relaxed);
                    })
                    .expect("run");
            })
        })
    };

    while !executor.eligibility_is_sampled() {
        thread::yield_now();
    }

    executor.rebind_worker(0, other);
    executor.hold_eligibility(false);

    let result = running.join().expect("join");
    assert!(result.is_err(), "rebound worker must not be granted");
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
#[cfg(feature = "parallel")]
fn reconcile_pause_keeps_live_reservations() {
    const FLAG: &str = "reconcile";
    const EXACT: &str =
        "runtime::tests::executor_tests::scope_team::reconcile_pause_keeps_live_reservations";
    if child(FLAG, EXACT) {
        return;
    }
    let executor = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor"),
    );

    executor
        .scoped(2, |grant| grant.run(|_| {}).expect("prime"))
        .expect("prime");

    let (reserved, held, live) = executor.reservation_coverage();
    assert!(reserved >= held && held >= live && live >= 1);

    executor.hold_reconcile(true);

    let shrinking = {
        let executor = Arc::clone(&executor);
        thread::spawn(move || {
            executor.set_capacity(1).expect("shrink");
        })
    };

    while !executor.reconcile_is_sampled() {
        thread::yield_now();
    }

    executor.set_local_cap_for_test(2);
    executor
        .scoped(2, |grant| grant.run(|_| {}).expect("grow"))
        .expect("grow");

    let (reserved, held, live) = executor.reservation_coverage();
    assert!(
        reserved >= held && held >= live,
        "during pause reserved={reserved} held={held} live={live}"
    );
    assert!(CpuExecutor::process_reserved() >= held);

    executor.hold_reconcile(false);
    shrinking.join().expect("shrink join");

    let (reserved, held, live) = executor.reservation_coverage();
    assert!(
        reserved >= held && held >= live,
        "after reconcile reserved={reserved} held={held} live={live} process={}",
        CpuExecutor::process_reserved()
    );
    assert!(CpuExecutor::process_reserved() >= held);
    assert!(CpuExecutor::process_reserved() >= live);
}

#[test]
#[cfg(feature = "parallel")]
fn parent_sibling_publication_and_nested_serial_complete() {
    const FLAG: &str = "parent-sibling";
    const EXACT: &str = "runtime::tests::executor_tests::scope_team::parent_sibling_publication_and_nested_serial_complete";
    if child(FLAG, EXACT) {
        return;
    }
    let executor =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor");

    executor
        .scoped(4, |parent| {
            // A three-core host grants a parent of three, which still holds both siblings.
            let team = parent.team_size();
            assert_eq!(team, CpuExecutor::process_capacity().min(4));
            let left = parent.exact_team(parent.client(), 2).expect("left");
            let right = parent.exact_team(parent.client(), 1).expect("right");
            let ranks = AtomicUsize::new(0);

            left.run(|rank| {
                ranks.fetch_or(1 << rank, Ordering::Relaxed);
            })
            .expect("left");
            assert_eq!(ranks.load(Ordering::Relaxed), 0b11);

            ranks.store(0, Ordering::Relaxed);
            right
                .run(|rank| {
                    ranks.fetch_or(1 << (rank + 4), Ordering::Relaxed);
                })
                .expect("right");
            assert_eq!(ranks.load(Ordering::Relaxed), 0b1_0000);

            ranks.store(0, Ordering::Relaxed);
            parent
                .run(|rank| {
                    ranks.fetch_or(1 << rank, Ordering::Relaxed);
                })
                .expect("parent");
            assert_eq!(ranks.load(Ordering::Relaxed), (1 << team) - 1);

            let serial = parent.exact_team(parent.client(), 1).expect("serial");
            let worker = serial
                .place_serial(|| std::thread::current().id())
                .expect("serial place");
            assert_ne!(worker, std::thread::current().id());

            let nested = AtomicUsize::new(0);
            parent
                .run(|_| {
                    executor
                        .scoped(1, |inner| {
                            inner
                                .place_serial(|| nested.store(11, Ordering::Relaxed))
                                .expect("nested serial placement");
                        })
                        .expect("nested worker scope");
                })
                .expect("worker body");
            assert_eq!(nested.load(Ordering::Relaxed), 11);

            let panicked = catch_unwind(AssertUnwindSafe(|| {
                left.run(|rank| {
                    if rank == 0 {
                        panic!("rank zero");
                    }
                })
                .expect("panic run");
            }));
            assert!(panicked.is_err());

            ranks.store(0, Ordering::Relaxed);
            left.run(|rank| {
                ranks.fetch_or(1 << rank, Ordering::Relaxed);
            })
            .expect("reuse after panic");
            assert_eq!(ranks.load(Ordering::Relaxed), 0b11);
        })
        .expect("scoped");
}
