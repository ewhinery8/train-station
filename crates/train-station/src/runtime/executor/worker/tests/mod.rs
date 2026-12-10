use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::runtime::executor::workers::LIFE_EMPTY;
use crate::runtime::{CpuExecutionOptions, CpuExecutor};

fn assert_last_owner_joins(executor: Arc<CpuExecutor>, run_work: bool) {
    let observed = Arc::clone(&executor.inner);
    let retired = Arc::downgrade(&observed);
    let snapshot = executor.hardware();
    let profile = Arc::downgrade(&snapshot.arc());

    if run_work {
        let completed = AtomicUsize::new(0);
        executor
            .scoped(2, |grant| {
                let expected = if cfg!(feature = "parallel") { 2 } else { 1 };
                assert_eq!(grant.team_size(), expected);
                grant
                    .run(|_| {
                        completed.fetch_add(1, Ordering::Relaxed);
                    })
                    .expect("work");
                assert_eq!(completed.load(Ordering::Relaxed), expected);
            })
            .expect("scope");

        assert_eq!(
            executor.started_worker_count() > 0,
            cfg!(feature = "parallel")
        );
    } else {
        assert_eq!(executor.started_worker_count(), 0);
    }

    drop(executor);
    assert!(observed.shutdown.load(Ordering::Acquire));
    assert_eq!(observed.live_count(), 0);
    assert_eq!(observed.account_parts().1, 0);

    for worker in &observed.workers {
        assert_eq!(worker.life.load(Ordering::Acquire), LIFE_EMPTY);

        // SAFETY: CpuExecutor's destructor joined workers before returning.
        assert!(unsafe { &*worker.join.get() }.is_none());
    }

    drop(observed);
    assert!(retired.upgrade().is_none());
    assert!(profile.upgrade().is_some(), "outstanding snapshot survives");
    drop(snapshot);
    assert!(profile.upgrade().is_none(), "last profile owner retires");
}

#[test]
fn shared_and_isolated_last_owners_join_before_state_retirement() {
    if !cfg!(miri)
        && crate::runtime::tests::support::isolate_quiet_process(
            "TS_T5B_LAST_OWNER",
            "runtime::executor::worker::tests::shared_and_isolated_last_owners_join_before_state_retirement",
        )
    {
        return;
    }

    for run_work in [false, true] {
        let options = CpuExecutionOptions::new().with_max_workers(2);
        let before = CpuExecutor::process_reserved();
        let shared = CpuExecutor::try_new(options.clone()).expect("shared");
        assert_last_owner_joins(Arc::new(shared), run_work);
        assert_eq!(CpuExecutor::process_reserved(), before);

        let isolated = CpuExecutor::isolated(options).expect("isolated");
        assert_last_owner_joins(Arc::new(isolated), run_work);
        assert_eq!(CpuExecutor::process_reserved(), before);
    }
}

#[test]
fn default_last_owner_joins_and_the_weak_cache_expires() {
    if !cfg!(miri)
        && crate::runtime::tests::support::isolate_quiet_process(
            "TS_T5B_DEFAULT_OWNER",
            "runtime::executor::worker::tests::default_last_owner_joins_and_the_weak_cache_expires",
        )
    {
        return;
    }

    for run_work in [false, true] {
        let before = CpuExecutor::process_reserved();
        let executor = CpuExecutor::process_default().expect("default");
        let expired = Arc::downgrade(&executor);

        assert_last_owner_joins(executor, run_work);
        assert!(expired.upgrade().is_none());
        assert_eq!(CpuExecutor::process_reserved(), before);
    }
}
