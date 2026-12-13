use std::sync::Barrier;
use std::sync::atomic::Ordering;
use std::thread;

use crate::memory::policy::shared::SharedPolicy;
use crate::memory::policy::{MemoryPolicy, RetentionMode};

#[test]
fn partial_policy_publication_excludes_readers_and_the_second_writer() {
    let high = MemoryPolicy::bounded(1024, 1024)
        .expect("high")
        .with_retention(RetentionMode::Fixed);
    let low = MemoryPolicy::bounded(256, 0).expect("low");
    let shared = SharedPolicy::new(high);
    shared.expect_policies([high, low]);
    let paused = Barrier::new(2);
    let resume = Barrier::new(2);
    let attempting = Barrier::new(2);

    let (reader_excluded, writer_excluded) = thread::scope(|scope| {
        scope.spawn(|| {
            let update = shared.update();
            // Pause after the first field store: (256, 1024, Fixed) is invalid.
            shared
                .backing_limit
                .store(low.backing_limit(), Ordering::SeqCst);
            paused.wait();
            resume.wait();
            update.replace(low);
        });

        paused.wait();
        let reader_excluded = shared.try_snapshot().is_none();
        let writer_excluded = shared.try_update().is_none();

        scope.spawn(|| {
            attempting.wait();
            shared.replace(high);
        });
        attempting.wait();
        resume.wait();
        (reader_excluded, writer_excluded)
    });

    assert!(reader_excluded);
    assert!(writer_excluded);

    let snapshot = shared.snapshot();
    assert_eq!(snapshot.policy(), high);
    assert_eq!(snapshot.retention_target(), high.cache_limit());
}

#[test]
fn adaptive_maintenance_cannot_cross_a_fixed_policy_publication() {
    let adaptive = MemoryPolicy::bounded(1024, 1024).expect("adaptive");
    let fixed = adaptive.with_retention(RetentionMode::Fixed);
    let shared = SharedPolicy::new(adaptive);
    shared.revise_retention(0);
    assert_eq!(shared.snapshot().retention_target(), 512);

    let paused = Barrier::new(2);
    let resume = Barrier::new(2);
    thread::scope(|scope| {
        scope.spawn(|| {
            let update = shared.update();
            paused.wait();
            resume.wait();
            update.replace(fixed);
        });

        paused.wait();
        // Adaptive is still visible internally, but the bounded writer attempt
        // must skip this opportunity rather than change a target mid-update.
        shared.revise_retention(0);
        resume.wait();
    });

    shared.revise_retention(0);

    let snapshot = shared.snapshot();
    assert_eq!(snapshot.policy(), fixed);
    assert_eq!(snapshot.retention_target(), fixed.cache_limit());
}
