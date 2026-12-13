use std::thread;

use crate::runtime::hardware::process::ProcessProfile;
use crate::runtime::hardware::tests::sparse_profile;

#[test]
fn concurrent_refresh_replaces_cached_profile_without_invalidating_owned_snapshots() {
    let process = ProcessProfile::new(sparse_profile(&[3, 7]));
    let retained = process.load();

    thread::scope(|scope| {
        for _ in 0..4 {
            let process = &process;
            scope.spawn(move || {
                for _ in 0..32 {
                    process.replace(sparse_profile(&[11, 15]));
                    let profile = process.load();
                    assert_eq!(profile.allowed_cpus(), &[11, 15]);
                    assert_eq!(profile.logical_processor_count(), 2);
                }
            });
        }
    });

    assert_eq!(retained.allowed_cpus(), &[3, 7]);
    assert_eq!(process.load().allowed_cpus(), &[11, 15]);
}
