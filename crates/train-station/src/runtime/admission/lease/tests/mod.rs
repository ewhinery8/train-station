use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::runtime::admission::lease::claim_executor_key;

#[test]
fn executor_identity_exhaustion_never_wraps_under_concurrent_creation() {
    let next = AtomicUsize::new(usize::MAX - 4);

    let mut keys = thread::scope(|scope| {
        let creators: Vec<_> = (0..8)
            .map(|_| scope.spawn(|| claim_executor_key(&next)))
            .collect();
        creators
            .into_iter()
            .filter_map(|creator| creator.join().expect("creator"))
            .collect::<Vec<_>>()
    });
    keys.sort_unstable();

    assert_eq!(keys, (usize::MAX - 4..usize::MAX).collect::<Vec<_>>());
    assert_eq!(next.load(Ordering::Relaxed), usize::MAX);
    assert_eq!(claim_executor_key(&next), None);
    assert_eq!(claim_executor_key(&next), None);
}
