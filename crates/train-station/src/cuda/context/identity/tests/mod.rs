use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn context_identity_exhaustion_never_reuses_an_instance() {
    let next = AtomicU64::new(u64::MAX - 1);

    assert_eq!(super::reserve(&next).unwrap(), u64::MAX - 1);
    assert!(super::reserve(&next).is_err());
    assert!(super::reserve(&next).is_err());
    assert_eq!(next.load(Ordering::Relaxed), u64::MAX);
}
