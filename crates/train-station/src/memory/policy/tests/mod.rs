//! Policy validation and charge-admission tests.

use super::{MemoryPolicy, RetentionMode, admit_charge};
use crate::error::ErrorKind;

#[test]
fn cache_limit_above_backing_is_rejected() {
    let error = MemoryPolicy::bounded(8, 16).expect_err("cache above backing");
    assert_eq!(error.kind(), ErrorKind::Allocation);
    assert_eq!(
        MemoryPolicy::bounded(
            MemoryPolicy::DEFAULT.backing_limit(),
            MemoryPolicy::DEFAULT.cache_limit()
        )
        .expect("default pair"),
        MemoryPolicy::DEFAULT
    );
    assert_eq!(MemoryPolicy::DEFAULT.waste_numerator(), 2);
    assert_eq!(MemoryPolicy::DEFAULT.waste_denominator(), 1);
    assert_eq!(MemoryPolicy::DEFAULT, MemoryPolicy::unbounded());
    assert_eq!(MemoryPolicy::DEFAULT.backing_limit(), usize::MAX);
    assert_eq!(MemoryPolicy::DEFAULT.cache_limit(), 64 * 1024 * 1024);
    assert!(MemoryPolicy::bounded(usize::MAX, 64 * 1024 * 1024).is_ok());
    assert!(MemoryPolicy::bounded(128, 0).is_ok());
    assert!(MemoryPolicy::bounded(32, 32).is_ok());
}

#[test]
fn retention_defaults_adaptive_and_is_part_of_the_policy_value() {
    assert_eq!(MemoryPolicy::DEFAULT.retention(), RetentionMode::Adaptive);
    assert_eq!(RetentionMode::default(), RetentionMode::Adaptive);

    let bounded = MemoryPolicy::bounded(64, 32).expect("bounded");
    assert_eq!(bounded.retention(), RetentionMode::Adaptive);

    let fixed = bounded.with_retention(RetentionMode::Fixed);
    assert_eq!(fixed.retention(), RetentionMode::Fixed);
    assert_eq!((fixed.backing_limit(), fixed.cache_limit()), (64, 32));
    assert_ne!(fixed, bounded);
    assert_eq!(fixed.with_retention(RetentionMode::Adaptive), bounded);
}

#[test]
fn admit_charge_rejects_overflow_and_limit() {
    assert_eq!(admit_charge(8, usize::MAX, usize::MAX), None);
    assert_eq!(admit_charge(0, 8, 4), None);
    assert_eq!(admit_charge(4, 4, 8), Some(8));
}
