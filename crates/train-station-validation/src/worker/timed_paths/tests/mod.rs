#[test]
fn worker_budget_cap_preserves_auto_serial_and_explicit_quota_limits() {
    for (requested, available, expected) in [
        (0, 24, 24),
        (1, 24, 1),
        (2, 24, 2),
        (8, 24, 8),
        (16, 24, 16),
        (24, 24, 24),
        (25, 24, 24),
        (u32::MAX, 24, 24),
        (0, 4, 4),
        (8, 4, 4),
        (16, 4, 4),
        (24, 4, 4),
        (0, 0, 1),
        (1, 0, 1),
        (24, 0, 1),
    ] {
        assert_eq!(super::budget_cap(requested, available), expected);
    }
}
