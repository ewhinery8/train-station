use super::{disabled, without};

#[test]
fn bypass_restores_the_outer_scope_after_nested_unwind() {
    without(|| {
        let result = std::panic::catch_unwind(|| {
            without(|| panic!("aborted validation request"));
        });
        assert!(result.is_err());
        assert!(disabled());
    });
    assert!(!disabled());

    let result = std::panic::catch_unwind(|| {
        without(|| panic!("aborted outer validation request"));
    });
    assert!(result.is_err());
    assert!(!disabled());
}
