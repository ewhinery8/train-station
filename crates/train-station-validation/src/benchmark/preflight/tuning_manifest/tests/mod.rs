use super::shape;

#[test]
fn frozen_shape_reader_rejects_truncated_overflowing_and_high_rank_descriptors() {
    assert_eq!(shape("(2, [3, 5, 1])").unwrap(), (2, [3, 5, 1]));

    for text in [
        "(2, [3, 5])",
        "(4, [3, 5, 1])",
        "(2, [3, 4294967296, 1])",
        "2, [3, 5, 1]",
    ] {
        assert!(shape(text).is_err(), "{text}");
    }
}
