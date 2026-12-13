use super::CandidateAttributes;

#[test]
fn floating_scalar_preserves_double_and_legacy_float_words() {
    for value in [0.1f64, 1.0f64.next_up(), 1.0e-300, 1.0e300, -0.0] {
        assert_eq!(
            f64::decode(&value.to_le_bytes()).unwrap().to_bits(),
            value.to_bits()
        );
    }

    for value in [0.1f32, -0.0, f32::MIN_POSITIVE] {
        assert_eq!(
            f64::decode(&value.to_le_bytes()).unwrap().to_bits(),
            f64::from(value).to_bits()
        );
    }

    for length in [0, 3, 5, 7, 9] {
        assert!(f64::decode(&vec![0; length]).is_err());
    }
}
