use super::{rounded, special, value};

#[test]
fn relu_special_keeps_the_negative_zero_word() {
    assert_eq!(value("relu", -0.0).to_bits(), (-0.0f32).to_bits());
    for brain in [false, true] {
        assert_eq!(rounded(-0.0, brain).to_bits(), (-0.0f32).to_bits());
        let scenario = special("relu", brain);
        assert_eq!(&scenario.output.bytes()[4..6], &0x8000u16.to_le_bytes());
    }
}
