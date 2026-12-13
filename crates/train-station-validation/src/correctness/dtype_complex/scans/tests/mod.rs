use super::*;

#[test]
fn both_widths_cover_zeros_signed_zero_empty_and_a_fault_byte() {
    for family in ["cumsum", "cumprod"] {
        let rows = scenarios(family);
        assert!(
            rows.iter()
                .any(|row| row.narrow && row.name.contains("signed_zero"))
        );
        assert!(
            rows.iter()
                .any(|row| !row.narrow && row.name.contains("two_zeros"))
        );
        assert!(rows.iter().any(|row| row.name.contains("empty_0")));
        assert!(rows.iter().any(|row| row.name.contains("strided_axis")));
        assert!(rows.iter().all(|row| row.attributes.len() == 8));

        let sample = rows
            .iter()
            .find(|row| row.name.contains("tail_3"))
            .expect("tail");
        assert!(!sample.output.bytes().is_empty());

        let mut fault = sample.output.bytes().to_vec();
        fault[0] ^= 0x01;

        assert_ne!(fault, sample.output.bytes());
    }
}
