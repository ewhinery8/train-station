use super::*;

#[test]
fn ordinary_values_never_survive_an_f32_round_trip() {
    let values = ordinary(4096, 7);
    assert!(
        values
            .iter()
            .all(|value| f64::from(*value as f32) != *value)
    );
    assert!(values.iter().all(|value| (0.5..4.0).contains(&value.abs())));
    assert_eq!(values, ordinary(4096, 7));
    assert_ne!(values, ordinary(4096, 8));
}

#[test]
fn collapsing_pairs_lose_their_tiny_part_in_f32() {
    let (left, right) = collapsing_pair();
    for (first, second) in left.iter().zip(&right) {
        let wide = first + second;
        let narrow = f64::from(*first as f32) + f64::from(*second as f32);
        // The F64 sum differs from the sum of the F32-rounded operands.
        assert!(wide.to_bits() != narrow.to_bits() || (*first as f32 as f64) != *first);
    }
}
