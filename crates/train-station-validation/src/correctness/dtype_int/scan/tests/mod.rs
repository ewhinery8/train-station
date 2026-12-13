use super::*;

#[test]
fn i64_prefix_matches_a_hand_sum_and_a_flipped_byte_disagrees() {
    let elements: Vec<Vec<u8>> = [1i64, 2, 3]
        .into_iter()
        .map(|value| value.to_le_bytes().to_vec())
        .collect();

    let bytes = prefix(Prefix {
        logical: &elements,
        shape: &[3],
        dtype: "i64",
        axis: 0,
        product: false,
    });

    let expect: Vec<u8> = [1i64, 3, 6]
        .into_iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

    assert_eq!(bytes, expect);
    let mut flipped = bytes.clone();
    flipped[0] ^= 1;
    assert_ne!(flipped, expect);
}

#[test]
fn u64_and_i128_wrap_and_only_the_wide_rows_are_reference_gaps() {
    let rows = family("cumsum_int");
    let u64 = rows
        .iter()
        .find(|row| row.name == "u64_wrap")
        .expect("u64 wrap");
    let Expect::Value { bytes, .. } = &u64.expect else {
        panic!("value");
    };

    assert_eq!(&bytes[..8], &(-1i64).to_le_bytes()[..]);
    assert_eq!(&bytes[8..], &1i64.to_le_bytes()[..]);
    assert!(u64.reference);
    assert_eq!(u64.kind, ObligationKind::SupportedDomain);

    let wide = rows.iter().find(|row| row.dtype == "i128").expect("i128");
    assert_eq!(wide.kind, ObligationKind::ReferenceGap);
    assert!(!wide.reference);
}
