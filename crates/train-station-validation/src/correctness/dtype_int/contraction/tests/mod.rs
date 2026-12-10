use super::super::{Expect, ObligationKind};
use super::family;

fn scenario<'a>(rows: &'a [super::super::Scenario], name: &str) -> &'a super::super::Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("missing {name}"))
}

fn bytes(row: &super::super::Scenario) -> &[u8] {
    let Expect::Value { bytes, .. } = &row.expect else {
        panic!("value fixture");
    };
    bytes
}

#[test]
fn i32_exact_matches_the_hand_product_and_a_flipped_byte_disagrees() {
    let matmul = family("matmul_int");
    let exact = scenario(&matmul, "i32_exact");
    let hand: Vec<u8> = [19i32, 22, 43, 50]
        .into_iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(bytes(exact), hand.as_slice());
    let mut flipped = hand.clone();
    flipped[0] ^= 1;
    assert_ne!(bytes(exact), flipped.as_slice());

    let bmm = family("bmm_int");
    let batches: Vec<u8> = [17i32, 53]
        .into_iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(bytes(scenario(&bmm, "i32_exact")), batches.as_slice());

    let linear = family("linear_int");
    assert_eq!(
        bytes(scenario(&linear, "i32_exact")),
        16i32.to_le_bytes().as_slice()
    );
    assert_eq!(bytes(scenario(&linear, "i32_vector")), 10i32.to_le_bytes());
}

#[test]
fn i8_wrap_keeps_the_low_byte_and_one_bias_clears_it() {
    let matmul = family("matmul_int");
    assert_eq!(bytes(scenario(&matmul, "i8_wrap")), &[0xff]);
    let linear = family("linear_int");
    assert_eq!(bytes(scenario(&linear, "i8_wrap")), &[0]);
    assert_eq!(bytes(scenario(&matmul, "i32_empty_k")), &[0; 24]);

    let bias: Vec<u8> = [1i32, 2, 3, 1, 2, 3]
        .into_iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(bytes(scenario(&linear, "i32_empty_k")), bias.as_slice());
}

#[test]
fn refused_widths_are_reference_gaps_and_answered_widths_compare() {
    let matmul = family("matmul_int");
    let u16 = scenario(&matmul, "u16_exact");
    assert!(!u16.reference);
    assert_eq!(u16.kind, ObligationKind::ReferenceGap);

    let i32 = scenario(&matmul, "i32_exact");
    assert!(i32.reference);
    assert_eq!(i32.kind, ObligationKind::SupportedDomain);

    assert!(matmul.iter().all(|row| row.dtype != "bool"));
    assert!(matmul.iter().all(|row| row.invariance));
}
