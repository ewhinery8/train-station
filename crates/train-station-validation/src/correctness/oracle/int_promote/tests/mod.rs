use super::{promotion, result_type};
use crate::correctness::oracle::int_cast::numeric;

#[test]
fn promotion_follows_the_rule_and_leaves_u128_with_signed_unresolved() {
    let name = |first: &str, second: &str| {
        promotion(numeric(first), numeric(second)).map(|entry| entry.name)
    };
    assert_eq!(name("i8", "u8"), Some("i16"));
    assert_eq!(name("bool", "i8"), Some("i16"));
    assert_eq!(name("i64", "u64"), Some("i128"));
    assert_eq!(name("u64", "i128"), Some("i128"));
    assert_eq!(name("u128", "i128"), None);
    assert_eq!(name("u128", "i8"), None);
    assert_eq!(name("i128", "f32"), Some("f32"));
    assert_eq!(name("u128", "f64"), Some("f64"));
    assert_eq!(name("f32", "f64"), Some("f64"));
    assert_eq!(name("u16", "u128"), Some("u128"));
}

#[test]
fn a_rank_zero_operand_wins_only_from_a_higher_category() {
    let name = |first: &str, second: &str, zero: (bool, bool)| {
        result_type(numeric(first), numeric(second), zero).map(|entry| entry.name)
    };
    assert_eq!(name("i32", "i64", (false, true)), Some("i32"));
    assert_eq!(name("i64", "i32", (true, false)), Some("i32"));
    assert_eq!(name("i32", "i64", (false, false)), Some("i64"));
    assert_eq!(name("u8", "i8", (false, true)), Some("u8"));
    assert_eq!(name("i8", "bool", (false, true)), Some("i8"));

    // A Bool vector with an `i8` scalar is the recorded i16 promotion divergence (LibTorch: `i8`).
    assert_eq!(name("bool", "i8", (false, true)), Some("i16"));
    assert_eq!(name("bool", "i16", (false, true)), Some("i16"));
    assert_eq!(name("i32", "f32", (false, true)), Some("f32"));
    assert_eq!(name("f32", "i64", (false, true)), Some("f32"));
    assert_eq!(name("f32", "f64", (false, true)), Some("f32"));
    assert_eq!(name("f32", "f64", (false, false)), Some("f64"));
    assert_eq!(name("i64", "u128", (false, true)), Some("i64"));
}
