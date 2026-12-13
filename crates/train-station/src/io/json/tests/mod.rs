//! Document-model contracts, independent of the JSON reader and writer.
use std::collections::HashSet;

use crate::io::{IoErrorKind, JsonNumber, JsonObject, JsonValue};

#[test]
fn number_grammar_preserves_valid_lexemes() {
    for lexeme in [
        "0",
        "-0",
        "1",
        "-10",
        "0.0",
        "-0.0",
        "0.125",
        "1e0",
        "1E400",
        "1e+0004",
        "-1.2300E-004",
        "123456789012345678901234567890.12345678901234567890",
    ] {
        let number: JsonNumber = lexeme.parse().unwrap();
        assert_eq!(number.as_str(), lexeme);
        assert_eq!(number.as_ref(), lexeme);
        assert_eq!(number.to_string(), lexeme);
        assert_eq!(JsonNumber::try_new(lexeme.to_owned()).unwrap(), number);
        assert_eq!(JsonNumber::try_from(lexeme.to_owned()).unwrap(), number);
    }
    for lexeme in ["9".repeat(10_000), format!("1E{}", "9".repeat(10_000))] {
        let number: JsonNumber = lexeme.parse().unwrap();
        assert_eq!(number.as_str(), lexeme);
        assert_eq!(number.as_i64(), None);
        assert_eq!(number.as_u64(), None);
        assert_eq!(number.as_f64(), None);
    }
}

#[test]
fn number_grammar_rejects_non_json_and_trailing_input() {
    for lexeme in [
        "", "-", "+1", "--1", "01", "-01", "00", "00.1", ".1", "-.1", "1.", "1.e2", "1e", "1E+",
        "1e-", "1e++1", "1e--1", "1e+-1", "NaN", "nan", "Infinity", "inf", "-inf", "0x10", "1_000",
        " 1", "1 ", "1\n", "\t1", "1\0", "1,2", "1 2", "[1]", "true", "null", "１", "١", "1é",
        "1e１", "−1",
    ] {
        let error = lexeme.parse::<JsonNumber>().unwrap_err();
        assert_eq!(error.kind(), IoErrorKind::MalformedData, "{lexeme:?}");
        assert!(
            JsonNumber::try_new(lexeme.to_owned()).is_err(),
            "{lexeme:?}"
        );
    }
}

#[test]
fn integer_conversions_are_exact_at_signed_and_unsigned_boundaries() {
    for (lexeme, signed, unsigned) in [
        ("0", Some(0), Some(0)),
        ("-0", Some(0), None),
        ("-1", Some(-1), None),
        (
            "9007199254740993",
            Some(9_007_199_254_740_993),
            Some(9_007_199_254_740_993),
        ),
        ("-9223372036854775809", None, None),
        ("-9223372036854775808", Some(i64::MIN), None),
        ("9223372036854775807", Some(i64::MAX), Some(i64::MAX as u64)),
        ("9223372036854775808", None, Some(1u64 << 63)),
        ("18446744073709551615", None, Some(u64::MAX)),
        ("18446744073709551616", None, None),
        ("1.0", None, None),
        ("1e0", None, None),
        ("0e9999", None, None),
    ] {
        let number: JsonNumber = lexeme.parse().unwrap();
        assert_eq!(number.as_i64(), signed, "{lexeme}");
        assert_eq!(number.as_u64(), unsigned, "{lexeme}");

        let value = JsonValue::Number(number);
        assert_eq!(value.as_i64(), signed, "{lexeme}");
        assert_eq!(value.as_u64(), unsigned, "{lexeme}");
    }

    assert_eq!(JsonNumber::from(i128::MIN).as_str(), i128::MIN.to_string());
    assert_eq!(JsonNumber::from(u128::MAX).as_str(), u128::MAX.to_string());
    assert_eq!(JsonNumber::from(i64::MIN).as_i64(), Some(i64::MIN));
    assert_eq!(JsonNumber::from(u64::MAX).as_u64(), Some(u64::MAX));
}

#[test]
fn float_conversion_rounds_halfway_values_to_even_and_handles_range_edges() {
    // The long decimals are exact halfway values and their immediate decimal neighbors.
    // Bit expectations follow binary64 spacing, independently of a second decimal parser.
    for (lexeme, bits) in [
        ("0", 0),
        ("-0", 0x8000_0000_0000_0000),
        ("-0.0", 0x8000_0000_0000_0000),
        (
            "1.00000000000000011102230246251565404236316680908203124",
            0x3ff0_0000_0000_0000,
        ),
        (
            "1.00000000000000011102230246251565404236316680908203125",
            0x3ff0_0000_0000_0000,
        ),
        (
            "1.00000000000000011102230246251565404236316680908203126",
            0x3ff0_0000_0000_0001,
        ),
        (
            "1.00000000000000033306690738754696212708950042724609375",
            0x3ff0_0000_0000_0002,
        ),
        ("9007199254740993", 0x4340_0000_0000_0000),
        ("9007199254740995", 0x4340_0000_0000_0002),
        ("2e-324", 0),
        ("-2e-324", 0x8000_0000_0000_0000),
        ("3e-324", 1),
        ("5e-324", 1),
        ("2.225073858507201e-308", 0x000f_ffff_ffff_ffff),
        ("2.2250738585072014e-308", 0x0010_0000_0000_0000),
        ("1.7976931348623157e308", 0x7fef_ffff_ffff_ffff),
        ("1.7976931348623158e308", 0x7fef_ffff_ffff_ffff),
    ] {
        let number: JsonNumber = lexeme.parse().unwrap();
        assert_eq!(number.as_f64().unwrap().to_bits(), bits, "{lexeme}");
        assert_eq!(JsonValue::Number(number).as_f64().unwrap().to_bits(), bits);
    }

    for lexeme in ["1E400", "-1e400", "1.7976931348623159e308"] {
        let number: JsonNumber = lexeme.parse().unwrap();
        assert_eq!(number.as_f64(), None, "{lexeme}");
        assert_eq!(number.as_str(), lexeme);
    }
}

#[test]
fn finite_float_constructors_preserve_bits_and_reject_nonfinite_values() {
    for value in [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.1,
        f64::MIN,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
    ] {
        let number = JsonNumber::from_f64(value).unwrap();

        assert_eq!(number.as_f64().unwrap().to_bits(), value.to_bits());
        assert_eq!(number.as_str().parse::<JsonNumber>().unwrap(), number);
        assert_eq!(JsonNumber::try_from(value).unwrap(), number);
        assert_eq!(
            JsonValue::try_from(value).unwrap().as_number(),
            Some(&number)
        );
    }

    for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(JsonNumber::from_f64(value).is_none());
        assert_eq!(
            JsonNumber::try_from(value).unwrap_err().kind(),
            IoErrorKind::MalformedData
        );
        assert!(JsonValue::try_from(value).is_err());
    }
}

#[test]
fn object_order_and_value_equality_follow_keys_arrays_and_number_lexemes() {
    let mut first = JsonObject::new();
    for key in ["é", "z", "a", "𝄞", ""] {
        first.insert(key.into(), JsonValue::from(key));
    }

    let second: JsonObject = first
        .iter()
        .rev()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();

    assert_eq!(
        first.keys().map(String::as_str).collect::<Vec<_>>(),
        ["", "a", "z", "é", "𝄞"]
    );
    assert_eq!(first, second);

    let first = JsonValue::Object(first);
    let second = JsonValue::Object(second);
    assert_eq!(first, second);
    assert_eq!(HashSet::from([first, second]).len(), 1);

    let numbers: HashSet<JsonNumber> = ["1", "1.0", "1e0", "1E0", "0", "-0", "1"]
        .into_iter()
        .map(|lexeme| lexeme.parse().unwrap())
        .collect();
    assert_eq!(numbers.len(), 6);
    assert_ne!(JsonValue::from(1), JsonValue::try_from(1.0).unwrap());
    assert_ne!(
        JsonValue::Array(vec![JsonValue::from(1), JsonValue::Null]),
        JsonValue::Array(vec![JsonValue::Null, JsonValue::from(1)])
    );

    let mut members = JsonObject::from([("key".into(), JsonValue::from(1))]);
    assert_eq!(
        members.insert("key".into(), JsonValue::from(2)),
        Some(JsonValue::from(1))
    );
    assert_eq!(members.len(), 1);
}

#[test]
fn value_construction_access_and_indexing_distinguish_missing_and_null() {
    let mut value = JsonValue::from(JsonObject::from([
        ("text".into(), JsonValue::from("owned")),
        ("flag".into(), JsonValue::from(true)),
        ("number".into(), JsonValue::from(JsonNumber::from(42u64))),
        ("items".into(), JsonValue::from(vec![JsonValue::from(())])),
    ]));

    assert_eq!(value["text"].as_str(), Some("owned"));
    assert_eq!(value["flag"].as_bool(), Some(true));
    assert_eq!(value["number"].as_u64(), Some(42));
    assert!(value["items"][0].is_null());
    assert!(value["items"][1].is_null());
    assert_eq!(value.get("absent"), None);
    assert_eq!(value["absent"], JsonValue::Null);
    assert!(value[0].is_null());
    assert!(value["text"]["absent"].is_null());
    assert_eq!(value["text"].as_bool(), None);
    assert_eq!(value["text"].as_number(), None);
    assert_eq!(value["flag"].as_str(), None);
    assert_eq!(value["flag"].as_array(), None);
    assert_eq!(value["flag"].as_object(), None);
    assert_eq!(value["text"].as_i64(), None);
    assert_eq!(value["text"].as_u64(), None);
    assert_eq!(value["text"].as_f64(), None);

    value["items"][0] = JsonValue::from(false);
    assert_eq!(value["items"][0].as_bool(), Some(false));
    *value.get_mut("text").unwrap() = JsonValue::from(String::from("changed"));
    assert_eq!(value["text"].as_str(), Some("changed"));
    let mut promoted = JsonValue::default();
    promoted["new"]["nested"] = JsonValue::from(1);
    assert_eq!(promoted["new"]["nested"].as_i64(), Some(1));
}

#[test]
#[should_panic(expected = "string indexing requires an object or null")]
fn mutable_member_index_rejects_nonobjects() {
    JsonValue::from(false)["key"] = JsonValue::Null;
}

#[test]
#[should_panic(expected = "integer indexing requires an array")]
fn mutable_element_index_rejects_nonarrays() {
    JsonValue::Null[0] = JsonValue::Null;
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn mutable_element_index_rejects_out_of_range_without_growing_the_array() {
    JsonValue::Array(Vec::new())[0] = JsonValue::Null;
}
