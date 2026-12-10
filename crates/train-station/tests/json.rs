#![cfg(feature = "io")]

//! Version-1 JSON schema: literal token expectations, permanent fixtures and malformed input.
mod binary_support;
mod golden;
mod json_support;

use std::path::PathBuf;

use train_station::io::{IoErrorKind, JsonFormat, JsonOptions, JsonValue, LoadContext, TensorIo};
use train_station::{Bf16, Bool, C64, C128, Element, F16, SliceRange, Tensor, default_runtime};

use json_support::parse;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/v1")
        .join(format!("{name}.json"));
    std::fs::read_to_string(path).unwrap()
}

/// Emits compact and pretty documents, compares the data tokens with hand-written literals
/// (lexeme-exact through the document model) and requires a bit-exact reload.
fn exact<T: Element + Copy>(dtype: &str, (values, tokens): (&[T], &str), bits: impl Fn(T) -> u128) {
    let runtime = default_runtime().unwrap();
    let source = Tensor::from_slice(values).unwrap();
    let expected = parse(tokens);

    for format in [JsonFormat::Compact, JsonFormat::Pretty] {
        let text = source
            .to_json_with(&JsonOptions::default().with_format(format))
            .unwrap();
        let document = parse(&text);

        assert_eq!(document["format"].as_str(), Some("train-station.tensor"));
        assert_eq!(document["version"].as_u64(), Some(1));
        assert_eq!(document["dtype"].as_str(), Some(dtype));
        assert_eq!(document["encoding"].as_str(), Some("values"));
        assert_eq!(
            document["shape"],
            JsonValue::Array(vec![values.len().into()])
        );
        assert_eq!(document["data"], expected, "{dtype} tokens in {text}");
        assert_eq!(document.as_object().unwrap().len(), 6, "minimal output");

        let loaded = Tensor::from_json(&text, &LoadContext::new(&runtime)).unwrap();
        let got: Vec<u128> = loaded
            .to_vec::<T>()
            .unwrap()
            .into_iter()
            .map(&bits)
            .collect();

        let want: Vec<u128> = values.iter().copied().map(&bits).collect();
        assert_eq!(got, want, "{dtype} bit-exact reload");
    }
}

#[test]
fn every_builtin_emits_the_specified_tokens_and_reloads_bit_exactly() {
    exact("bool", (&[Bool(0), Bool(1)], "[false,true]"), |value| {
        value.0.into()
    });
    exact(
        "i8",
        (&[i8::MIN, -1, 0, i8::MAX], "[-128,-1,0,127]"),
        |value| value as u8 as u128,
    );
    exact("u8", (&[0u8, 255], "[0,255]"), u128::from);
    exact("i16", (&[i16::MIN, i16::MAX], "[-32768,32767]"), |value| {
        value as u16 as u128
    });
    exact("u16", (&[0u16, u16::MAX], "[0,65535]"), u128::from);
    exact(
        "i32",
        (&[i32::MIN, i32::MAX], "[-2147483648,2147483647]"),
        |value| value as u32 as u128,
    );
    exact("u32", (&[0u32, u32::MAX], "[0,4294967295]"), u128::from);

    let signed64 = r#"["-9223372036854775808","-1","0","9223372036854775807"]"#;
    exact("i64", (&[i64::MIN, -1, 0, i64::MAX], signed64), |value| {
        value as u64 as u128
    });
    exact(
        "u64",
        (&[0u64, u64::MAX], r#"["0","18446744073709551615"]"#),
        u128::from,
    );

    let signed128 =
        r#"["-170141183460469231731687303715884105728","170141183460469231731687303715884105727"]"#;
    exact("i128", (&[i128::MIN, i128::MAX], signed128), |value| {
        value as u128
    });

    let unsigned128 = r#"["0","340282366920938463463374607431768211455"]"#;
    exact("u128", (&[0u128, u128::MAX], unsigned128), |value| value);

    let single = [
        1.5f32,
        -0.0,
        f32::from_bits(0x7fc1_2345),
        f32::NEG_INFINITY,
        f32::from_bits(1),
        f32::MAX,
        f32::MIN_POSITIVE,
        16_777_216.0,
        0.1,
        f32::from_bits(0xffff_ffff),
        f32::from_bits(0x7f80_0001),
    ];
    let single_tokens = r#"[1.5,"bits:80000000","bits:7fc12345","bits:ff800000",1e-45,3.4028235e38,1.1754944e-38,16777216.0,0.1,"bits:ffffffff","bits:7f800001"]"#;
    exact("f32", (&single, single_tokens), |value| {
        value.to_bits().into()
    });

    let double = [
        0.1f64,
        -0.0,
        f64::from_bits(0x7ff0_0000_0000_0001),
        f64::INFINITY,
        f64::from_bits(1),
        f64::MAX,
        9_007_199_254_740_993.0,
        f64::from_bits(0xfff8_1234_5678_9abc),
    ];
    let double_tokens = r#"[0.1,"bits:8000000000000000","bits:7ff0000000000001","bits:7ff0000000000000",5e-324,1.7976931348623157e308,9007199254740992.0,"bits:fff8123456789abc"]"#;
    exact("f64", (&double, double_tokens), |value| {
        value.to_bits().into()
    });

    let half = [
        F16::from_bits(0x3c00),
        F16::from_bits(0x8000),
        F16::from_bits(0x7c01),
    ];
    let half_tokens = r#"["bits:3c00","bits:8000","bits:7c01"]"#;
    exact("f16", (&half, half_tokens), |value| value.to_bits().into());

    let brain = [Bf16::from_bits(0x3f80), Bf16::from_bits(0xffff)];
    exact("bf16", (&brain, r#"["bits:3f80","bits:ffff"]"#), |value| {
        value.to_bits().into()
    });

    let pairs = [
        C64::new(1.5, -0.0),
        C64::new(f32::from_bits(0x7fc1_2345), 2.0),
    ];
    let pair_tokens = r#"[[1.5,"bits:80000000"],["bits:7fc12345",2.0]]"#;
    exact("c64", (&pairs, pair_tokens), |value| {
        u128::from(value.re.to_bits()) << 32 | u128::from(value.im.to_bits())
    });

    let wide = [C128::new(0.1, f64::from_bits(0xfff8_1234_5678_9abc))];
    exact(
        "c128",
        (&wide, r#"[[0.1,"bits:fff8123456789abc"]]"#),
        |value| u128::from(value.re.to_bits()) << 64 | u128::from(value.im.to_bits()),
    );
}

#[test]
fn finite_float_spelling_matches_independent_shortest_decimal_search() {
    let mut singles = vec![f32::from_bits(1), f32::MIN_POSITIVE, f32::MAX, 0.0];
    let mut doubles = vec![f64::from_bits(1), f64::MIN_POSITIVE, f64::MAX, 0.0];

    // The .125 values admit equidistant shortest decimal spellings ending in .12 and .13.
    for value in [1e-7f32, 1e-6, 1e-5, 1e12, 1e13, 1e14, 131_072.0 + 0.125] {
        for bits in value.to_bits() - 1..=value.to_bits() + 1 {
            singles.extend([f32::from_bits(bits), -f32::from_bits(bits)]);
        }
    }

    for value in [
        1e-6f64,
        1e-5,
        1e-4,
        1e15,
        1e16,
        1e17,
        70_368_744_177_664.0 + 0.125,
    ] {
        for bits in value.to_bits() - 1..=value.to_bits() + 1 {
            doubles.extend([f64::from_bits(bits), -f64::from_bits(bits)]);
        }
    }

    let mut seed = 0x1234_5678_9abc_def0u64;
    for _ in 0..4096 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let single = f32::from_bits(seed as u32);
        let double = f64::from_bits(seed);
        if single.is_finite() && single != 0.0 {
            singles.push(single);
        }
        if double.is_finite() && double != 0.0 {
            doubles.push(double);
        }
    }

    for (source, expected) in [
        (
            Tensor::from_slice(&singles).unwrap(),
            format!(
                "[{}]",
                singles
                    .iter()
                    .map(|&value| {
                        shortest_decimal(value, (9, -6..=12), |text| {
                            text.parse::<f32>().unwrap().to_bits() == value.to_bits()
                        })
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        ),
        (
            Tensor::from_slice(&doubles).unwrap(),
            format!(
                "[{}]",
                doubles
                    .iter()
                    .map(|&value| {
                        shortest_decimal(value, (17, -5..=15), |text| {
                            text.parse::<f64>().unwrap().to_bits() == value.to_bits()
                        })
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        ),
    ] {
        let text = source.to_json().unwrap();
        let data = text
            .rsplit_once(r#""data":"#)
            .unwrap()
            .1
            .strip_suffix('}')
            .unwrap();
        assert_eq!(data, expected, "{} decimal tokens", source.dtype().name());
    }
}

// Independent slow oracle: round to successively more significant decimal digits until
// parsing recovers the original bits. Production starts from shortest Debug formatting.
fn shortest_decimal(
    value: impl std::fmt::LowerExp,
    (maximum, fixed): (usize, std::ops::RangeInclusive<i32>),
    round_trips: impl Fn(&str) -> bool,
) -> String {
    let scientific = (0..maximum)
        .map(|precision| format!("{value:.precision$e}"))
        .find(|text| round_trips(text))
        .unwrap();
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();

    if !fixed.contains(&exponent) {
        return format!("{mantissa}e{exponent:+}");
    }

    let (sign, mantissa) = mantissa
        .strip_prefix('-')
        .map_or(("", mantissa), |text| ("-", text));
    let digits = mantissa.replace('.', "");

    if exponent < 0 {
        return format!("{sign}0.{}{digits}", "0".repeat((-exponent - 1) as usize));
    }

    let whole = exponent as usize + 1;
    if whole >= digits.len() {
        return format!("{sign}{digits}{}.0", "0".repeat(whole - digits.len()));
    }

    format!("{sign}{}.{}", &digits[..whole], &digits[whole..])
}

macro_rules! expect_bits {
    ($name:literal, $type:ty, $bits:expr) => {{
        let runtime = default_runtime().unwrap();
        let loaded = Tensor::from_json(&fixture($name), &LoadContext::new(&runtime)).unwrap();
        let got: Vec<_> = loaded
            .to_vec::<$type>()
            .unwrap()
            .iter()
            .map($bits)
            .collect();
        got
    }};
}

#[test]
fn permanent_fixtures_load_independently_of_the_writer() {
    assert_eq!(expect_bits!("bool", Bool, |value| value.0), [1, 0, 0, 1]);
    assert_eq!(expect_bits!("i8", i8, |value| *value), [-128, -1, 0, 127]);
    assert_eq!(expect_bits!("u8", u8, |value| *value), [0, 255]);
    assert_eq!(
        expect_bits!("i16", i16, |value| *value),
        [i16::MIN, i16::MAX]
    );
    assert_eq!(expect_bits!("u16", u16, |value| *value), [0, u16::MAX]);
    assert_eq!(
        expect_bits!("i32", i32, |value| *value),
        [i32::MIN, i32::MAX]
    );
    assert_eq!(expect_bits!("u32", u32, |value| *value), [0, u32::MAX]);
    assert_eq!(
        expect_bits!("i64", i64, |value| *value),
        [i64::MIN, -1, 0, i64::MAX]
    );
    assert_eq!(expect_bits!("u64", u64, |value| *value), [0, u64::MAX]);
    assert_eq!(
        expect_bits!("i128", i128, |value| *value),
        [i128::MIN, i128::MAX]
    );
    assert_eq!(expect_bits!("u128", u128, |value| *value), [0, u128::MAX]);
    assert_eq!(
        expect_bits!("f32", f32, |value| value.to_bits()),
        [
            0x3fc0_0000,
            0x8000_0000,
            0x7fc1_2345,
            0xff80_0000,
            1,
            0x4b80_0000,
            0x4b80_0001
        ]
    );
    assert_eq!(
        expect_bits!("f64", f64, |value| value.to_bits()),
        [
            0x3fb9_9999_9999_999a,
            1 << 63,
            0x7ff0_0000_0000_0001,
            0xfff8_1234_5678_9abc
        ]
    );
    assert_eq!(
        expect_bits!("f16", F16, |value| value.to_bits()),
        [0x3c00, 0x8000, 0x7c01]
    );
    assert_eq!(
        expect_bits!("bf16", Bf16, |value| value.to_bits()),
        [0x3f80, 0x8000, 0x7f81]
    );
    assert_eq!(
        expect_bits!("c64", C64, |value| (value.re.to_bits(), value.im.to_bits())),
        [(0x3fc0_0000, 0x8000_0000), (0x7fc1_2345, 0x4000_0000)]
    );
    assert_eq!(
        expect_bits!("c128", C128, |value| (
            value.re.to_bits(),
            value.im.to_bits()
        )),
        [(0x3fb9_9999_9999_999a, 0xfff8_1234_5678_9abc)]
    );

    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let scalar = Tensor::from_json(&fixture("scalar"), &context).unwrap();
    assert_eq!(
        (scalar.shape().len(), scalar.to_vec::<i32>().unwrap()),
        (0, vec![7])
    );
    let empty = Tensor::from_json(&fixture("empty"), &context).unwrap();
    assert_eq!((empty.shape(), empty.numel()), (&[2, 0][..], 0));

    for name in ["shuffled-data-first", "escaped-keys", "whitespace"] {
        let loaded = Tensor::from_json(&fixture(name), &context).unwrap();
        assert!(loaded.numel() >= 1, "{name}");
    }

    let shuffled = Tensor::from_json(&fixture("shuffled-data-first"), &context).unwrap();
    assert_eq!(shuffled.shape(), [2, 3]);
    assert_eq!(shuffled.to_vec::<u8>().unwrap(), [1, 2, 3, 4, 5, 6]);
    let whitespace = Tensor::from_json(&fixture("whitespace"), &context).unwrap();
    assert_eq!(whitespace.to_vec::<i8>().unwrap(), [1, -2]);
}

/// Decimal to binary32 must round once at the target width; rounding through binary64 first
/// gives 16777216 for the second halfway-adjacent case.
#[test]
fn f32_decimals_round_directly_at_binary32_width() {
    let runtime = default_runtime().unwrap();
    let load = |token: &str, dtype: &str| {
        let text = format!(
            r#"{{"format":"train-station.tensor","version":1,"dtype":"{dtype}","shape":[1],"encoding":"values","data":[{token}]}}"#
        );
        Tensor::from_json(&text, &LoadContext::new(&runtime))
    };
    let f32_bits = |token: &str| load(token, "f32").unwrap().to_vec::<f32>().unwrap()[0].to_bits();
    let f64_bits = |token: &str| load(token, "f64").unwrap().to_vec::<f64>().unwrap()[0].to_bits();

    assert_eq!(
        f32_bits("16777217.0"),
        0x4b80_0000,
        "exact tie rounds to even"
    );
    assert_eq!(
        f32_bits("16777217.000000001"),
        0x4b80_0001,
        "above the tie only as a decimal"
    );
    assert_eq!(f32_bits("16777216.999999999"), 0x4b80_0000);
    assert_eq!(f32_bits("16777219.0"), 0x4b80_0002, "tie to even upward");
    assert_eq!(
        f32_bits("16777217"),
        0x4b80_0000,
        "integer token ties to even"
    );
    assert_eq!(
        f32_bits("3.40282356e38"),
        0x7f7f_ffff,
        "below the overflow tie"
    );
    assert_eq!(f32_bits("1.4e-45"), 1);
    assert_eq!(f32_bits("7e-46"), 0, "below half the smallest subnormal");
    assert_eq!(f32_bits("1E2"), 100f32.to_bits());
    assert_eq!(f32_bits("-0.0"), 0x8000_0000);
    assert_eq!(
        f64_bits("9007199254740993.0"),
        0x4340_0000_0000_0000,
        "f64 tie to even"
    );
    assert_eq!(
        f64_bits("9007199254740993.000000000000001"),
        0x4340_0000_0000_0001
    );

    for overflow in ["3.4028236e38", "1e39", "1e999999999999"] {
        assert_eq!(
            load(overflow, "f32").err().unwrap().kind(),
            IoErrorKind::MalformedData
        );
    }

    assert_eq!(
        load("1.7976931348623159e308", "f64").err().unwrap().kind(),
        IoErrorKind::MalformedData
    );
}

#[test]
fn views_empty_scalar_and_high_rank_serialize_logical_values() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let base = Tensor::from_iter((0..12).map(|value| value as f32), &[3, 4]).unwrap();
    let transposed = base.transpose(0, 1).unwrap();
    let sliced = base
        .slice(0, SliceRange::new(1, 3))
        .unwrap()
        .slice(1, SliceRange::new(1, 3))
        .unwrap();

    for (view, shape, values) in [
        (
            transposed,
            vec![4, 3],
            vec![0., 4., 8., 1., 5., 9., 2., 6., 10., 3., 7., 11.],
        ),
        (sliced, vec![2, 2], vec![5., 6., 9., 10.]),
    ] {
        let document = parse(view.to_json().unwrap());
        assert_eq!(
            document["shape"],
            JsonValue::Array(shape.iter().copied().map(JsonValue::from).collect())
        );
        let loaded = Tensor::from_json(&view.to_json().unwrap(), &context).unwrap();
        assert_eq!(loaded.shape(), shape);
        assert_eq!(loaded.to_vec::<f32>().unwrap(), values);
    }

    let high: Vec<usize> = (0..10).map(|axis| 1 + usize::from(axis == 4)).collect();
    let tensor = Tensor::from_iter([3.0f32, 4.0], &high).unwrap();
    let loaded = Tensor::from_json(&tensor.to_json().unwrap(), &context).unwrap();
    assert_eq!(
        (loaded.shape(), loaded.to_vec::<f32>().unwrap()),
        (&high[..], vec![3.0, 4.0])
    );

    for shape in [vec![0usize], vec![2, 0, 3], vec![]] {
        let count: usize = shape.iter().product();
        let tensor = Tensor::from_iter((0..count).map(|value| value as i32), &shape).unwrap();
        let text = tensor.to_json().unwrap();
        assert_eq!(parse(&text)["data"].as_array().unwrap().len(), count);
        let loaded = Tensor::from_json(&text, &context).unwrap();
        assert_eq!(loaded.shape(), shape);
        assert_eq!(loaded.numel(), count);
    }
}
