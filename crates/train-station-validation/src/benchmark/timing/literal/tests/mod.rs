//! The literal generator keeps the six comparisons' bytes and gives `div_trunc` legal operands.

use super::{DivisorClass, Literal, Pattern};
use crate::benchmark::scopes::WorkItem;
use crate::worker::TimingScope;

const FLOATS: [&str; 4] = ["f32", "f64", "f16", "bf16"];
const INTEGERS: [&str; 8] = ["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"];
const PATTERNS: [Pattern; 4] = [
    Pattern::Ones,
    Pattern::Varied,
    Pattern::Mixed,
    Pattern::Special,
];

fn item(operation: &'static str, left: (u8, [u32; 3]), right: (u8, [u32; 3])) -> WorkItem {
    WorkItem {
        scope: TimingScope::ForwardWarm,
        rank_a: left.0,
        dims_a: left.1,
        rank_b: right.0,
        dims_b: right.1,
        tracking: 0,
        ..WorkItem::base(format!("{operation}-literal"), operation, "tiny")
    }
}

/// The encoding the comparison clocks used before the generator: F32 ones with row-major strides.
fn frozen_comparison_bytes(item: &WorkItem) -> Vec<u8> {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (id, rank, dimensions) in [
        ("left", item.rank_a, item.dims_a),
        ("right", item.rank_b, item.dims_b),
    ] {
        let shape: Vec<usize> = dimensions[..usize::from(rank)]
            .iter()
            .map(|&dim| dim as usize)
            .collect();
        let count = shape.iter().product::<usize>();
        let mut strides = vec![4isize; shape.len()];

        for axis in (1..shape.len()).rev() {
            strides[axis - 1] = strides[axis] * shape[axis] as isize;
        }

        bases.push(crate::StorageBase::typed(
            id,
            "f32",
            (shape.clone(), 1f32.to_le_bytes().repeat(count)),
        ));
        tensors.push(crate::FixtureTensor::new(
            id,
            crate::TensorLayout {
                shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            crate::TensorIdentity {
                base_id: id.into(),
                leaf_id: None,
                view_recipe: crate::ViewRecipe::Identity,
            },
        ));
    }

    crate::Fixture::new(bases, tensors)
        .encode_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
        .unwrap()
}

#[test]
fn comparison_literals_are_byte_identical_to_the_frozen_f32_ones_encoding() {
    let mut checked = 0;

    for operation in ["eq", "ne", "lt", "le", "gt", "ge"] {
        for (left, right) in [
            ((1, [8, 1, 1]), (1, [8, 1, 1])),
            ((1, [65_537, 1, 1]), (1, [65_537, 1, 1])),
            ((2, [3, 5, 1]), (1, [5, 1, 1])),
            ((2, [3, 5, 1]), (0, [1, 1, 1])),
        ] {
            let item = item(operation, left, right);
            assert_eq!(
                Literal::of(&item).unwrap().encode(&item).unwrap(),
                frozen_comparison_bytes(&item),
                "{operation}"
            );

            let request = crate::benchmark::timing::request(&item, (1, 0, 0));
            assert_eq!(request.fixture(), frozen_comparison_bytes(&item));
            checked += 1;
        }
    }

    assert_eq!(checked, 24);
}

#[test]
fn divisor_class_is_a_layout_fact_of_the_divisor() {
    let vector = item("div_trunc", (1, [8, 1, 1]), (1, [8, 1, 1]));
    let single = item("div_trunc", (1, [8, 1, 1]), (1, [1, 1, 1]));
    let scalar = item("div_trunc", (1, [8, 1, 1]), (0, [1, 1, 1]));

    assert_eq!(DivisorClass::of(&vector), DivisorClass::Vector);
    assert_eq!(DivisorClass::of(&single), DivisorClass::Single);
    assert_eq!(DivisorClass::of(&scalar), DivisorClass::Vector);
}

fn decode(dtype: &str, bytes: &[u8]) -> Vec<f64> {
    match dtype {
        "f32" => bytes
            .chunks(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()) as f64)
            .collect(),
        "f64" => bytes
            .chunks(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
            .collect(),
        "f16" => bytes
            .chunks(2)
            .map(|chunk| {
                train_station::F16(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32() as f64
            })
            .collect(),
        "bf16" => bytes
            .chunks(2)
            .map(|chunk| {
                train_station::Bf16(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32() as f64
            })
            .collect(),
        integer => {
            let width = crate::fixture::width_of_name(integer);
            let signed = integer.starts_with('i');

            bytes
                .chunks(width)
                .map(|chunk| {
                    let mut word = [0u8; 16];
                    word[..width].copy_from_slice(chunk);
                    if signed && chunk[width - 1] & 0x80 != 0 {
                        word[width..].fill(0xFF);
                    }
                    i128::from_le_bytes(word) as f64
                })
                .collect()
        }
    }
}

#[test]
fn every_dtype_class_and_pattern_has_legal_non_zero_finite_divisors() {
    let mut rows = 0;

    for dtype in FLOATS.into_iter().chain(INTEGERS) {
        for pattern in PATTERNS {
            for (right, class) in [
                ((1u8, [37u32, 1, 1]), DivisorClass::Vector),
                ((1, [1, 1, 1]), DivisorClass::Single),
            ] {
                for phase in [0, 3] {
                    let item = item("div_trunc", (1, [37, 1, 1]), right);
                    assert_eq!(DivisorClass::of(&item), class);

                    let literal = Literal::new([dtype, dtype], pattern, phase);
                    let encoded = literal.encode(&item).unwrap();
                    let fixture = crate::Fixture::decode_with(
                        &encoded,
                        crate::worker::LITERAL_BINARY_TIMING_LIMITS,
                    )
                    .unwrap();
                    let [dividend, divisor] = fixture.bases() else {
                        panic!("two operands");
                    };

                    assert_eq!(dividend.dtype(), dtype);
                    let counts = [37, if class == DivisorClass::Single { 1 } else { 37 }];
                    let operands = [dividend, divisor].map(|base| decode(dtype, base.bytes()));
                    assert_eq!([operands[0].len(), operands[1].len()], counts);

                    for value in &operands[1] {
                        assert!(value.is_finite() && *value != 0.0, "{dtype} {pattern:?}");
                        if INTEGERS.contains(&dtype) {
                            assert!(*value != -1.0, "{dtype} {pattern:?}");
                        }
                    }

                    fixture
                        .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                        .unwrap();
                    rows += 1;
                }
            }
        }
    }

    assert_eq!(rows, 12 * 4 * 2 * 2);
}

#[test]
fn patterns_differ_and_special_floats_cover_nonfinite_dividends() {
    let item = item("div_trunc", (1, [40, 1, 1]), (1, [40, 1, 1]));
    let bytes = PATTERNS.map(|pattern| {
        Literal::new(["f32", "f32"], pattern, 0)
            .encode(&item)
            .unwrap()
    });

    for first in 0..bytes.len() {
        for second in first + 1..bytes.len() {
            assert_ne!(bytes[first], bytes[second], "{first} {second}");
        }
    }

    let fixture =
        crate::Fixture::decode_with(&bytes[3], crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap();
    let dividends = decode("f32", fixture.bases()[0].bytes());

    assert!(dividends.iter().any(|value| value.is_nan()));
    assert!(dividends.contains(&f64::INFINITY));
    assert!(dividends.contains(&f64::NEG_INFINITY));
    assert!(
        dividends
            .iter()
            .any(|value| value.to_bits() == (-0.0f64).to_bits())
    );
}

#[test]
fn unsupported_literal_dtypes_are_rejected() {
    let item = item("div_trunc", (1, [4, 1, 1]), (1, [4, 1, 1]));
    // Bool became a literal dtype with the `fmod` rows.
    for dtype in ["c64", "c128", "i128", "u128", "f8"] {
        assert!(
            Literal::new([dtype, "f32"], Pattern::Varied, 0)
                .encode(&item)
                .is_err(),
            "{dtype}"
        );
        assert!(
            Literal::new(["f32", dtype], Pattern::Varied, 0)
                .encode(&item)
                .is_err(),
            "{dtype}"
        );
    }
}

#[test]
fn div_trunc_requests_use_the_literal_wire_and_the_candidate_identity() {
    let mut item = item("div_trunc", (1, [8, 1, 1]), (1, [8, 1, 1]));
    item.literal = Some(Literal::new(["f32", "f32"], Pattern::Varied, 0));

    let request = crate::benchmark::timing::request(&item, (1, 0, 0));
    assert_eq!(request.operation_name(), "div_trunc");
    assert_eq!(request.timing().unwrap().tracking(), 0);
    assert!(!request.fixture().is_empty());

    item.dims_a = [4_000_000, 1, 1];
    item.dims_b = item.dims_a;

    let request = crate::benchmark::timing::request(&item, (1, 0, 0));
    assert!(request.fixture().len() > crate::worker::ProtocolLimits::DEFAULT.max_frame());
    assert!(
        request
            .encode(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap()
            .len()
            < crate::worker::LITERAL_BINARY_TIMING_LIMITS.max_frame()
    );

    let (fixture, seed) = crate::worker::fixture_snapshot(&request, false).unwrap();
    assert!(seed.is_none());
    assert_eq!(fixture.bases()[0].bytes().len(), 16_000_000);

    // The generated-fixture I32 row keeps its own name, default wire and no literal.
    let int_item = item_with_int();
    assert!(
        crate::benchmark::timing::request(&int_item, (1, 0, 0))
            .fixture()
            .is_empty()
    );

    assert!(crate::worker::is_exact_literal_binary("div_trunc"));
    assert!(!crate::worker::is_exact_literal_binary("div_trunc_int"));
    assert!(!crate::worker::is_exact_literal_binary("div"));

    // `fmod` is a per-row fact (a carried literal), never a name: see the `fmod` child module.
    assert!(!crate::worker::is_exact_literal_binary("fmod"));
    assert!(!crate::worker::is_exact_literal_binary("fmod_int"));
}

fn item_with_int() -> WorkItem {
    item("div_trunc_int", (1, [8, 1, 1]), (1, [8, 1, 1]))
}

#[test]
fn div_trunc_rows_must_name_their_literal_and_class_b_selects_by_phase() {
    let unnamed = item("div_trunc", (1, [8, 1, 1]), (1, [8, 1, 1]));
    assert!(Literal::of(&unnamed).is_err());
    assert!(Literal::of(&item("eq", (1, [8, 1, 1]), (1, [8, 1, 1]))).is_ok());

    let divisor_bytes = |item: &WorkItem, phase: usize| {
        let encoded = Literal::new(["f32", "f32"], Pattern::Special, phase)
            .encode(item)
            .unwrap();
        let fixture =
            crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                .unwrap();
        fixture.bases()[1].bytes().to_vec()
    };
    let single = item("div_trunc", (1, [8, 1, 1]), (1, [1, 1, 1]));
    let vector = item("div_trunc", (1, [8, 1, 1]), (1, [8, 1, 1]));

    assert_ne!(divisor_bytes(&single, 0), divisor_bytes(&single, 2));
    assert_eq!(divisor_bytes(&vector, 0), divisor_bytes(&vector, 2));
}

mod fmod;

mod arithmetic;
