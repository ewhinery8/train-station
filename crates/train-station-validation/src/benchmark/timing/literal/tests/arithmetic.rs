//! `add`, `sub`, `mul` and true `div` literal rows: a dtype per operand, class A and class B,
//! layouts and value patterns. Bool subtraction is refused. An integer divisor of true `div`
//! is never zero. No row is scheduled here.

use super::{DivisorClass, Literal, Pattern, item as literal_item};
use crate::benchmark::scopes::WorkItem;
use crate::worker::{TimingPattern, TimingScope};

const ARITHMETIC: [&str; 4] = ["add", "sub", "mul", "div"];
const PATTERNS: [Pattern; 4] = [
    Pattern::Ones,
    Pattern::Varied,
    Pattern::Mixed,
    Pattern::Special,
];
const INTEGERS: [&str; 8] = ["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"];

fn named(operation: &'static str, dtypes: [&'static str; 2], pattern: Pattern) -> WorkItem {
    let mut item = literal_item(operation, (1, [8, 1, 1]), (1, [8, 1, 1]));
    item.literal = Some(Literal::new(dtypes, pattern, 0));
    item
}

fn imported(item: &WorkItem) -> crate::Fixture {
    let encoded = Literal::of(item).unwrap().encode(item).unwrap();
    let fixture =
        crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS).unwrap();
    fixture
        .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
        .unwrap();
    fixture
}

#[test]
fn the_four_operations_must_name_a_literal_and_cannot_use_a_fmod_panel() {
    for operation in ARITHMETIC {
        assert!(
            Literal::of(&literal_item(operation, (1, [4, 1, 1]), (1, [4, 1, 1]))).is_err(),
            "{operation}"
        );
        assert!(
            Literal::of(&named(operation, ["f16", "i64"], Pattern::Varied)).is_ok(),
            "{operation}"
        );

        let mut panel = named(operation, ["f32", "f32"], Pattern::Varied);
        panel.literal = Some(Literal::new(
            ["f32", "f32"],
            Pattern::Fmod(TimingPattern::FmodVaried),
            0,
        ));
        assert!(Literal::of(&panel).is_err(), "{operation}");
    }
}

#[test]
fn each_operand_keeps_its_dtype_across_patterns_orders_and_layouts() {
    let pairs = [
        ["f16", "i64"],
        ["i32", "bf16"],
        ["u8", "f32"],
        ["f64", "f16"],
        ["bool", "f16"],
        ["i64", "bool"],
        ["f32", "f64"],
    ];
    let mut rows = 0;

    for operation in ["add", "mul", "div"] {
        for dtypes in pairs {
            for pattern in PATTERNS {
                for layout in [
                    ((1u8, [17u32, 1, 1]), (1u8, [17, 1, 1])),
                    ((1, [17, 1, 1]), (1, [1, 1, 1])),
                    ((2, [3, 1, 1]), (2, [1, 17, 1])),
                ] {
                    let mut item = literal_item(operation, layout.0, layout.1);
                    item.literal = Some(Literal::new(dtypes, pattern, 1).transposed());
                    let fixture = imported(&item);

                    assert_eq!(fixture.bases()[0].dtype(), dtypes[0], "{operation}");
                    assert_eq!(fixture.bases()[1].dtype(), dtypes[1], "{operation}");
                    rows += 1;
                }
            }
        }
    }

    assert_eq!(rows, 3 * pairs.len() * PATTERNS.len() * 3);
}

#[test]
fn bool_subtraction_is_refused_and_other_bool_rows_import() {
    for dtypes in [["bool", "f16"], ["i32", "bool"], ["bool", "bool"]] {
        let item = named("sub", dtypes, Pattern::Varied);
        assert!(
            Literal::of(&item).unwrap().encode(&item).is_err(),
            "{dtypes:?}"
        );

        for operation in ["add", "mul", "div"] {
            let item = named(operation, dtypes, Pattern::Mixed);
            assert_eq!(imported(&item).bases()[0].dtype(), dtypes[0], "{operation}");
        }
    }

    let plain = named("sub", ["f16", "i32"], Pattern::Special);
    assert_eq!(imported(&plain).bases().len(), 2);
}

#[test]
fn class_b_selects_one_second_element_and_an_integer_divisor_is_never_zero() {
    for operation in ["mul", "div"] {
        for pattern in PATTERNS {
            let single = literal_item(operation, (1, [8, 1, 1]), (1, [1, 1, 1]));
            let vector = literal_item(operation, (1, [8, 1, 1]), (1, [8, 1, 1]));

            assert_eq!(DivisorClass::of(&single), DivisorClass::Single);
            assert_eq!(DivisorClass::of(&vector), DivisorClass::Vector);

            let bytes = |item: &WorkItem, phase: usize| {
                let mut item = item.clone();
                item.literal = Some(Literal::new(["i32", "i32"], pattern, phase));
                imported(&item).bases()[1].bytes().to_vec()
            };

            if pattern != Pattern::Ones {
                assert_ne!(
                    bytes(&single, 0),
                    bytes(&single, 2),
                    "{operation} {pattern:?}"
                );
            }

            assert_eq!(
                bytes(&vector, 0),
                bytes(&vector, 2),
                "{operation} {pattern:?}"
            );
        }
    }
    let mut divisors = 0;

    for dtype in INTEGERS {
        let width = match dtype {
            "i8" | "u8" => 1,
            "i16" | "u16" => 2,
            "i32" | "u32" => 4,
            _ => 8,
        };

        for pattern in PATTERNS {
            for phase in [0, 3] {
                for right in [(1u8, [1u32, 1, 1]), (1, [8, 1, 1])] {
                    let mut item = literal_item("div", (1, [8, 1, 1]), right);
                    item.literal = Some(Literal::new([dtype, dtype], pattern, phase));
                    let bytes = imported(&item).bases()[1].bytes().to_vec();

                    assert!(
                        bytes
                            .chunks(width)
                            .all(|word| word.iter().any(|byte| *byte != 0)),
                        "{dtype} {pattern:?} {phase}"
                    );
                    divisors += 1;
                }
            }
        }
    }

    assert_eq!(divisors, INTEGERS.len() * PATTERNS.len() * 2 * 2);
}

#[test]
fn transposed_and_float_patterns_import_with_non_unit_strides() {
    let mut item = literal_item("add", (2, [4, 6, 1]), (2, [4, 6, 1]));
    item.literal = Some(Literal::new(["bf16", "f32"], Pattern::Mixed, 0).transposed());
    let fixture = imported(&item);

    assert_eq!(fixture.tensors()[0].byte_strides(), [2, 8]);
    assert_eq!(fixture.tensors()[1].byte_strides(), [4, 16]);

    let mut distinct = Vec::new();
    for pattern in PATTERNS {
        let mut item = literal_item("sub", (1, [16, 1, 1]), (1, [16, 1, 1]));
        item.literal = Some(Literal::new(["f64", "f16"], pattern, 0));
        distinct.push(imported(&item).bases()[0].bytes().to_vec());
    }

    for (index, bytes) in distinct.iter().enumerate() {
        assert!(distinct[index + 1..].iter().all(|other| other != bytes));
    }
}

#[test]
fn a_wide_literal_add_uses_the_literal_wire() {
    let mut item = literal_item("add", (1, [4_000_000, 1, 1]), (1, [4_000_000, 1, 1]));
    item.literal = Some(Literal::new(["f64", "f64"], Pattern::Varied, 0));
    let request = crate::benchmark::timing::request(&item, (1, 0, 0));

    assert_eq!(request.operation_name(), "add");
    assert_eq!(request.timing().unwrap().tracking(), 0);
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
    assert_eq!(fixture.bases()[0].bytes().len(), 32_000_000);
}

#[test]
fn generated_add_sub_mul_div_requests_stay_byte_identical() {
    let hardware = train_station::runtime::HardwareProfile::detect();
    let items = crate::benchmark::scopes::schedule(
        &hardware,
        &[
            TimingScope::ForwardWarm,
            TimingScope::ForwardBackward,
            TimingScope::BackwardOnly,
            TimingScope::RetainedBackward,
        ],
    );

    let names = [
        "add", "sub", "mul", "div", "add_f64", "sub_f64", "mul_f64", "div_f64", "add_int",
        "sub_int", "mul_int", "div_int",
    ];
    let mut counts = [0u32; 12];

    // The same-dtype literals are a separate clock lineage (`arithmetic-literal`).
    for item in items
        .iter()
        .filter(|item| names.contains(&item.operation) && item.literal.is_none())
    {
        assert!(!crate::worker::is_literal_binary_row(item.operation, false));

        let request = crate::benchmark::timing::request(item, (7, 2, 0));
        assert!(request.fixture().is_empty(), "{}", item.case_id);
        assert_eq!(
            request.timing().unwrap().tracking(),
            item.tracking,
            "{}",
            item.case_id
        );

        let ticket = crate::worker::TimingTicket::new(item.scope, 7, item.workers)
            .with_warmup(2)
            .with_mutant(crate::worker::TimingMutant::None)
            .with_owners(0)
            .with_tracking(item.tracking)
            .with_pattern(item.pattern)
            .with_shape((item.rank_a, item.dims_a), (item.rank_b, item.dims_b));

        let frozen = crate::worker::CaseRequest::new(
            item.case_id.clone(),
            (item.operation, "1.0.0"),
            (item.attributes.to_vec(), Vec::new()),
        )
        .with_timing(ticket);

        assert_eq!(
            request
                .encode(crate::worker::ProtocolLimits::DEFAULT)
                .unwrap(),
            frozen
                .encode(crate::worker::ProtocolLimits::DEFAULT)
                .unwrap(),
            "{}",
            item.case_id
        );

        counts[names
            .iter()
            .position(|name| *name == item.operation)
            .unwrap()] += 1;
    }

    assert!(counts.iter().all(|count| *count > 0), "{counts:?}");
}

#[test]
fn comparison_div_trunc_and_fmod_literals_keep_their_encodings() {
    let eq = literal_item("eq", (1, [8, 1, 1]), (1, [8, 1, 1]));
    let ones = Literal::of(&eq).unwrap().encode(&eq).unwrap();

    assert_eq!(
        ones,
        Literal::new(["f32", "f32"], Pattern::Ones, 0)
            .encode(&eq)
            .unwrap()
    );

    let mut trunc = literal_item("div_trunc", (1, [8, 1, 1]), (1, [1, 1, 1]));
    trunc.literal = Some(Literal::new(["f16", "i32"], Pattern::Varied, 2));
    let trunc_bytes = Literal::of(&trunc).unwrap().encode(&trunc).unwrap();
    assert_eq!(
        trunc_bytes,
        Literal::new(["f16", "i32"], Pattern::Varied, 2)
            .encode(&trunc)
            .unwrap()
    );

    let mut fmod = literal_item("fmod", (1, [8, 1, 1]), (1, [8, 1, 1]));
    fmod.literal = Some(Literal::new(
        ["f32", "f32"],
        Pattern::Fmod(TimingPattern::FmodVaried),
        0,
    ));

    let encoded = Literal::of(&fmod).unwrap().encode(&fmod).unwrap();
    let fixture =
        crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS).unwrap();
    assert_eq!(
        fixture.bases()[0].bytes(),
        [-31.75f32, -5.25, -0.5, -0.0, 0.0, 0.5, 5.25, 31.75]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
}
