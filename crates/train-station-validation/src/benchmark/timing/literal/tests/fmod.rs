//! `fmod` literal rows: frozen panels narrowed per dtype, legal integer/Bool operands, the
//! per-row identity of the request and the byte-identity of the generated rows.

use super::{Literal, Pattern, item};
use crate::benchmark::scopes::WorkItem;
use crate::worker::{TimingPattern, TimingScope};

const PANELS: [TimingPattern; 6] = [
    TimingPattern::FmodVaried,
    TimingPattern::FmodHuge,
    TimingPattern::FmodMixed8,
    TimingPattern::FmodMixed128,
    TimingPattern::FmodSubnormal,
    TimingPattern::FmodSpecial,
];
const FLOATS: [&str; 4] = ["f32", "f64", "f16", "bf16"];
const INTEGERS: [&str; 8] = ["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"];

fn fmod_item(left: (u8, [u32; 3]), right: (u8, [u32; 3])) -> WorkItem {
    item("fmod", left, right)
}

fn operands(
    dtypes: [&'static str; 2],
    (panel, phase): (TimingPattern, usize),
    item: &WorkItem,
) -> [Vec<u8>; 2] {
    let encoded = Literal::new(dtypes, Pattern::Fmod(panel), phase)
        .encode(item)
        .unwrap();
    let fixture =
        crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS).unwrap();
    fixture
        .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
        .unwrap();

    [0, 1].map(|side| fixture.bases()[side].bytes().to_vec())
}

#[test]
fn f32_rows_carry_the_frozen_leaf_bits_of_every_panel() {
    let mut checked = 0;

    for panel in PANELS {
        for phase in [0, 3] {
            let item = fmod_item((1, [137, 1, 1]), (1, [1, 1, 1]));
            let [left, right] = operands(["f32", "f32"], (panel, phase), &item);
            let expect = |role: usize, count: usize, phase: usize| -> Vec<u8> {
                (0..count)
                    .flat_map(|index| panel.input_value(role, index + phase).to_le_bytes())
                    .collect()
            };

            assert_eq!(left, expect(0, 137, 0), "{panel:?}");
            // The `[1]` divisor selects its one element by phase.
            assert_eq!(right, expect(1, 1, phase), "{panel:?} {phase}");
            checked += 1;
        }
    }

    assert_eq!(checked, 12);

    // The varied panel in its first lanes, written out independently of the generator.
    let item = fmod_item((1, [8, 1, 1]), (1, [8, 1, 1]));
    let [left, right] = operands(["f32", "f32"], (TimingPattern::FmodVaried, 0), &item);
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .chunks(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    };
    assert_eq!(
        floats(&left),
        [-31.75, -5.25, -0.5, -0.0, 0.0, 0.5, 5.25, 31.75]
    );
    assert_eq!(floats(&right), [0.3, -2.0, 3.0, -5.0, 5.0, 3.0, -2.0, 0.3]);
}

#[test]
fn f64_widens_exactly_and_keeps_nan_sign_and_payload() {
    let item = fmod_item((1, [8, 1, 1]), (1, [8, 1, 1]));
    let [left, right] = operands(["f64", "f64"], (TimingPattern::FmodSpecial, 0), &item);
    let words = |bytes: &[u8]| -> Vec<u64> {
        bytes
            .chunks(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    };

    // F32 0x7fc00123 -> 0x7ff8002460000000; 0xffc05678 -> 0xfff80acf00000000; infinities, zeros, +-1 exact.
    assert_eq!(
        words(&left),
        [
            0x7ff8_0024_6000_0000,
            1f64.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            0,
            (-0.0f64).to_bits(),
            1f64.to_bits(),
            (-1f64).to_bits(),
        ]
    );
    assert_eq!(
        words(&right),
        [
            3f64.to_bits(),
            0xfff8_0acf_0000_0000,
            3f64.to_bits(),
            f64::INFINITY.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            f64::INFINITY.to_bits(),
            f64::INFINITY.to_bits(),
        ]
    );

    // Every finite F32 leaf of every panel widens to the same value.
    for panel in PANELS {
        let item = fmod_item((1, [128, 1, 1]), (1, [128, 1, 1]));
        let wide = operands(["f64", "f64"], (panel, 0), &item);

        for (role, bytes) in wide.iter().enumerate() {
            for (index, chunk) in bytes.chunks(8).enumerate() {
                let leaf = panel.input_value(role, index);
                let value = f64::from_le_bytes(chunk.try_into().unwrap());

                if leaf.is_nan() {
                    assert!(value.is_nan());
                } else {
                    assert_eq!(value, f64::from(leaf), "{panel:?} {role} {index}");
                }
            }
        }
    }
}

#[test]
fn half_rows_round_to_nearest_even_and_record_the_overflow_underflow_and_nan_classes() {
    let half = |dtype: &str, bytes: &[u8]| -> Vec<u16> {
        let _ = dtype;
        bytes
            .chunks(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    };

    let item = fmod_item((1, [4, 1, 1]), (1, [4, 1, 1]));

    // Huge: dividend 0x7f7fffff overflows to a signed infinity, divisor 1 is exact.
    let [left, right] = operands(["f16", "f16"], (TimingPattern::FmodHuge, 0), &item);
    assert_eq!(half("f16", &left), [0x7c00, 0xfc00, 0x7c00, 0xfc00]);
    assert_eq!(half("f16", &right), [0x0000, 0x8000, 0x0000, 0x8000]);
    let [left, right] = operands(["bf16", "bf16"], (TimingPattern::FmodHuge, 0), &item);
    assert_eq!(half("bf16", &left), [0x7f80, 0xff80, 0x7f80, 0xff80]);
    assert_eq!(half("bf16", &right), [0x0000, 0x8000, 0x0000, 0x8000]);

    // Subnormal F32 leaves (bits 1..63) are far below both half minima: signed zeros, so a zero
    // half divisor (a legal NaN quotient) appears for floats.
    let item = fmod_item((1, [8, 1, 1]), (1, [8, 1, 1]));
    for dtype in ["f16", "bf16"] {
        let [left, right] = operands([dtype, dtype], (TimingPattern::FmodSubnormal, 0), &item);
        for bytes in [left, right] {
            for (lane, bits) in half(dtype, &bytes).into_iter().enumerate() {
                assert_eq!(
                    bits,
                    if lane % 2 == 0 { 0 } else { 0x8000 },
                    "{dtype} {lane}"
                );
            }
        }
    }

    // Special: NaN stays NaN (payload fixed by the library conversion), infinities and +-1 are exact.
    let [left, right] = operands(["f16", "f16"], (TimingPattern::FmodSpecial, 0), &item);
    let (left, right) = (half("f16", &left), half("f16", &right));
    assert!(left[0] & 0x7c00 == 0x7c00 && left[0] & 0x03ff != 0);
    assert_eq!(
        &left[1..],
        [0x3c00, 0x7c00, 0xfc00, 0, 0x8000, 0x3c00, 0xbc00]
    );
    assert_eq!(right[0], 0x4200);
    assert!(right[1] & 0x7c00 == 0x7c00 && right[1] & 0x03ff != 0 && right[1] & 0x8000 != 0);
    assert_eq!(
        &right[2..],
        [0x4200, 0x7c00, 0x7c00, 0xfc00, 0x7c00, 0x7c00]
    );
    let [left, right] = operands(["bf16", "bf16"], (TimingPattern::FmodSpecial, 0), &item);
    let (left, right) = (half("bf16", &left), half("bf16", &right));
    assert!(left[0] & 0x7f80 == 0x7f80 && left[0] & 0x007f != 0);
    assert_eq!(
        &left[1..],
        [0x3f80, 0x7f80, 0xff80, 0, 0x8000, 0x3f80, 0xbf80]
    );
    assert_eq!(right[0], 0x4040);
    assert!(right[1] & 0x7f80 == 0x7f80 && right[1] & 0x007f != 0 && right[1] & 0x8000 != 0);

    // The varied panel's divisor 0.3 is the nearest half value.
    let [_, right] = operands(["f16", "bf16"], (TimingPattern::FmodVaried, 0), &item);
    assert_eq!(
        u16::from_le_bytes(right[..2].try_into().unwrap()),
        train_station::Bf16::from_f32(0.3).0
    );
}

fn integers(dtype: &str, bytes: &[u8]) -> Vec<i128> {
    let width = crate::fixture::width_of_name(dtype);
    let signed = dtype.starts_with('i');

    bytes
        .chunks(width)
        .map(|chunk| {
            let mut word = [0u8; 16];
            word[..width].copy_from_slice(chunk);
            if signed && chunk[width - 1] & 0x80 != 0 {
                word[width..].fill(0xFF);
            }
            i128::from_le_bytes(word)
        })
        .collect()
}

#[test]
fn integer_and_bool_operands_are_legal_for_every_panel_layout_and_pairing() {
    let mut rows = 0;

    for panel in PANELS {
        for (right, single) in [((1u8, [37u32, 1, 1]), false), ((1, [1, 1, 1]), true)] {
            for phase in [0, 3] {
                let item = fmod_item((1, [37, 1, 1]), right);
                for dtype in INTEGERS.into_iter().chain(["bool"]) {
                    let [left, divisor] = operands([dtype, dtype], (panel, phase), &item);

                    if dtype == "bool" {
                        assert!(left.iter().all(|&byte| byte <= 1));
                        assert!(divisor.iter().all(|&byte| byte == 1));
                    } else {
                        let bits = crate::fixture::width_of_name(dtype) * 8;
                        let (low, high) = if dtype.starts_with('i') {
                            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
                        } else {
                            (0, (1i128 << bits) - 1)
                        };

                        for value in integers(dtype, &left) {
                            assert!((low..=high).contains(&value), "{dtype} {panel:?}");
                        }

                        let divisors = integers(dtype, &divisor);
                        assert_eq!(divisors.len(), if single { 1 } else { 37 });

                        for value in divisors {
                            assert!(value != 0 && value != -1, "{dtype} {panel:?}");
                            assert!(
                                (low..=high).contains(&value) && value != low
                                    || !dtype.starts_with('i')
                            );
                        }
                    }
                    rows += 1;
                }
            }
        }
    }

    assert_eq!(rows, 6 * 2 * 2 * 9);

    // Mixed pairs: a half dividend over an integer, Bool, F32 or F64 divisor and the reverse.
    for dtypes in [
        ["f16", "bf16"],
        ["bf16", "f16"],
        ["f16", "f32"],
        ["bf16", "f64"],
        ["f16", "i32"],
        ["bf16", "u8"],
        ["f16", "bool"],
        ["bf16", "bool"],
        ["i64", "f16"],
    ] {
        for panel in PANELS {
            let item = fmod_item((1, [37, 1, 1]), (1, [37, 1, 1]));
            let [left, right] = operands(dtypes, (panel, 0), &item);
            assert_eq!(left.len() / 37, crate::fixture::width_of_name(dtypes[0]));
            assert_eq!(right.len() / 37, crate::fixture::width_of_name(dtypes[1]));
        }
    }
}

#[test]
fn saturation_and_sign_rules_for_integers_follow_the_documented_narrowing() {
    let item = fmod_item((1, [4, 1, 1]), (1, [4, 1, 1]));
    let [left, right] = operands(["i8", "i8"], (TimingPattern::FmodHuge, 0), &item);
    assert_eq!(integers("i8", &left), [127, -127, 127, -127]);
    assert_eq!(integers("i8", &right), [2, -2, 2, -2]);
    let [left, right] = operands(["u8", "u16"], (TimingPattern::FmodHuge, 0), &item);
    assert_eq!(integers("u8", &left), [255; 4]);
    assert_eq!(integers("u16", &right), [2; 4]);

    // Special: NaN dividend becomes 0, an infinity the extreme, an infinite divisor the maximum.
    let item = fmod_item((1, [8, 1, 1]), (1, [8, 1, 1]));
    let [left, right] = operands(["i32", "i32"], (TimingPattern::FmodSpecial, 0), &item);
    assert_eq!(
        integers("i32", &left),
        [0, 1, i32::MAX.into(), -i128::from(i32::MAX), 0, 0, 1, -1]
    );
    assert_eq!(
        integers("i32", &right),
        [
            3,
            -2,
            3,
            i32::MAX.into(),
            i32::MAX.into(),
            -i128::from(i32::MAX),
            i32::MAX.into(),
            i32::MAX.into()
        ]
    );
}

#[test]
fn transposed_fmod_rows_store_non_unit_strides() {
    let item = fmod_item((2, [4, 6, 1]), (2, [4, 6, 1]));
    let literal =
        Literal::new(["f16", "f32"], Pattern::Fmod(TimingPattern::FmodMixed8), 0).transposed();
    assert!(literal.is_strided());
    let encoded = literal.encode(&item).unwrap();
    let fixture =
        crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS).unwrap();

    assert_eq!(fixture.tensors()[0].byte_strides(), [2, 8]);
    assert_eq!(fixture.tensors()[1].byte_strides(), [4, 16]);

    fixture
        .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
        .unwrap();
}

#[test]
fn only_fmod_rows_use_the_fmod_panels_and_every_fmod_row_names_one() {
    let panel = Pattern::Fmod(TimingPattern::FmodVaried);
    let mut named = fmod_item((1, [8, 1, 1]), (1, [8, 1, 1]));
    assert!(Literal::of(&named).is_err());
    named.literal = Some(Literal::new(["f32", "f32"], panel, 0));
    assert!(Literal::of(&named).is_ok());
    named.literal = Some(Literal::new(["f32", "f32"], Pattern::Mixed, 0));
    assert!(Literal::of(&named).is_err());

    // A non-value panel (a layout pattern) is not a fmod panel.
    named.literal = Some(Literal::new(
        ["f32", "f32"],
        Pattern::Fmod(TimingPattern::Repeated),
        0,
    ));
    assert!(Literal::of(&named).is_err());

    // Panels of another operation are not fmod panels either.
    named.literal = Some(Literal::new(
        ["f32", "f32"],
        Pattern::Fmod(TimingPattern::PowVaried),
        0,
    ));
    assert!(Literal::of(&named).is_err());

    for operation in ["div_trunc", "eq"] {
        let mut other = item(operation, (1, [8, 1, 1]), (1, [8, 1, 1]));
        other.literal = Some(Literal::new(["f32", "f32"], panel, 0));
        assert!(Literal::of(&other).is_err(), "{operation}");
    }
}

#[test]
fn a_literal_fmod_item_is_a_literal_request_and_a_generated_one_is_not() {
    let mut literal_item = fmod_item((1, [8, 1, 1]), (1, [8, 1, 1]));
    literal_item.literal = Some(Literal::new(
        ["f16", "bf16"],
        Pattern::Fmod(TimingPattern::FmodMixed8),
        0,
    ));

    let request = crate::benchmark::timing::request(&literal_item, (1, 0, 0));
    assert_eq!(
        request.fixture(),
        Literal::of(&literal_item)
            .unwrap()
            .encode(&literal_item)
            .unwrap()
    );
    assert_eq!(request.timing().unwrap().tracking(), 0);

    // A literal row in another scope is still sent as a literal, so the worker refuses it.
    literal_item.scope = TimingScope::ForwardBackward;
    assert!(
        !crate::benchmark::timing::request(&literal_item, (1, 0, 0))
            .fixture()
            .is_empty()
    );

    // Wire: a 4M-element row exceeds the default frame and fits the literal one.
    let mut wide = fmod_item((1, [4_000_000, 1, 1]), (1, [4_000_000, 1, 1]));
    wide.literal = Some(Literal::new(
        ["f64", "f64"],
        Pattern::Fmod(TimingPattern::FmodVaried),
        0,
    ));

    let request = crate::benchmark::timing::request(&wide, (1, 0, 0));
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
fn generated_fmod_and_fmod_int_rows_keep_their_requests() {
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

    let (mut float, mut integer) = (0, 0);

    // The F64 literal rows are the only scheduled `fmod` rows that carry a literal;
    // they are pinned in `scopes/fmod_f64/tests.rs`.
    for item in items
        .iter()
        .filter(|item| matches!(item.operation, "fmod" | "fmod_int"))
        .filter(|item| item.literal.is_none())
    {
        assert!(!crate::worker::is_literal_binary_row(item.operation, false));

        let request = crate::benchmark::timing::request(item, (7, 2, 0));
        assert!(request.fixture().is_empty(), "{}", item.case_id);

        if item.operation == "fmod" {
            assert_eq!(request.timing().unwrap().tracking(), 3, "{}", item.case_id);
            float += 1;
        } else {
            assert_eq!(
                request.timing().unwrap().tracking(),
                item.tracking,
                "{}",
                item.case_id
            );
            integer += 1;
        }

        // The expected request, written out as the frozen construction.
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
    }

    assert!(float > 0 && integer > 0, "{float} {integer}");
}

#[test]
fn every_float_pairing_of_every_panel_imports() {
    let mut rows = 0;

    for panel in PANELS {
        for left in FLOATS {
            for right in FLOATS {
                for layout in [
                    ((1u8, [65_537u32, 1, 1]), (1u8, [65_537u32, 1, 1])),
                    ((1, [9, 1, 1]), (1, [1, 1, 1])),
                    ((2, [64, 64, 1]), (1, [64, 1, 1])),
                    ((2, [64, 1, 1]), (2, [1, 64, 1])),
                ] {
                    let item = fmod_item(layout.0, layout.1);
                    operands([left, right], (panel, 1), &item);
                    rows += 1;
                }
            }
        }
    }

    assert_eq!(rows, 6 * 4 * 4 * 4);
}
