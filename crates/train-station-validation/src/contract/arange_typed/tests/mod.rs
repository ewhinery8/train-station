//! Tests for the typed `arange` contract: wire codes, golden bytes, decoding and registry dispatch.

use train_station::{ErrorKind, Tensor};

use super::{
    ArangeTypedValidation, RangeKind, RangePlacement, TypedArange, is_typed_arange,
    require_output_dtype,
};
use crate::contract::{ArangeValidation, ConstructionWords, ValidationOperation};
use crate::fixture::FixtureDtype;
use crate::worker::{CandidateCall, CandidateRegistry};
use crate::{ValidationError, ValidationErrorKind};

fn request(source: RangeKind, bounds: [u128; 3], target: Option<RangeKind>) -> TypedArange {
    TypedArange::try_new(source, bounds, (target, RangePlacement::Unplaced)).unwrap()
}

/// Signed values widen by sign extension; everything else is already its zero-extended bits.
fn signed(value: i128) -> u128 {
    value as u128
}

fn run(request: &TypedArange) -> Result<Vec<Tensor>, ValidationError> {
    CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "arange",
        version: "typed-1.0.0",
        attributes: &request.encode(),
        inputs: &[],
    })
}

#[test]
fn construction_typed_arange_kind_codes_match_the_fixture_dtypes() {
    for kind in RangeKind::ALL {
        let fixture = FixtureDtype::coded(kind.code()).unwrap();
        assert_eq!(fixture.name, kind.dtype().name());
        assert_eq!(fixture.width, kind.dtype().width());
        assert_eq!(RangeKind::from_code(kind.code()), Some(kind));
    }

    for name in super::ARANGE_DTYPES {
        assert!(
            RangeKind::ALL
                .iter()
                .any(|kind| kind.dtype().name() == *name)
        );
    }
}

#[test]
fn construction_typed_arange_round_trips_every_source_target_and_placement() {
    let placements = [
        RangePlacement::Unplaced,
        RangePlacement::RegisteredCpu,
        RangePlacement::UnregisteredDevice,
    ];
    let mut checked = 0;
    for source in RangeKind::ALL {
        for target in std::iter::once(None).chain(RangeKind::ALL.map(Some)) {
            for placement in placements {
                let bounds = [0, 3, 1].map(|bits: u128| bits);
                let original = TypedArange::try_new(source, bounds, (target, placement)).unwrap();
                let bytes = original.encode();
                assert_eq!(bytes.len(), 64);
                assert_eq!(TypedArange::decode(&bytes).unwrap(), original);
                assert_eq!(original.output(), target.unwrap_or(source));
                checked += 1;
            }
        }
    }

    assert_eq!(checked, 14 * 15 * 3);
}

#[test]
fn construction_typed_arange_golden_bytes_are_fixed() {
    let typed = TypedArange::try_new(
        RangeKind::I128,
        [signed(-3), 5, signed(2)],
        (Some(RangeKind::U64), RangePlacement::RegisteredCpu),
    )
    .unwrap();

    let mut expected = Vec::new();
    expected.extend([1, 0, 0, 0]);
    expected.extend(12u32.to_le_bytes());
    expected.extend(11u32.to_le_bytes());
    expected.extend([1, 0, 0, 0]);
    expected.extend(signed(-3).to_le_bytes());
    expected.extend(5u128.to_le_bytes());
    expected.extend(2u128.to_le_bytes());

    assert_eq!(typed.encode(), expected);
    assert_eq!(
        &typed.encode()[16..32],
        [
            0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff
        ]
    );
}

#[test]
fn construction_fixed_wire_bytes_and_candidate_are_unchanged() {
    let words = ConstructionWords([1, 2, 3, 4, 5, 6]);
    let mut golden = Vec::new();
    for word in 1u64..=6 {
        golden.extend(word.to_le_bytes());
    }

    assert_eq!(words.encode(), golden);
    assert_eq!(ConstructionWords::decode(&golden).unwrap(), words);
    // The two wires are not interchangeable: each version refuses the other's length.
    assert!(ConstructionWords::decode(&request(RangeKind::I64, [0, 3, 1], None).encode()).is_err());
    assert!(TypedArange::decode(&golden).is_err());

    let legacy = ConstructionWords([4, 0, 0, (-7i64) as u64, -3i64 as u64, 1]);
    let outputs = ArangeValidation::candidate(&legacy, &[]).unwrap();
    assert_eq!(outputs[0].to_vec::<i64>().unwrap(), [-7, -6, -5, -4]);

    let registry = CandidateRegistry::seed().unwrap();
    let outputs = registry
        .invoke(CandidateCall {
            name: "arange",
            version: "1.0.0",
            attributes: &legacy.encode(),
            inputs: &[],
        })
        .unwrap();
    assert_eq!(outputs[0].to_vec::<i64>().unwrap(), [-7, -6, -5, -4]);

    let typed_on_legacy = registry.invoke(CandidateCall {
        name: "arange",
        version: "1.0.0",
        attributes: &request(RangeKind::I64, [0, 3, 1], None).encode(),
        inputs: &[],
    });
    assert!(typed_on_legacy.is_err());
}

#[test]
fn construction_typed_arange_decode_refuses_every_malformed_field() {
    let good = request(RangeKind::I8, [signed(-2), 2, 1], Some(RangeKind::F32)).encode();
    assert!(TypedArange::decode(&good).is_ok());

    for length in [0, 1, 48, 63, 65, 128] {
        let mut bytes = good.clone();
        bytes.resize(length, 0);
        assert!(TypedArange::decode(&bytes).is_err(), "length {length}");
    }

    let with_word = |index: usize, value: u32| {
        let mut bytes = good.clone();
        bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        TypedArange::decode(&bytes)
    };
    assert!(with_word(0, 0).is_err());
    assert!(with_word(0, 2).is_err());

    // Bool (2), complex (16, 17) and unnamed codes are neither sources nor targets.
    for code in [0, 2, 16, 17, 18, 99] {
        assert!(with_word(1, code).is_err(), "source {code}");
    }
    for code in [2, 16, 17, 18, 99] {
        assert!(with_word(2, code).is_err(), "target {code}");
    }
    assert!(with_word(2, 0).is_ok());
    assert!(with_word(3, 3).is_err());
    assert!(with_word(3, u32::MAX).is_err());
    assert_eq!(
        with_word(1, 2).unwrap_err().kind(),
        ValidationErrorKind::Setup
    );
}

#[test]
fn construction_typed_arange_decode_refuses_noncanonical_payloads_for_every_kind() {
    let max = |kind: RangeKind| -> u128 {
        match kind {
            RangeKind::I8 => i8::MAX as u128,
            RangeKind::I16 => i16::MAX as u128,
            RangeKind::I32 => i32::MAX as u128,
            RangeKind::I64 => i64::MAX as u128,
            RangeKind::I128 => i128::MAX as u128,
            RangeKind::U8 => u8::MAX as u128,
            RangeKind::U16 | RangeKind::F16 | RangeKind::Bf16 => u16::MAX as u128,
            RangeKind::U32 | RangeKind::F32 => u32::MAX as u128,
            RangeKind::U64 | RangeKind::F64 => u64::MAX as u128,
            RangeKind::U128 => u128::MAX,
        }
    };

    for kind in RangeKind::ALL {
        let width_bits = kind.dtype().width() * 8;
        // The largest canonical payload is accepted in each slot; one past it is refused.
        for slot in 0..3 {
            let mut bounds = [0u128; 3];
            bounds[slot] = max(kind);
            let wire = request(kind, bounds, None).encode();
            assert!(TypedArange::decode(&wire).is_ok(), "{kind:?} max");
            if width_bits < 128 {
                let mut bad = wire.clone();
                bad[16 + slot * 16..32 + slot * 16].copy_from_slice(&(max(kind) + 1).to_le_bytes());
                assert!(
                    TypedArange::decode(&bad).is_err(),
                    "{kind:?} past max, slot {slot}"
                );
            }
        }

        // A negative value in the signed integers is its sign extension, never zero extension.
        let signed_kind = matches!(
            kind,
            RangeKind::I8 | RangeKind::I16 | RangeKind::I32 | RangeKind::I64 | RangeKind::I128
        );
        if signed_kind && width_bits < 128 {
            let negative_one = request(kind, [signed(-1), 0, 1], None);
            assert!(TypedArange::decode(&negative_one.encode()).is_ok());
            let narrow = (1u128 << width_bits) - 1;
            assert!(
                TypedArange::try_new(kind, [narrow, 0, 1], (None, RangePlacement::Unplaced))
                    .is_err()
            );
        }
    }

    // A negative bit pattern is not an unsigned or floating payload.
    for kind in [
        RangeKind::U8,
        RangeKind::U64,
        RangeKind::F32,
        RangeKind::F64,
        RangeKind::F16,
    ] {
        assert!(
            TypedArange::try_new(kind, [signed(-1), 0, 1], (None, RangePlacement::Unplaced))
                .is_err()
        );
    }
}

#[test]
fn construction_typed_arange_registry_holds_both_wires_under_the_family() {
    let registry = CandidateRegistry::seed().unwrap();
    let versions: Vec<_> = registry
        .contracts()
        .filter(|contract| contract.name() == "arange")
        .map(|contract| contract.semantic_version())
        .collect();

    assert_eq!(versions, ["1.0.0", "typed-1.0.0"]);
    let typed = registry
        .contracts()
        .find(|contract| {
            contract.name() == "arange" && contract.semantic_version() == "typed-1.0.0"
        })
        .unwrap();
    assert_eq!(typed.dtype_names().len(), 14);

    assert!(is_typed_arange("arange", "typed-1.0.0"));
    assert!(!is_typed_arange("arange", "1.0.0"));
    assert!(!is_typed_arange("linspace", "typed-1.0.0"));

    let mut duplicate = CandidateRegistry::new();
    duplicate.install::<ArangeTypedValidation>().unwrap();
    assert!(duplicate.install::<ArangeTypedValidation>().is_err());
    duplicate.install::<ArangeValidation>().unwrap();
}

#[test]
fn construction_typed_arange_runs_through_the_registry_for_every_source_kind() {
    let cases: [(RangeKind, [u128; 3]); 14] = [
        (RangeKind::I8, [signed(-2), 2, 1]),
        (RangeKind::I16, [signed(-2), 2, 1]),
        (RangeKind::I32, [signed(-2), 2, 1]),
        (RangeKind::I64, [signed(-2), 2, 1]),
        (RangeKind::I128, [signed(-2), 2, 1]),
        (RangeKind::U8, [0, 4, 1]),
        (RangeKind::U16, [0, 4, 1]),
        (RangeKind::U32, [0, 4, 1]),
        (RangeKind::U64, [0, 4, 1]),
        (RangeKind::U128, [0, 4, 1]),
        (RangeKind::F16, [0, 0x4400, 0x3c00]),
        (RangeKind::Bf16, [0, 0x4080, 0x3f80]),
        (
            RangeKind::F32,
            [0, 4.0f32.to_bits() as u128, 1.0f32.to_bits() as u128],
        ),
        (
            RangeKind::F64,
            [0, 4.0f64.to_bits() as u128, 1.0f64.to_bits() as u128],
        ),
    ];

    for (source, bounds) in cases {
        let native = run(&request(source, bounds, None)).unwrap();
        assert_eq!(native.len(), 1);
        assert_eq!(
            native[0].dtype().name(),
            source.dtype().name(),
            "{source:?}"
        );
        assert_eq!(native[0].shape(), [4], "{source:?}");

        for target in RangeKind::ALL {
            let negative = bounds[0] > bounds[1]
                || matches!(
                    source,
                    RangeKind::I8
                        | RangeKind::I16
                        | RangeKind::I32
                        | RangeKind::I64
                        | RangeKind::I128
                );
            let unsigned_target = matches!(
                target,
                RangeKind::U8 | RangeKind::U16 | RangeKind::U32 | RangeKind::U64 | RangeKind::U128
            );

            let outputs = run(&request(source, bounds, Some(target)));
            if negative && unsigned_target {
                // A negative start has no unsigned output: refused (`Shape`, as the core limits matrix pins).
                assert_eq!(
                    outputs.err().unwrap().operation_kind(),
                    Some(ErrorKind::Shape),
                    "{source:?} {target:?}"
                );
            } else {
                let outputs = outputs.unwrap();
                assert_eq!(
                    outputs[0].dtype().name(),
                    target.dtype().name(),
                    "{source:?} {target:?}"
                );
                assert_eq!(outputs[0].shape(), [4]);
            }
        }
    }
}

#[test]
fn construction_typed_arange_values_and_error_kinds_come_from_the_typed_call() {
    let values = run(&request(RangeKind::I64, [signed(-7), signed(-3), 1], None)).unwrap();
    assert_eq!(values[0].to_vec::<i64>().unwrap(), [-7, -6, -5, -4]);

    // A 128-bit source reaches U64::MAX exactly in a U64 output, not an I64 wrap.
    let high = u64::MAX as u128;
    let values = run(&request(
        RangeKind::U128,
        [high - 2, high + 1, 1],
        Some(RangeKind::U64),
    ))
    .unwrap();
    assert_eq!(
        values[0].to_vec::<u64>().unwrap(),
        [u64::MAX - 2, u64::MAX - 1, u64::MAX]
    );

    // An F64 source rounds once into an F32 output.
    let step = 0.5f64.to_bits() as u128;
    let end = 2.0f64.to_bits() as u128;
    let values = run(&request(
        RangeKind::F64,
        [0, end, step],
        Some(RangeKind::F32),
    ))
    .unwrap();
    assert_eq!(values[0].to_vec::<f32>().unwrap(), [0.0, 0.5, 1.0, 1.5]);

    // A wrong-direction range is empty and a zero step is refused with the typed kind.
    let empty = run(&request(RangeKind::I32, [4, 0, 1], None)).unwrap();
    assert_eq!(empty[0].shape(), [0]);
    let zero = run(&request(RangeKind::I32, [0, 4, 0], None))
        .err()
        .unwrap();
    assert_eq!(zero.kind(), ValidationErrorKind::Operation);
    assert_eq!(zero.operation_kind(), Some(ErrorKind::Shape));

    let outputs = ArangeTypedValidation::candidate(&request(RangeKind::I8, [0, 1, 1], None), &[]);
    assert!(outputs.is_ok());
    let with_input = Tensor::from_slice(&[1.0f32]).unwrap();
    assert!(
        ArangeTypedValidation::candidate(&request(RangeKind::I8, [0, 1, 1], None), &[with_input])
            .is_err()
    );
}

#[test]
fn construction_typed_arange_placement_follows_options_device() {
    let registry_cpu =
        |placement| TypedArange::try_new(RangeKind::I64, [0, 4, 1], (None, placement)).unwrap();

    let cpu = train_station::default_runtime().unwrap();
    let outputs = run(&registry_cpu(RangePlacement::RegisteredCpu)).unwrap();
    assert_eq!(outputs[0].device(), cpu.cpu_device().unwrap());
    let unplaced = run(&registry_cpu(RangePlacement::Unplaced)).unwrap();
    assert_eq!(unplaced[0].device(), cpu.cpu_device().unwrap());
    let foreign = run(&registry_cpu(RangePlacement::UnregisteredDevice))
        .err()
        .unwrap();
    assert_eq!(foreign.operation_kind(), Some(ErrorKind::Device));

    // Value errors are reported before placement, and the default runtime stays usable.
    let zero = TypedArange::try_new(
        RangeKind::I64,
        [0, 4, 0],
        (None, RangePlacement::UnregisteredDevice),
    )
    .unwrap();
    assert_eq!(
        run(&zero).err().unwrap().operation_kind(),
        Some(ErrorKind::Shape)
    );
    assert!(run(&registry_cpu(RangePlacement::Unplaced)).is_ok());
}

#[test]
fn construction_typed_arange_refuses_an_output_of_another_dtype_with_equal_width() {
    let signed_output = Tensor::from_slice(&[0i64, 1, 2]).unwrap();
    // Nonnegative I64 and U64 bytes are identical, so only the dtype can tell them apart.
    assert!(require_output_dtype(&signed_output, RangeKind::I64).is_ok());

    for requested in [
        RangeKind::U64,
        RangeKind::F64,
        RangeKind::I8,
        RangeKind::F32,
    ] {
        let refused = require_output_dtype(&signed_output, requested).unwrap_err();
        assert_eq!(refused.kind(), ValidationErrorKind::Setup, "{requested:?}");
    }
}
