//! Integer plumbing against the running shim: the new recipes are recognized and answer correctly,
//! 128-bit descriptors are unsupported, and every `LIBTORCH_GAPS` entry really raises in LibTorch.

use crate::contract::libtorch_gaps::{LIBTORCH_GAPS, libtorch_answers};
use crate::contract::libtorch_refusals::libtorch_refuses;
use crate::fixture::FixtureDtype;
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, code_of, packed, run_typed};
use crate::{ValidationError, ValidationErrorKind};

fn run(recipe: RecipeId, inputs: &[Packed], attributes: &[u8]) -> Result<Vec<u8>, ValidationError> {
    run_typed(recipe, inputs, attributes).map(|(_, values)| values)
}

fn cast_attributes(target: &str, mode: u32) -> Vec<u8> {
    let mut attributes = FixtureDtype::named(target)
        .expect("built-in dtype")
        .code
        .to_le_bytes()
        .to_vec();
    attributes.extend_from_slice(&mode.to_le_bytes());
    attributes
}

fn execution(error: &ValidationError) -> bool {
    error.kind() == ValidationErrorKind::Operation
        && error.operation_kind() == Some(train_station::ErrorKind::Execution)
}

#[test]
fn fmod_checks_bool_broadcast_before_refusing_the_dtype() {
    let invalid = run(
        RecipeId::Fmod,
        &[packed("bool", &[1, 0]), packed("bool", &[1, 1, 1])],
        &[],
    )
    .expect_err("invalid Bool broadcast");
    assert_eq!(
        invalid.operation_kind(),
        Some(train_station::ErrorKind::Shape)
    );

    let unsupported = run(
        RecipeId::Fmod,
        &[packed("bool", &[1, 0]), packed("bool", &[1, 1])],
        &[],
    )
    .expect_err("Bool fmod is refused");
    // The existing shim leaves unsupported-kernel exceptions unclassified.
    assert_eq!(unsupported.operation_kind(), None);
    assert!(unsupported.message().contains("fmod_cpu") && unsupported.message().contains("Bool"));
    assert!(unsupported.message().contains("not implemented"));
}

fn i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

#[test]
fn every_new_recipe_is_recognized_and_answers_in_range_inputs() {
    let left = packed("i32", &[-7, 7, -8, 5]);
    let right = packed("i32", &[2, -2, 3, 5]);
    let quotient = run(RecipeId::DivTrunc, &[left, right], &[]).expect("div_trunc");
    assert_eq!(i32s(&quotient), [-3, -3, -2, 1]);

    for (recipe, expected) in [
        (RecipeId::BitwiseAnd, [0b1000, 3, 5, 0]),
        (RecipeId::BitwiseOr, [0b1110, -1, 5, 0]),
        (RecipeId::BitwiseXor, [0b0110, -4, 0, 0]),
    ] {
        let first = packed("i32", &[0b1100, -1, 5, 0]);
        let second = packed("i32", &[0b1010, 3, 5, 0]);
        let result = run(recipe, &[first, second], &[]).expect("bitwise recipe");
        assert_eq!(i32s(&result), expected, "{recipe:?}");
    }

    let not = run(RecipeId::BitwiseNot, &[packed("i32", &[0, -1, 5])], &[]).expect("bitwise_not");
    assert_eq!(i32s(&not), [-1, 0, -6]);

    let value = packed("i32", &[1, -8, i32::MIN as i128, 1 << 30]);
    let count = packed("i8", &[4, 1, 0, 1]);
    let left = run(RecipeId::ShiftLeft, &[value, count], &[]).expect("shift_left");
    assert_eq!(i32s(&left), [16, -16, i32::MIN, i32::MIN]);

    let value = packed("i32", &[16, -8, i32::MIN as i128, 1]);
    let count = packed("i16", &[4, 1, 31, 0]);
    let right = run(RecipeId::ShiftRight, &[value, count], &[]).expect("shift_right");
    assert_eq!(i32s(&right), [1, -4, -1, 1]);

    let exact = run(
        RecipeId::Cast,
        &[packed("i32", &[1, -2])],
        &cast_attributes("f32", 0),
    )
    .expect("int to float is mode independent");
    assert_eq!(
        exact,
        [1.0f32, -2.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );

    // Reused recipes accept integers: true division gives F32, fmod keeps the dividend's sign
    // and MIN % -1 is 0 without trapping.
    let divided = run(
        RecipeId::Div,
        &[packed("i32", &[7, -7]), packed("i32", &[2, 2])],
        &[],
    )
    .expect("integer true division");
    assert_eq!(
        divided,
        [3.5f32, -3.5]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );

    let fmod = run(
        RecipeId::Fmod,
        &[
            packed("i32", &[-7, 7, i32::MIN as i128, 200]),
            packed("i32", &[2, -2, -1, 1_000]),
        ],
        &[],
    )
    .expect("integer fmod");
    assert_eq!(i32s(&fmod), [-1, 1, 0, 200]);

    let wide = run(
        RecipeId::Fmod,
        &[packed("i64", &[i64::MIN as i128]), packed("i64", &[-1])],
        &[],
    )
    .expect("i64 MIN % -1");
    assert_eq!(wide, [0; 8]);

    let unsigned = run(
        RecipeId::Fmod,
        &[packed("u8", &[255, 254]), packed("u8", &[255, 255])],
        &[],
    )
    .expect("u8 fmod keeps a divisor of 255");
    assert_eq!(unsigned, [0, 254]);

    let truncated = run(
        RecipeId::Cast,
        &[packed("i32", &[300, -1])],
        &cast_attributes("u8", 1),
    )
    .expect("truncating narrowing");
    assert_eq!(truncated, [44, 255]);
}

#[test]
fn contract_failures_are_typed_and_unanswerable_requests_are_unsupported() {
    let zero = run(
        RecipeId::DivTrunc,
        &[packed("i32", &[1, 2, 3]), packed("i32", &[1, 0, 1])],
        &[],
    )
    .expect_err("zero divisor");
    assert!(
        execution(&zero) && zero.message().contains("index 1"),
        "{zero:?}"
    );

    let divide_by_zero = run(
        RecipeId::Fmod,
        &[packed("u8", &[1, 2]), packed("u8", &[1, 0])],
        &[],
    )
    .expect_err("fmod zero divisor");
    assert!(execution(&divide_by_zero) && divide_by_zero.message().contains("index 1"));

    let overflow = run(
        RecipeId::DivTrunc,
        &[packed("i8", &[1, -128]), packed("i8", &[1, -1])],
        &[],
    )
    .expect_err("MIN / -1");
    assert!(
        execution(&overflow) && overflow.message().contains("index 1"),
        "{overflow:?}"
    );

    // A shift count is never a contract failure: ATen defines every count, and the shim hands the
    // operands over unchecked (`shift_reduce_probe_tests` holds the table).
    let outside = run(
        RecipeId::ShiftLeft,
        &[packed("i32", &[1, 1]), packed("i32", &[0, 32])],
        &[],
    )
    .expect("a count at the width is defined");
    assert_eq!(i32s(&outside), [1, 0]);

    let float = run(
        RecipeId::BitwiseAnd,
        &[packed("f32", &[0]), packed("f32", &[0])],
        &[],
    )
    .expect_err("float operand");
    assert_eq!(
        float.operation_kind(),
        Some(train_station::ErrorKind::Dtype)
    );

    // Exact has no LibTorch counterpart for a narrowing: unsupported, not a value divergence.
    let exact = run(
        RecipeId::Cast,
        &[packed("i32", &[1])],
        &cast_attributes("i8", 0),
    )
    .expect_err("exact narrowing");
    assert_eq!(exact.kind(), ValidationErrorKind::Setup);
    assert!(
        exact.message().contains("no LibTorch equivalent"),
        "{exact:?}"
    );

    for wide in ["i128", "u128"] {
        let unsupported = run(
            RecipeId::Add,
            &[packed(wide, &[1]), packed(wide, &[1])],
            &[],
        )
        .expect_err("128-bit has no LibTorch scalar type");
        assert_eq!(unsupported.kind(), ValidationErrorKind::Setup);
        assert!(unsupported.message().contains("128-bit"), "{unsupported:?}");
        assert!(!libtorch_answers("add", wide));
    }
}

fn gap_recipe(operation: &str) -> RecipeId {
    match operation {
        "maximum" => RecipeId::Maximum,
        "minimum" => RecipeId::Minimum,
        "pow" => RecipeId::Pow,
        "add" => RecipeId::Add,
        "sub" => RecipeId::Sub,
        "div_trunc" => RecipeId::DivTrunc,
        "div_floor" => RecipeId::DivFloor,
        "fmod" => RecipeId::Fmod,
        "remainder" => RecipeId::Remainder,
        "lt" => RecipeId::Lt,
        "le" => RecipeId::Le,
        "gt" => RecipeId::Gt,
        "ge" => RecipeId::Ge,
        "bitwise_not" => RecipeId::BitwiseNot,
        "shift_left" => RecipeId::ShiftLeft,
        "shift_right" => RecipeId::ShiftRight,
        "mean" => RecipeId::Mean,
        "masked_select" => RecipeId::MaskedSelect,
        "masked_fill" => RecipeId::MaskedFill,
        "masked_scatter" => RecipeId::MaskedScatter,
        other => panic!("gap operation {other} has no probe recipe"),
    }
}

/// Run `operation` on `dtype` through the shim with in-domain values (ones, a true mask).
fn probe(operation: &str, dtype: &str) -> Result<Vec<u8>, ValidationError> {
    let ones = || packed(dtype, &[1, 1, 1, 1]);
    let mask = || packed("bool", &[1, 1, 1, 1]);
    let recipe = gap_recipe(operation);

    match operation {
        "bitwise_not" => run(recipe, &[ones()], &[]),
        "mean" => run(recipe, &[ones()], &[0; 5]),
        "masked_select" => run(recipe, &[ones(), mask()], &[]),
        "masked_fill" => run(recipe, &[ones(), mask()], &1.0f32.to_le_bytes()),
        "masked_scatter" => run(recipe, &[ones(), mask(), ones()], &[]),
        _ => run(recipe, &[ones(), ones()], &[]),
    }
}

#[test]
fn every_libtorch_gap_really_raises_and_its_neighbors_do_not() {
    for gap in LIBTORCH_GAPS {
        let error = probe(gap.operation, gap.dtype).expect_err(&format!(
            "LibTorch answered {} on {}",
            gap.operation, gap.dtype
        ));
        assert_ne!(
            error.kind(),
            ValidationErrorKind::Setup,
            "{} on {} was rejected by the shim, not raised by LibTorch: {error:?}",
            gap.operation,
            gap.dtype
        );
    }

    // Check the neighboring dtypes outside the recorded refusals for these operations.
    let operations: std::collections::BTreeSet<&str> =
        LIBTORCH_GAPS.iter().map(|gap| gap.operation).collect();
    for operation in operations {
        for dtype in ["bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"] {
            if !libtorch_refuses(operation, dtype, false) {
                probe(operation, dtype).unwrap_or_else(|error| {
                    panic!("{operation} on {dtype} should answer: {error:?}")
                });
            }
        }
    }
}

/// The LibTorch 2.14 behavior behind the divergences the inventory classifies, observed
/// through the shim's recipes that hand the operands to ATen unchecked. Each assertion is a claim
/// about LibTorch.
#[test]
fn libtorch_behavior_behind_the_package_p1_inventory() {
    // Bool plus Bool and Bool times Bool stay Bool (the workspace gives U8).
    for recipe in [RecipeId::Add, RecipeId::Mul] {
        let (code, values) = run_typed(
            recipe,
            &[packed("bool", &[1, 1, 0]), packed("bool", &[1, 0, 0])],
            &[],
        )
        .expect("bool arithmetic");
        assert_eq!(code, code_of("bool"), "{recipe:?}");
        assert_eq!(values.len(), 3);
    }

    let (code, values) = run_typed(
        RecipeId::Add,
        &[packed("bool", &[1]), packed("bool", &[1])],
        &[],
    )
    .expect("bool add");
    assert_eq!(
        (code, values),
        (code_of("bool"), vec![1]),
        "true + true is true"
    );

    // Sums of Bool and of the small unsigned integers accumulate in Int64 (the workspace: U64).
    for dtype in ["bool", "u8", "u16", "u32", "u64"] {
        let (code, values) =
            run_typed(RecipeId::Sum, &[packed(dtype, &[1, 1, 1])], &[]).expect("sum");
        assert_eq!(code, code_of("i64"), "{dtype}");
        assert_eq!(values, 3i64.to_le_bytes(), "{dtype}");
    }

    // A signed and an unsigned byte promote to Int16.
    let (code, _) = run_typed(
        RecipeId::Add,
        &[packed("i8", &[1]), packed("u8", &[1])],
        &[],
    )
    .expect("i8 + u8");
    assert_eq!(code, code_of("i16"));

    // A rank-zero operand does not outrank a dimensioned one of the same category (an F32 vector
    // with an F64 scalar is F32, an I32 vector with an I64 scalar is I32; the workspace agrees,
    // and `result_type_probe_tests` holds the whole table).
    let scalar = |dtype: &str, bytes: Vec<u8>| Packed {
        code: code_of(dtype),
        shape: Vec::new(),
        strides: Vec::new(),
        bytes,
    };

    let f32_vector = Packed {
        code: code_of("f32"),
        shape: vec![2],
        strides: vec![4],
        bytes: [1.0f32, 2.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    };

    let (code, _) = run_typed(
        RecipeId::Add,
        &[f32_vector, scalar("f64", 0.5f64.to_le_bytes().to_vec())],
        &[],
    )
    .expect("f32 vector + f64 scalar");
    assert_eq!(code, code_of("f32"));

    let (code, _) = run_typed(
        RecipeId::Add,
        &[
            packed("i32", &[1, 2]),
            scalar("i64", 1i64.to_le_bytes().to_vec()),
        ],
        &[],
    )
    .expect("i32 vector + i64 scalar");
    assert_eq!(code, code_of("i32"));

    // Comparisons between a float and an integer, and between two floats, promote (the workspace
    // refuses the first with a Dtype error).
    for recipe in [RecipeId::Eq, RecipeId::Lt] {
        let (code, _) = run_typed(
            recipe,
            &[
                Packed {
                    code: code_of("f32"),
                    shape: vec![1],
                    strides: vec![4],
                    bytes: 1.0f32.to_le_bytes().to_vec(),
                },
                packed("i64", &[1]),
            ],
            &[],
        )
        .expect("f32 against i64 promotes");
        assert_eq!(code, code_of("bool"), "{recipe:?}");
    }

    // The bitwise family has no floating kernel: ATen refuses, and the shim classifies the refusal.
    for recipe in [
        RecipeId::BitwiseAnd,
        RecipeId::BitwiseOr,
        RecipeId::BitwiseXor,
    ] {
        let float = || Packed {
            code: code_of("f32"),
            shape: vec![1],
            strides: vec![4],
            bytes: 1.0f32.to_le_bytes().to_vec(),
        };

        for pair in [
            [float(), packed("i64", &[1])],
            [packed("i64", &[1]), float()],
            [packed("bool", &[1]), float()],
            [float(), float()],
        ] {
            let error = run_typed(recipe, &pair, &[]).expect_err("floating bitwise");
            assert_eq!(
                error.operation_kind(),
                Some(train_station::ErrorKind::Dtype),
                "{recipe:?}: {error:?}"
            );
        }
    }
}

mod shift_reduce_probe_tests;

mod domain_probe_tests;
