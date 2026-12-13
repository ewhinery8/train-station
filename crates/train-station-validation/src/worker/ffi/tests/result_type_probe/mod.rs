//! The result dtype and values of binary arithmetic with a rank-zero operand, and the
//! refusal of a Bool subtraction, the comparisons of a float with an integer or with
//! another float, and the truncating quotient and fmod of the same pairs, observed in
//! LibTorch 2.14 through the shim. Each assertion is a
//! claim about LibTorch; the workspace tables in `tests/integer_arithmetic.rs`,
//! `tests/half_dtypes/storage.rs` and `src/dtype/complex_tests.rs` state the same rows.

use crate::fixture::FixtureDtype;
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, code_of, packed, run_typed};

/// A contiguous tensor of `dtype` whose elements are `bytes` (little endian, row major).
fn shaped(dtype: &str, shape: &[i64], bytes: Vec<u8>) -> Packed {
    let width = FixtureDtype::named(dtype).expect("built-in dtype").width as i64;
    let mut strides = vec![0i64; shape.len()];
    let mut run = width;
    for axis in (0..shape.len()).rev() {
        strides[axis] = run;
        run *= shape[axis];
    }

    Packed {
        code: code_of(dtype),
        shape: shape.to_vec(),
        strides,
        bytes,
    }
}

/// One element of `dtype`: 1 for the integers, 1.5 for the floats, `1 + 2i` for the complex.
fn element(dtype: &str) -> Vec<u8> {
    match dtype {
        "f32" => 1.5f32.to_le_bytes().to_vec(),
        "f64" => 1.5f64.to_le_bytes().to_vec(),
        "f16" => 0x3e00u16.to_le_bytes().to_vec(),
        "bf16" => 0x3fc0u16.to_le_bytes().to_vec(),
        "c64" => [1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat(),
        "c128" => [1.0f64.to_le_bytes(), 2.0f64.to_le_bytes()].concat(),
        integer => {
            let mut bytes = vec![0u8; FixtureDtype::named(integer).expect("dtype").width];
            bytes[0] = 1;
            bytes
        }
    }
}

fn result_dtype(recipe: RecipeId, vector: &str, scalar: &str) -> &'static str {
    let tensor = shaped(vector, &[2], [element(vector), element(vector)].concat());
    let rank_zero = shaped(scalar, &[], element(scalar));
    let (code, _) = run_typed(recipe, &[tensor, rank_zero], &[]).expect("a LibTorch pair");
    let named = FixtureDtype::coded(code).expect("a fixture dtype");
    named.name
}

/// ATen `result_type` (`TypeProperties.cpp`, `combine_categories`): the dimensioned operand wins
/// inside a category, a rank-zero operand of a higher category promotes up, and a complex scalar
/// with a real float vector gives the complex dtype of the vector's precision.
#[test]
fn rank_zero_result_types_match_libtorch() {
    let rows: [(&str, &str, &str); 38] = [
        ("f32", "f64", "f32"),
        ("f16", "f32", "f16"),
        ("f16", "f64", "f16"),
        ("bf16", "f32", "bf16"),
        ("bf16", "f16", "bf16"),
        ("f64", "f32", "f64"),
        ("f32", "f16", "f32"),
        ("i32", "i64", "i32"),
        ("i64", "i32", "i64"),
        ("i8", "i64", "i8"),
        ("u8", "i64", "u8"),
        ("i8", "u8", "i8"),
        ("u8", "i8", "u8"),
        ("i16", "bool", "i16"),
        ("bool", "i16", "i16"),
        ("bool", "i8", "i8"),
        ("bool", "u8", "u8"),
        ("i32", "f32", "f32"),
        ("i64", "f64", "f64"),
        ("bool", "f32", "f32"),
        ("c64", "f64", "c64"),
        ("c64", "c128", "c64"),
        ("c128", "c64", "c128"),
        ("c128", "f32", "c128"),
        ("f32", "c64", "c64"),
        ("f32", "c128", "c64"),
        ("f64", "c64", "c128"),
        ("f64", "c128", "c128"),
        ("i32", "c64", "c64"),
        ("bool", "c128", "c128"),
        ("bf16", "f64", "bf16"),
        ("f64", "bf16", "f64"),
        ("f32", "bf16", "f32"),
        ("f16", "bf16", "f16"),
        ("i32", "bf16", "bf16"),
        ("bf16", "i32", "bf16"),
        ("bool", "bf16", "bf16"),
        ("bf16", "bool", "bf16"),
    ];

    for recipe in [RecipeId::Add, RecipeId::Mul] {
        for (vector, scalar, expected) in rows {
            assert_eq!(
                result_dtype(recipe, vector, scalar),
                expected,
                "{recipe:?}: {vector}[2] with {scalar}[]"
            );
        }
    }

    // Two dimensioned operands keep the table (F32 with F64 is F64).
    let both = |first: &str, second: &str| {
        let tensor = |dtype: &str| shaped(dtype, &[2], [element(dtype), element(dtype)].concat());
        let (code, _) = run_typed(RecipeId::Add, &[tensor(first), tensor(second)], &[]).unwrap();
        FixtureDtype::coded(code).unwrap().name
    };

    assert_eq!(both("f32", "f64"), "f64");
    assert_eq!(both("f16", "bf16"), "f32");
    assert_eq!(both("c64", "f64"), "c128");

    // The workspace gives F32 for an integer with a half (an integer plus a real float is at
    // least F32), for dimensioned operands and for a rank-zero one; LibTorch gives the half. This
    // pair is not part of the rank-zero rule and is recorded here as a divergence.
    assert_eq!(result_dtype(RecipeId::Add, "i32", "f16"), "f16");
    assert_eq!(both("i32", "f16"), "f16");
}

/// The scalar converts into the dimensioned operand's dtype before the operation: an integer
/// wraps (two's complement), an F64 rounds to nearest even in F32.
#[test]
fn a_rank_zero_scalar_is_cast_into_the_vector_dtype_before_the_operation() {
    let wide = (1i64 << 32) + 5;
    let (code, values) = run_typed(
        RecipeId::Add,
        &[
            packed("i32", &[1, 2]),
            shaped("i64", &[], wide.to_le_bytes().to_vec()),
        ],
        &[],
    )
    .unwrap();

    assert_eq!(code, code_of("i32"));
    assert_eq!(values, [6i32.to_le_bytes(), 7i32.to_le_bytes()].concat());

    let (code, values) = run_typed(
        RecipeId::Mul,
        &[
            packed("u8", &[2, 3]),
            shaped("i64", &[], 300i64.to_le_bytes().to_vec()),
        ],
        &[],
    )
    .unwrap();

    assert_eq!(code, code_of("u8"));
    assert_eq!(
        values,
        [88, 132],
        "300 wraps to 44 in u8: 2 * 44 and 3 * 44"
    );

    let vector = shaped(
        "f32",
        &[2],
        [1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat(),
    );
    let scalar = shaped("f64", &[], 0.1f64.to_le_bytes().to_vec());

    let (code, values) = run_typed(RecipeId::Add, &[vector, scalar], &[]).unwrap();

    assert_eq!(code, code_of("f32"));
    let rounded = 0.1f64 as f32;
    assert_eq!(
        values,
        [
            (1.0f32 + rounded).to_le_bytes(),
            (2.0f32 + rounded).to_le_bytes()
        ]
        .concat(),
        "the scalar is rounded to F32, not added in F64"
    );

    // A true division converts the integers straight to F32: the scalar is not wrapped first.
    let (code, values) = run_typed(
        RecipeId::Div,
        &[
            packed("i32", &[1 << 20]),
            shaped("i64", &[], (1i64 << 33).to_le_bytes().to_vec()),
        ],
        &[],
    )
    .unwrap();

    assert_eq!(code, code_of("f32"));
    assert_eq!(
        values,
        ((1u32 << 20) as f32 / (1u64 << 33) as f32).to_le_bytes()
    );
}

/// `sub_check` (`BinaryOps.h`): a subtraction refuses a Bool operand, whatever the other is. The
/// shim classifies the refusal as the workspace's `Dtype` error.
#[test]
fn libtorch_refuses_every_bool_subtraction() {
    for (first, second) in [
        ("bool", "bool"),
        ("bool", "i32"),
        ("i32", "bool"),
        ("bool", "u8"),
        ("bool", "i8"),
    ] {
        let error = run_typed(
            RecipeId::Sub,
            &[packed(first, &[1, 0]), packed(second, &[1, 1])],
            &[],
        )
        .expect_err("a Bool subtraction");

        assert_eq!(
            error.operation_kind(),
            Some(train_station::ErrorKind::Dtype),
            "{first} - {second}: {error:?}"
        );
    }

    // Neighbors answer: Bool addition and multiplication, and subtraction without Bool.
    for recipe in [RecipeId::Add, RecipeId::Mul] {
        run_typed(
            recipe,
            &[packed("bool", &[1, 0]), packed("i32", &[1, 1])],
            &[],
        )
        .expect("Bool with an integer adds and multiplies");
    }
    run_typed(
        RecipeId::Sub,
        &[packed("i32", &[3, 4]), packed("i32", &[1, 1])],
        &[],
    )
    .expect("integer subtraction");
}

fn floats32(values: &[f32], shape: &[i64]) -> Packed {
    shaped(
        "f32",
        shape,
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

fn floats64(values: &[f64], shape: &[i64]) -> Packed {
    shaped(
        "f64",
        shape,
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

/// The Bool bytes of a comparison; the result dtype must be Bool.
fn compare(recipe: RecipeId, left: Packed, right: Packed) -> Vec<u8> {
    let (code, values) = run_typed(recipe, &[left, right], &[]).expect("a LibTorch comparison");
    assert_eq!(code, code_of("bool"), "{recipe:?}");
    values
}

/// A comparison promotes both operands to the `result_type` float and returns Bool;
/// an integer with a float, `f32` with `f64`, `f64` with an integer all compare.
#[test]
fn libtorch_compares_a_float_with_an_integer_and_f32_with_f64() {
    let ints = || packed("i32", &[1, 2, 3]);
    let halves = || floats32(&[1.0, 1.5, 3.5], &[3]);

    assert_eq!(compare(RecipeId::Lt, ints(), halves()), [0, 0, 1]);
    assert_eq!(compare(RecipeId::Ge, halves(), ints()), [1, 0, 1]);
    assert_eq!(compare(RecipeId::Eq, ints(), halves()), [1, 0, 0]);
    assert_eq!(compare(RecipeId::Ne, ints(), halves()), [0, 1, 1]);

    // F32 with F64 (two dimensioned operands) compares in F64: the F32 value widens exactly.
    let single = || floats32(&[0.1], &[1]);
    let double = || floats64(&[0.1], &[1]);
    assert_eq!(compare(RecipeId::Eq, single(), double()), [0]);
    assert_eq!(compare(RecipeId::Gt, single(), double()), [1]);
    assert_eq!(compare(RecipeId::Lt, double(), single()), [1]);

    // An F64 with an integer compares in F64.
    assert_eq!(
        compare(
            RecipeId::Eq,
            packed("i64", &[3, 4]),
            floats64(&[3.0, 4.5], &[2])
        ),
        [1, 0]
    );
}

/// The integer converts to the promoted float dtype first: `2^24 + 1` is `2^24` in F32 and
/// `2^53 + 1` is `2^53` in F64, so the comparison with the float neighbour holds.
#[test]
fn libtorch_rounds_the_integer_to_the_float_dtype_before_comparing() {
    assert_eq!(
        compare(
            RecipeId::Eq,
            packed("i64", &[16_777_217]),
            floats32(&[16_777_216.0], &[1])
        ),
        [1]
    );
    assert_eq!(
        compare(
            RecipeId::Eq,
            packed("i64", &[(1 << 53) + 1]),
            floats64(&[9_007_199_254_740_992.0], &[1])
        ),
        [1]
    );
    assert_eq!(
        compare(
            RecipeId::Gt,
            packed("i64", &[(1 << 53) + 1]),
            packed("i64", &[1 << 53])
        ),
        [1],
        "two integers keep the exact order"
    );
}

/// IEEE rules inside the promoted float dtype: NaN is unordered (only `ne` holds), signed zeros
/// are equal; a rank-zero `f64` does not outrank an `f32` vector, so it rounds to `f32`.
#[test]
fn libtorch_compares_floats_by_ieee_and_rounds_a_rank_zero_scalar_into_the_vector() {
    let left = || floats64(&[f64::NAN, 0.0, f64::INFINITY], &[3]);
    let right = || packed("i32", &[1, 0, 1]);

    assert_eq!(compare(RecipeId::Eq, left(), right()), [0, 1, 0]);
    assert_eq!(compare(RecipeId::Ne, left(), right()), [1, 0, 1]);
    assert_eq!(compare(RecipeId::Lt, left(), right()), [0, 0, 0]);
    assert_eq!(compare(RecipeId::Ge, left(), right()), [0, 1, 1]);
    assert_eq!(
        compare(
            RecipeId::Eq,
            floats32(&[0.0, -0.0], &[2]),
            floats64(&[-0.0, 0.0], &[2])
        ),
        [1, 1]
    );

    let vector = || floats32(&[0.1, 0.2], &[2]);
    let scalar = || floats64(&[0.1], &[]);

    assert_eq!(compare(RecipeId::Eq, vector(), scalar()), [1, 0]);
    assert_eq!(compare(RecipeId::Eq, scalar(), vector()), [1, 0]);
}

/// The dtype name and bytes of a binary recipe on two operands.
fn binary(recipe: RecipeId, left: Packed, right: Packed) -> (&'static str, Vec<u8>) {
    let (code, values) = run_typed(recipe, &[left, right], &[]).expect("a LibTorch pair");
    (
        FixtureDtype::coded(code).expect("a fixture dtype").name,
        values,
    )
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn f64s(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect()
}

/// `div(.., rounding_mode="trunc")` (the `DivTrunc` recipe) and `fmod` (the
/// `Fmod` recipe, the truncating fmod of the workspace) promote an integer with a
/// float and `f32` with `f64` to the common float dtype and compute there; the quotient
/// truncates toward zero and the fmod has the sign of the dividend.
#[test]
fn libtorch_divides_and_takes_the_fmod_of_a_float_with_an_integer_and_f32_with_f64() {
    let integers = || packed("i32", &[7, -7, 2]);
    let floats = || floats32(&[2.0, 2.0, 3.0], &[3]);

    let (dtype, bytes) = binary(RecipeId::DivTrunc, integers(), floats());
    assert_eq!((dtype, f32s(&bytes)), ("f32", vec![3.0, -3.0, 0.0]));

    let (dtype, bytes) = binary(RecipeId::Fmod, integers(), floats());
    assert_eq!((dtype, f32s(&bytes)), ("f32", vec![1.0, -1.0, 2.0]));

    let (dtype, bytes) = binary(RecipeId::DivTrunc, floats(), integers());
    assert_eq!((dtype, f32s(&bytes)), ("f32", vec![0.0, -0.0, 1.0]));

    let wide = || floats64(&[1.5, 1.5, 1.5], &[3]);
    let (dtype, bytes) = binary(RecipeId::DivTrunc, floats(), wide());
    assert_eq!((dtype, f64s(&bytes)), ("f64", vec![1.0, 1.0, 2.0]));

    let (dtype, bytes) = binary(RecipeId::Fmod, floats(), wide());
    assert_eq!((dtype, f64s(&bytes)), ("f64", vec![0.5, 0.5, 0.0]));

    let (dtype, bytes) = binary(RecipeId::Fmod, packed("i64", &[10, -10, 9]), wide());
    assert_eq!((dtype, f64s(&bytes)), ("f64", vec![1.0, -1.0, 0.0]));
}

/// The integer converts to the float dtype first: `2^24 + 1` is `2^24` in `f32` and `2^53 + 1`
/// is `2^53` in `f64`, while two integers divide exactly.
#[test]
fn libtorch_rounds_the_integer_to_the_float_dtype_before_dividing() {
    let (dtype, bytes) = binary(
        RecipeId::Fmod,
        packed("i64", &[16_777_217]),
        floats32(&[3.0], &[1]),
    );
    assert_eq!((dtype, f32s(&bytes)), ("f32", vec![1.0]));

    let (dtype, bytes) = binary(
        RecipeId::DivTrunc,
        packed("i64", &[(1 << 53) + 1]),
        floats64(&[10.0], &[1]),
    );
    assert_eq!((dtype, f64s(&bytes)), ("f64", vec![900_719_925_474_099.0]));

    let (dtype, bytes) = binary(
        RecipeId::Fmod,
        packed("i64", &[16_777_217]),
        packed("i64", &[3]),
    );
    assert_eq!((dtype, bytes), ("i64", 2i64.to_le_bytes().to_vec()));
}

/// IEEE results inside the promoted dtype: a NaN stays NaN, `fmod(inf, y)` is NaN, a quotient
/// that truncates to zero keeps the sign of the true quotient, the fmod keeps the sign of
/// the dividend, and a rank-zero `f64` scalar rounds into an `f32` vector.
#[test]
fn libtorch_follows_ieee_for_nonfinite_values_and_signed_zeros_in_the_quotient() {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let left = || floats32(&[nan, inf, -5.0, 5.0, -0.0, -0.4, 0.0], &[7]);
    let right = || floats32(&[2.0, 2.0, inf, -inf, 3.0, 1.0, -3.0], &[7]);

    let (_, bytes) = binary(RecipeId::DivTrunc, left(), right());
    let quotient = f32s(&bytes);

    assert!(quotient[0].is_nan());
    assert_eq!(quotient[1], inf);

    let signs: Vec<u32> = quotient[2..].iter().map(|value| value.to_bits()).collect();
    let negative_zero = (-0.0f32).to_bits();
    assert_eq!(
        signs,
        [
            negative_zero,
            negative_zero,
            negative_zero,
            negative_zero,
            negative_zero
        ]
    );

    let (_, bytes) = binary(RecipeId::Fmod, left(), right());
    let fmod = f32s(&bytes);

    assert!(fmod[0].is_nan() && fmod[1].is_nan());
    assert_eq!(&fmod[2..4], [-5.0, 5.0]);
    assert_eq!(fmod[4].to_bits(), negative_zero);
    assert_eq!(fmod[5], -0.4);
    assert_eq!(fmod[6].to_bits(), 0.0f32.to_bits());

    let vector = || floats32(&[0.35, 1.0], &[2]);
    let scalar = || floats64(&[0.1], &[]);
    let (dtype, bytes) = binary(RecipeId::Fmod, vector(), scalar());
    assert_eq!(dtype, "f32");
    assert_eq!(f32s(&bytes), [0.35f32 % 0.1f32, 1.0f32 % 0.1f32]);

    let (dtype, _) = binary(RecipeId::DivTrunc, scalar(), vector());
    assert_eq!(dtype, "f32");
}

/// LibTorch's `fmod` returns NaN where the quotient `x / y` of two finite operands overflows the
/// dtype, on the vectorized path only (ATen's CPU loop runs the vector body from two vectors of
/// elements on, a scalar `std::fmod` loop below that), although `std::fmod` is defined for every
/// finite pair and is what the operation documents. The reference rows of the fmod keep
/// such pairs out of the LibTorch comparison (the fmod overflow finding).
#[test]
fn libtorch_vectorized_fmod_is_nan_where_the_quotient_overflows() {
    let fmod = |count: usize| {
        let (_, bytes) = binary(
            RecipeId::Fmod,
            floats32(&vec![1.0e9; count], &[count as i64]),
            floats32(&vec![-1.0e-34; count], &[count as i64]),
        );
        f32s(&bytes)
    };

    let host = 1.0e9f32 % -1.0e-34f32;

    assert!(host.is_finite() && host > 0.0);
    assert_eq!(fmod(8), vec![host; 8], "the scalar loop is std::fmod");
    assert!(fmod(32).iter().all(|value| value.is_nan()));

    let fmod = |count: usize| {
        let (_, bytes) = binary(
            RecipeId::Fmod,
            floats64(&vec![1.2e156; count], &[count as i64]),
            floats64(&vec![-1.0e-217; count], &[count as i64]),
        );
        f64s(&bytes)
    };

    let host = 1.2e156f64 % -1.0e-217f64;

    assert!(host.is_finite() && host > 0.0);
    assert_eq!(fmod(4), vec![host; 4]);
    assert!(fmod(16).iter().all(|value| value.is_nan()));

    // A quotient that fits (the largest finite F32 over one) is exact on the vector path too.
    let (_, bytes) = binary(
        RecipeId::Fmod,
        floats32(&[3.0e38; 32], &[32]),
        floats32(&[7.0; 32], &[32]),
    );
    assert_eq!(f32s(&bytes), vec![3.0e38f32 % 7.0; 32]);
}

mod half_equality;

mod half_quotient;

mod half_fmod;

mod floor_remainder;

mod div_floor;

mod floor_division_int;

mod floor_remainder_int;

mod half_arithmetic;

mod half_div_floor_hypotheses;

mod half_div_floor;

mod half_div_floor_oracle;

mod half_div_floor_gradient;

mod half_div_floor_mixed;

mod half_remainder;
