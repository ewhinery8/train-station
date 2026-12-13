//! External view of the thirteen built-in dtypes: construction round trips and the promotion table.

use std::fmt::Debug;

use train_station::{
    BOOL_DTYPE, Bool, BuiltinCpuProvider, Dtype, Element, ErrorKind, F32_DTYPE, F64_DTYPE,
    I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Runtime, Tensor, TensorError,
    TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

fn round_trip<T: Element + PartialEq + Debug>(values: &[T]) -> Result<(), TensorError> {
    let dtype = T::descriptor();
    let tensor = Tensor::from_slice(values)?;
    assert_eq!(tensor.dtype().identity(), dtype.identity());
    assert_eq!(tensor.to_vec::<T>()?, values);

    let read = tensor.host_read::<T>()?;
    let slice: &[T] = read.as_ref();
    assert_eq!(slice.as_ptr() as usize % dtype.alignment(), 0);

    let zeros = Tensor::zeros_with(&[2, 3], TensorOptions::new(dtype))?;
    assert_eq!(zeros.dtype().identity(), dtype.identity());
    let zero_read = zeros.host_read::<T>()?;
    let zero_slice: &[T] = zero_read.as_ref();
    assert_eq!(zero_slice.len(), 6);
    assert_eq!(zero_slice.as_ptr() as usize % dtype.alignment(), 0);

    Ok(())
}

#[test]
fn every_integer_dtype_round_trips_its_extremes_and_aligns_to_its_descriptor()
-> Result<(), TensorError> {
    round_trip(&[i8::MIN, -1, 0, i8::MAX])?;
    round_trip(&[0u8, 1, 200, u8::MAX])?;
    round_trip(&[i16::MIN, -1, 0, i16::MAX])?;
    round_trip(&[0u16, 1, 40_000, u16::MAX])?;
    round_trip(&[i32::MIN, -1, 0, i32::MAX])?;
    round_trip(&[0u32, 1, 3_000_000_000, u32::MAX])?;
    round_trip(&[i64::MIN, -1, 0, i64::MAX])?;
    round_trip(&[0u64, 1, 1 << 63, u64::MAX])?;
    round_trip(&[i128::MIN, -1, 0, i128::MAX])?;
    round_trip(&[0u128, 1, 1 << 127, u128::MAX])?;

    assert_eq!(I128_DTYPE.alignment(), 16);
    assert_eq!(U128_DTYPE.width(), 16);
    assert_eq!(U128_DTYPE.element_stride(), 16);

    for (dtype, width) in [
        (&I8_DTYPE, 1),
        (&U8_DTYPE, 1),
        (&I16_DTYPE, 2),
        (&U16_DTYPE, 2),
        (&I32_DTYPE, 4),
        (&U32_DTYPE, 4),
        (&U64_DTYPE, 8),
    ] {
        assert_eq!(dtype.width(), width);
        assert!(dtype.caps().integer && dtype.caps().host_native);
        assert_eq!(dtype.zero_encoding(), vec![0u8; width]);
    }

    Ok(())
}

const ORDER: [&Dtype; 13] = [
    &BOOL_DTYPE,
    &I8_DTYPE,
    &U8_DTYPE,
    &I16_DTYPE,
    &U16_DTYPE,
    &I32_DTYPE,
    &U32_DTYPE,
    &I64_DTYPE,
    &U64_DTYPE,
    &I128_DTYPE,
    &U128_DTYPE,
    &F32_DTYPE,
    &F64_DTYPE,
];

/// Row `a`, column `b`: the promoted dtype name, `-` when an explicit cast is needed. Bool takes
/// part as U8, as in the workspace promotion rule; the diagonal is the dtype itself.
#[rustfmt::skip]
const EXPECTED: [[&str; 13]; 13] = [
    //        bool    i8      u8      i16     u16     i32     u32     i64     u64     i128    u128    f32    f64
    /*bool*/ ["bool", "i16",  "u8",   "i16",  "u16",  "i32",  "u32",  "i64",  "u64",  "i128", "u128", "f32", "f64"],
    /*i8  */ ["i16",  "i8",   "i16",  "i16",  "i32",  "i32",  "i64",  "i64",  "i128", "i128", "-",    "f32", "f64"],
    /*u8  */ ["u8",   "i16",  "u8",   "i16",  "u16",  "i32",  "u32",  "i64",  "u64",  "i128", "u128", "f32", "f64"],
    /*i16 */ ["i16",  "i16",  "i16",  "i16",  "i32",  "i32",  "i64",  "i64",  "i128", "i128", "-",    "f32", "f64"],
    /*u16 */ ["u16",  "i32",  "u16",  "i32",  "u16",  "i32",  "u32",  "i64",  "u64",  "i128", "u128", "f32", "f64"],
    /*i32 */ ["i32",  "i32",  "i32",  "i32",  "i32",  "i32",  "i64",  "i64",  "i128", "i128", "-",    "f32", "f64"],
    /*u32 */ ["u32",  "i64",  "u32",  "i64",  "u32",  "i64",  "u32",  "i64",  "u64",  "i128", "u128", "f32", "f64"],
    /*i64 */ ["i64",  "i64",  "i64",  "i64",  "i64",  "i64",  "i64",  "i64",  "i128", "i128", "-",    "f32", "f64"],
    /*u64 */ ["u64",  "i128", "u64",  "i128", "u64",  "i128", "u64",  "i128", "u64",  "i128", "u128", "f32", "f64"],
    /*i128*/ ["i128", "i128", "i128", "i128", "i128", "i128", "i128", "i128", "i128", "i128", "-",    "f32", "f64"],
    /*u128*/ ["u128", "-",    "u128", "-",    "u128", "-",    "u128", "-",    "u128", "-",    "u128", "f32", "f64"],
    /*f32 */ ["f32",  "f32",  "f32",  "f32",  "f32",  "f32",  "f32",  "f32",  "f32",  "f32",  "f32",  "f32", "f64"],
    /*f64 */ ["f64",  "f64",  "f64",  "f64",  "f64",  "f64",  "f64",  "f64",  "f64",  "f64",  "f64",  "f64", "f64"],
];

#[test]
fn the_catalog_registers_seventeen_dtypes_and_preserves_integer_promotions()
-> Result<(), TensorError> {
    let runtime = Runtime::builder().install(BuiltinCpuProvider)?.build()?;

    let catalog = runtime.catalog();
    let names: Vec<&str> = catalog.dtypes().iter().map(Dtype::name).collect();

    assert_eq!(
        names,
        [
            "f32", "bool", "i64", "f64", "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128",
            "u128", "f16", "bf16", "c64", "c128"
        ]
    );

    for (row, first) in ORDER.iter().enumerate() {
        for (column, second) in ORDER.iter().enumerate() {
            let promoted = catalog.promoted_dtype(first.identity(), second.identity());
            let expected = EXPECTED[row][column];
            assert_eq!(
                promoted.map(|identity| identity.name).unwrap_or("-"),
                expected,
                "{} with {}",
                first.name(),
                second.name()
            );
        }
    }

    Ok(())
}

#[test]
fn a_pair_without_a_promotion_rule_is_a_dtype_error() -> Result<(), TensorError> {
    let unsigned = Tensor::from_slice(&[1u128, 2])?;
    let signed = Tensor::from_slice(&[1i8, 2])?;
    for error in [unsigned.add(&signed), signed.mul(&unsigned)] {
        assert_eq!(error.expect_err("no rule").kind(), ErrorKind::Dtype);
    }

    let boolean = Tensor::from_slice(&[Bool(1), Bool(0)])?;
    assert_eq!(boolean.dtype().identity(), BOOL_DTYPE.identity());
    Ok(())
}
