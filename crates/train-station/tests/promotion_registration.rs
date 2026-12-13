//! External view of F64, cast and promotion: everything here goes through the public API only.

use train_station::dtype::{DtypeIdentity, DtypeSpec};
use train_station::operation::Promotion;
use train_station::{
    BOOL_DTYPE, BuiltinCpuProvider, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Runtime, Tensor, TensorError,
    TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

fn builtin() -> train_station::RuntimeBuilder {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin provider installs")
}

#[test]
fn a_mixed_pair_promotes_to_f64_for_every_pairwise_operation() -> Result<(), TensorError> {
    let narrow = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?;
    let wide = Tensor::from_slice(&[1.0f64 + 2.0f64.powi(-40), 5.0, 0.5])?;
    for result in [
        narrow.add(&wide)?,
        wide.add(&narrow)?,
        narrow.sub(&wide)?,
        narrow.mul(&wide)?,
        narrow.div(&wide)?,
    ] {
        assert_eq!(result.dtype().identity(), F64_DTYPE.identity());
    }

    // The F32 operand is promoted exactly: the F64 operand's low bits survive.
    let sum = narrow.add(&wide)?.to_vec::<f64>()?;
    assert_eq!(sum[0], 2.0 + 2.0f64.powi(-40));

    Ok(())
}

#[test]
fn promotion_is_installed_in_the_catalog_and_cast_is_public() -> Result<(), TensorError> {
    let runtime = builtin().build()?;
    let promoted = runtime
        .catalog()
        .promoted_dtype(F32_DTYPE.identity(), F64_DTYPE.identity());
    assert_eq!(promoted, Some(F64_DTYPE.identity()));
    let reversed = runtime
        .catalog()
        .promoted_dtype(F64_DTYPE.identity(), F32_DTYPE.identity());
    assert_eq!(reversed, promoted);
    assert_eq!(
        runtime
            .catalog()
            .promoted_dtype(U128_DTYPE.identity(), I64_DTYPE.identity()),
        None
    );

    let wide = Tensor::from_slice(&[1.0f32, 2.0])?.cast(&F64_DTYPE)?;
    assert_eq!(wide.dtype().identity(), F64_DTYPE.identity());
    let back = wide.cast(&F32_DTYPE)?;
    assert_eq!(back.to_vec::<f32>()?, [1.0, 2.0]);

    // Casting to the dtype a tensor already has returns the same dtype.
    assert_eq!(
        back.cast(&F32_DTYPE)?.dtype().identity(),
        F32_DTYPE.identity()
    );

    Ok(())
}

#[test]
fn registering_a_pair_twice_fails_at_registration_in_either_order() {
    let mut builder = builtin();
    let error = builder
        .register_promotion(
            (F32_DTYPE.identity(), F64_DTYPE.identity()),
            F64_DTYPE.identity(),
        )
        .expect_err("the builtin provider registered this pair");
    assert_eq!(error.kind(), ErrorKind::Catalog);
    let error = builder
        .register_promotion(
            (F64_DTYPE.identity(), F32_DTYPE.identity()),
            F64_DTYPE.identity(),
        )
        .expect_err("pairs are unordered");
    assert_eq!(error.kind(), ErrorKind::Catalog);
    let error = builder
        .register_promotion(
            (F32_DTYPE.identity(), F32_DTYPE.identity()),
            F32_DTYPE.identity(),
        )
        .expect_err("a pair needs two dtypes");
    assert_eq!(error.kind(), ErrorKind::Catalog);
}

#[test]
fn a_promotion_without_a_cast_to_the_result_fails_at_build() {
    // Every built-in pair has a cast; a downstream dtype has none until it registers one.
    let outsider = Dtype::try_new(DtypeSpec {
        identity: DtypeIdentity {
            name: "outsider",
            version: "1.0.0",
        },
        width: 4,
        alignment: 4,
        element_stride: 4,
        caps: F32_DTYPE.caps(),
        zero: &[0; 4],
    })
    .expect("a valid descriptor");

    let mut builder = builtin();
    builder.register_dtype(outsider).expect("installs");
    builder
        .register_promotion(
            (outsider.identity(), F32_DTYPE.identity()),
            F32_DTYPE.identity(),
        )
        .expect("a pair without a rule registers");

    // No cast from the outsider to F32 exists, so the freeze rejects the table.
    let error = builder.build().err().expect("missing cast");
    assert_eq!(error.kind(), ErrorKind::Catalog);
}

#[test]
fn a_promotion_to_an_uninstalled_result_fails_at_build() {
    let mut builder = Runtime::builder();
    builder
        .register_promotion(
            (F32_DTYPE.identity(), F64_DTYPE.identity()),
            F64_DTYPE.identity(),
        )
        .expect("registration alone accepts it");

    let error = builder.build().err().expect("nothing is installed");
    assert_eq!(error.kind(), ErrorKind::Catalog);
}

#[test]
fn matmul_has_no_promotion_and_in_place_never_changes_the_target_dtype() -> Result<(), TensorError>
{
    let narrow = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2])?;
    let wide = Tensor::from_iter([1.0f64, 2.0, 3.0, 4.0], &[2, 2])?;
    let error = narrow
        .matmul(&wide)
        .and_then(|out| out.to_vec::<f32>())
        .expect_err("mixed matmul");
    assert_eq!(error.kind(), ErrorKind::Dtype);

    // An F32 target takes an F64 source as ATen's `canCast` does (computed in F64,
    // rounded once) and keeps its dtype; a complex source stays refused and changes nothing.
    let mut target = narrow.clone();
    target.add_(&wide)?;
    assert_eq!(target.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(target.to_vec::<f32>()?, [2.0, 4.0, 6.0, 8.0]);
    let complex = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2])?.cast(&C64_DTYPE)?;
    let before = target.to_vec::<f32>()?;
    let error = target
        .add_(&complex)
        .expect_err("an F32 target cannot take complex");
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(target.to_vec::<f32>()?, before);

    Ok(())
}

#[test]
fn each_source_receives_its_gradient_in_its_own_dtype() -> Result<(), TensorError> {
    let narrow = Tensor::from_slice(&[1.5f32, -2.0])?.requires_grad(true)?;
    let wide = Tensor::from_slice(&[0.25f64 + 2.0f64.powi(-40), 4.0])?.requires_grad(true)?;
    let loss = narrow.mul(&wide)?.sum()?;
    loss.backward()?;
    let narrow_grad = narrow.grad().expect("narrow grad");
    let wide_grad = wide.grad().expect("wide grad");
    assert_eq!(narrow_grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(wide_grad.dtype().identity(), F64_DTYPE.identity());

    // d/d(narrow) is the F64 value narrowed once; d/d(wide) keeps every F64 bit.
    assert_eq!(wide_grad.to_vec::<f64>()?, [1.5, -2.0]);
    assert_eq!(
        narrow_grad.to_vec::<f32>()?,
        [(0.25f64 + 2.0f64.powi(-40)) as f32, 4.0]
    );

    Ok(())
}

#[test]
fn f64_construction_and_unsupported_families_are_checked() -> Result<(), TensorError> {
    let zeros = Tensor::zeros_with(&[2, 3], TensorOptions::new(&F64_DTYPE))?;
    assert_eq!(zeros.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(zeros.to_vec::<f64>()?, [0.0; 6]);

    let exponential = Tensor::from_slice(&[0.0f64, f64::NEG_INFINITY, f64::INFINITY])?.exp()?;
    assert_eq!(exponential.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(exponential.to_vec::<f64>()?, [1.0, 0.0, f64::INFINITY]);

    let error = Tensor::from_slice(&[1.0f64, 2.0])?
        .bitwise_not()
        .expect_err("bitwise_not refuses F64");

    assert_eq!(error.kind(), ErrorKind::Dtype);
    Ok(())
}

/// ATen's `result_type` over the catalog table: the dimensioned operand wins inside a category,
/// a rank-zero operand of a higher category promotes, two operands of one rank class use the
/// table, and a true division converts a Bool or integer result to F32.
#[test]
fn the_catalog_result_dtype_applies_the_rank_zero_category_rule() -> Result<(), TensorError> {
    let runtime = builtin().build()?;
    let catalog = runtime.catalog();
    let result = |promotion: Promotion, first: (&Dtype, bool), second: (&Dtype, bool)| {
        catalog.result_dtype(
            promotion,
            [
                (first.0.identity(), first.1),
                (second.0.identity(), second.1),
            ],
        )
    };

    // (dimensioned, rank-zero, result)
    let rows: [(&Dtype, &Dtype, &Dtype); 14] = [
        (&F32_DTYPE, &F64_DTYPE, &F32_DTYPE),
        (&F16_DTYPE, &F64_DTYPE, &F16_DTYPE),
        (&F64_DTYPE, &F32_DTYPE, &F64_DTYPE),
        (&I32_DTYPE, &I64_DTYPE, &I32_DTYPE),
        (&I8_DTYPE, &BOOL_DTYPE, &I8_DTYPE),
        (&BOOL_DTYPE, &I16_DTYPE, &I16_DTYPE),
        (&I32_DTYPE, &F32_DTYPE, &F32_DTYPE),
        (&I64_DTYPE, &U128_DTYPE, &I64_DTYPE),
        (&C64_DTYPE, &F64_DTYPE, &C64_DTYPE),
        (&C64_DTYPE, &C128_DTYPE, &C64_DTYPE),
        (&F32_DTYPE, &C128_DTYPE, &C64_DTYPE),
        (&F64_DTYPE, &C64_DTYPE, &C128_DTYPE),
        (&F32_DTYPE, &C64_DTYPE, &C64_DTYPE),
        (&I32_DTYPE, &C64_DTYPE, &C64_DTYPE),
    ];
    for (vector, scalar, expected) in rows {
        for order in [
            [(vector, false), (scalar, true)],
            [(scalar, true), (vector, false)],
        ] {
            assert_eq!(
                result(Promotion::Pairwise, order[0], order[1]),
                Some(expected.identity()),
                "{} with a rank-zero {}",
                vector.identity().name,
                scalar.identity().name
            );
        }
    }

    // Two vectors, or two rank-zero operands, keep the table.
    for ranks in [(false, false), (true, true)] {
        assert_eq!(
            result(
                Promotion::Pairwise,
                (&F32_DTYPE, ranks.0),
                (&F64_DTYPE, ranks.1)
            ),
            Some(F64_DTYPE.identity())
        );
        assert_eq!(
            result(
                Promotion::Pairwise,
                (&C64_DTYPE, ranks.0),
                (&F64_DTYPE, ranks.1)
            ),
            Some(C128_DTYPE.identity())
        );
    }

    // No rule for a pair of two vectors the table refuses.
    assert_eq!(
        result(
            Promotion::Pairwise,
            (&U128_DTYPE, false),
            (&I64_DTYPE, false)
        ),
        None
    );

    // A true division converts a mixed integer pair to F32 and leaves floats alone.
    for ranks in [(false, false), (false, true)] {
        assert_eq!(
            result(
                Promotion::PairwiseQuotient,
                (&I32_DTYPE, ranks.0),
                (&I64_DTYPE, ranks.1)
            ),
            Some(F32_DTYPE.identity())
        );
    }
    assert_eq!(
        result(
            Promotion::PairwiseQuotient,
            (&F32_DTYPE, false),
            (&F64_DTYPE, true)
        ),
        Some(F32_DTYPE.identity())
    );

    // ATen's `promoteTypes` has no rule for `u16`, `u32` and `u64` beside another dtype: the shift
    // refuses a pair of one rank class and a dimensioned Bool, not a rank-zero operand beside a
    // dimensioned integer (the dimensioned dtype wins there) and not the table's own pairs.
    let shift = |first: (&Dtype, bool), second: (&Dtype, bool)| {
        result(Promotion::PairwiseShift, first, second)
    };

    for pair in [
        (&I32_DTYPE, &U16_DTYPE),
        (&U16_DTYPE, &I32_DTYPE),
        (&U8_DTYPE, &U64_DTYPE),
        (&I64_DTYPE, &U32_DTYPE),
    ] {
        for ranks in [(false, false), (true, true)] {
            assert_eq!(shift((pair.0, ranks.0), (pair.1, ranks.1)), None);
            assert!(
                result(
                    Promotion::PairwiseIntegral,
                    (pair.0, ranks.0),
                    (pair.1, ranks.1)
                )
                .is_some()
            );
        }
    }

    assert_eq!(shift((&BOOL_DTYPE, false), (&U16_DTYPE, true)), None);
    assert_eq!(
        shift((&BOOL_DTYPE, true), (&U16_DTYPE, false)),
        Some(U16_DTYPE.identity())
    );
    assert_eq!(
        shift((&I32_DTYPE, false), (&U16_DTYPE, true)),
        Some(I32_DTYPE.identity())
    );
    assert_eq!(
        shift((&I32_DTYPE, true), (&U16_DTYPE, false)),
        Some(U16_DTYPE.identity())
    );
    assert_eq!(
        shift((&I8_DTYPE, false), (&U8_DTYPE, false)),
        Some(I16_DTYPE.identity())
    );

    Ok(())
}
