use super::*;

#[test]
fn integer_refusals_do_not_become_future_work() {
    let rows = rows();
    assert!(!rows.is_empty());
    assert!(
        rows.iter()
            .all(|row| row.kind() == ObligationKind::ReferenceGap)
    );

    for dtype in HOST_DTYPES {
        for operation in [
            "gelu",
            "layer_norm",
            "leaky_relu",
            "lerp",
            "silu",
            "std",
            "var",
        ] {
            let row = rows
                .iter()
                .find(|row| row.dtype() == dtype && row.path() == operation)
                .unwrap_or_else(|| panic!("missing refusal: {operation}/{dtype}"));
            assert_eq!(row.kind(), ObligationKind::ReferenceGap, "{}", row.id());
        }
    }
}

#[test]
fn internal_and_composed_routes_do_not_create_dtype_gaps() {
    for rows in [rows(), half_rows(), complex_rows()] {
        assert!(!rows.is_empty());
        for row in &rows {
            assert!(
                !INTERNAL_OPERATIONS
                    .iter()
                    .any(|(internal, _)| *internal == row.path()),
                "{} already has a named public owner",
                row.id()
            );
            assert_eq!(row.kind(), ObligationKind::ReferenceGap, "{}", row.id());
        }
    }

    let half = half_rows();
    for dtype in HALF_DTYPES {
        assert!(
            !half.iter().any(|row| {
                row.dtype() == dtype && row.path() == "scaled_dot_product_attention"
            })
        );
    }
}

#[test]
fn an_unrecorded_refusal_stays_future_work() {
    for operation in ["add", "lerp"] {
        assert_eq!(
            refused_or_future(operation, "f64"),
            ObligationKind::FutureGap
        );
    }
}

#[test]
fn integer_gaps_remain_separate_from_arithmetic_and_structural_obligations() {
    let rows = rows();
    for operation in ["square", "clamp", "fmod_scalar", "remainder_scalar"] {
        assert!(
            !rows
                .iter()
                .any(|row| row.path() == operation && row.dtype() == "bool")
        );
    }

    for dtype in HOST_DTYPES {
        for path in ["matmul", "bmm", "linear"] {
            let found = rows
                .iter()
                .find(|row| row.dtype() == dtype && row.path() == path);
            if dtype == "bool" {
                assert_eq!(
                    found.map(LedgerRow::kind),
                    Some(ObligationKind::ReferenceGap)
                );
            } else {
                assert!(found.is_none(), "{dtype} {path}");
            }
        }
        assert!(!rows.iter().any(|row| row.dtype() == dtype
            && matches!(
                row.path(),
                "sum"
                    | "sum_dims"
                    | "product"
                    | "mean"
                    | "cumsum"
                    | "cumprod"
                    | "cast"
                    | "copy_host"
            )));
    }

    let left = train_station::Tensor::from_slice(&[1i64, 2]).unwrap();
    let right = train_station::Tensor::from_slice(&[3i64, 4]).unwrap();

    assert_eq!(
        left.matmul(&right).unwrap().to_vec::<i64>().unwrap(),
        vec![11]
    );

    let flags =
        train_station::Tensor::from_slice(&[train_station::Bool(1), train_station::Bool(0)])
            .unwrap();
    assert_eq!(
        flags.matmul(&flags).map(|_| ()).unwrap_err().kind(),
        train_station::ErrorKind::Dtype
    );
    assert_eq!(
        rows.iter()
            .find(|row| row.path() == "lerp" && row.dtype() == "i32")
            .map(LedgerRow::kind),
        Some(ObligationKind::ReferenceGap)
    );
}

#[test]
fn half_and_complex_gaps_are_reference_gaps_only_where_libtorch_refuses() {
    let kind = |rows: &[LedgerRow], operation: &str, dtype: &str| {
        rows.iter()
            .find(|row| row.path() == operation && row.dtype() == dtype)
            .map(LedgerRow::kind)
    };
    let half = half_rows();
    let complex = complex_rows();

    // LibTorch refuses a bitwise operation on floats and `sign` on complex.
    assert_eq!(
        kind(&half, "bitwise_and", "f16"),
        Some(ObligationKind::ReferenceGap)
    );
    assert_eq!(
        kind(&complex, "sign", "c64"),
        Some(ObligationKind::ReferenceGap)
    );
    // Half and complex `cumsum` are implemented scans, so they leave no gap row.
    assert_eq!(kind(&half, "cumsum", "bf16"), None);
    assert_eq!(kind(&complex, "cumsum", "c128"), None);
    // An implemented pair has no gap row, and the families stay apart.
    assert_eq!(kind(&half, "matmul", "f16"), None);
    assert!(half.iter().all(|row| row.family() == "dtype_half_gap"));
    assert!(
        complex
            .iter()
            .all(|row| row.family() == "dtype_complex_gap")
    );
}
