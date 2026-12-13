//! Dispatch guards for shared wide-capable kernels and unrelated F32 paths.

use super::{CheckKind, CheckStatus, PathId, dispatch_rows};

#[test]
fn typed_normalization_dispatch_requires_the_known_identity_version_and_schedule() {
    for base in ["layer_norm", "rms_norm"] {
        let mut case = crate::correctness::dtype_f64::family_cases(&format!("{base}_f64"))
            .unwrap()
            .remove(0);
        case.checks = vec![CheckKind::Dispatch];
        for suffix in ["sse", "avx2", "avx512"] {
            let name = format!("{base}_cpu_typed_{suffix}");
            case.force_path = Some((name.clone(), "1.0.0".into()));
            let path = PathId::with_schedule((&name, "1.0.0"), ("typed-vector-serial", 1));
            assert_eq!(dispatch_rows(&case, &[path])[0].status, CheckStatus::Pass);

            for (version, schedule, workers) in [
                ("1.0.0", "opaque-serial", 1),
                ("1.0.0", "typed-vector-serial", 2),
            ] {
                let path = PathId::with_schedule((&name, version), (schedule, workers));
                assert_eq!(dispatch_rows(&case, &[path])[0].status, CheckStatus::Fail);
            }
        }

        case.force_path = None;
        for suffix in ["scalar", "typed_unknown"] {
            let path = PathId::new(format!("{base}_cpu_{suffix}"), "1.0.0");
            assert_eq!(dispatch_rows(&case, &[path])[0].status, CheckStatus::Fail);
        }
    }
}

#[test]
fn shared_softmax_wide_paths_preserve_family_and_forced_identity_guards() {
    for (family, base) in [
        ("softmax_f64", "softmax"),
        ("log_softmax_f64", "log_softmax"),
    ] {
        let mut case = crate::correctness::dtype_f64::family_cases(family)
            .unwrap()
            .remove(0);
        case.checks = vec![CheckKind::Dispatch];
        for suffix in ["scalar", "sse", "avx2", "avx512"] {
            let name = format!("{base}_cpu_{suffix}");
            let wide = PathId::new(&name, "1.0.0");
            assert_eq!(
                dispatch_rows(&case, std::slice::from_ref(&wide))[0].status,
                CheckStatus::Pass
            );
            case.force_path = Some((name.clone(), "1.0.0".to_string()));
            assert_eq!(
                dispatch_rows(&case, std::slice::from_ref(&wide))[0].status,
                CheckStatus::Pass
            );
            case.force_path = None;
        }

        for stray in ["exp_cpu_scalar", "softmax_cpu_f32", "log_softmax_cpu_f32"] {
            assert_eq!(
                dispatch_rows(&case, &[PathId::new(stray, "1.0.0")])[0].status,
                CheckStatus::Fail
            );
        }

        let other = if base == "softmax" {
            "log_softmax_cpu_scalar"
        } else {
            "softmax_cpu_scalar"
        };

        assert_eq!(
            dispatch_rows(&case, &[PathId::new(other, "1.0.0")])[0].status,
            CheckStatus::Fail
        );
    }
}

#[test]
fn scalar_power_admits_wide_float_paths_and_rejects_f32_only_paths() {
    let mut case = crate::correctness::dtype_f64::family_cases("pow_scalar_f64")
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    case.checks = vec![CheckKind::Dispatch];
    for suffix in ["scalar", "sse", "avx2"] {
        let wide = PathId::new(format!("pow_scalar_float_cpu_{suffix}"), "1.0.0");
        let rows = dispatch_rows(&case, &[wide]);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].status, CheckStatus::Pass);
        let narrow = PathId::new(format!("pow_scalar_cpu_{suffix}"), "1.0.0");
        assert_eq!(dispatch_rows(&case, &[narrow])[0].status, CheckStatus::Fail);
    }

    case.family = "pow_f64".to_string();
    let unrelated = PathId::new("pow_scalar_float_cpu_scalar", "1.0.0");
    assert_eq!(
        dispatch_rows(&case, &[unrelated])[0].status,
        CheckStatus::Fail
    );
}
