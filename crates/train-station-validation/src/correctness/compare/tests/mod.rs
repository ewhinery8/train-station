pub(super) mod classification_demo;

use super::{compare_values, value_policy, vjp_policy};
use crate::correctness::derivatives::encoded_f32;
use crate::correctness::{CheckStatus, ComparisonPolicy, report_json};
use crate::report::{parse_json, write_json};

#[test]
fn int_promote_math_policies_match_the_f32_base_and_integer_controls_stay_exact() {
    for family in [
        "sqrt_int",
        "rsqrt_int",
        "exp_int",
        "exp2_int",
        "expm1_int",
        "log_int",
        "log2_int",
        "log10_int",
        "log1p_int",
        "sin_int",
        "cos_int",
        "tan_int",
        "asin_int",
        "acos_int",
        "atan_int",
        "sinh_int",
        "cosh_int",
        "tanh_int",
        "asinh_int",
        "acosh_int",
        "atanh_int",
        "erf_int",
        "erfc_int",
        "sigmoid_int",
    ] {
        let base = crate::correctness::dtype_int::promoted::base(family).unwrap();
        assert_eq!(value_policy(family), value_policy(base), "{family}");
        assert_eq!(value_policy(family), ComparisonPolicy::F32_IEEE, "{family}");
    }
    for family in [
        "reciprocal_int",
        "abs_int",
        "add_int",
        "cast_int",
        "promote_int",
    ] {
        assert_eq!(value_policy(family), ComparisonPolicy::I64, "{family}");
    }
}

#[test]
fn matching_nonfinite_pairs_have_finite_metrics_and_serializable_reports() {
    let reference = encoded_f32(
        vec![5],
        &[1.0, 1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
    );

    for family in ["pow", "pow_scalar"] {
        let policy = vjp_policy(family);
        assert_eq!(policy, ComparisonPolicy::F32_IEEE);
        let values = encoded_f32(
            vec![5],
            &[1.0, 3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        );
        let result = compare_values(&[values], std::slice::from_ref(&reference), policy);
        assert_eq!(result.status(), CheckStatus::Fail);
        let metrics = result.metrics().unwrap();
        assert_eq!(metrics.mismatches(), 1);
        assert_eq!(metrics.rms(), 2.0f64.sqrt());

        let obj = report_json::comparison_json(Some(&result), policy).unwrap();
        let mut bytes = Vec::new();
        write_json(&obj, &mut bytes).unwrap();
        parse_json(&bytes).unwrap();
        assert!(
            String::from_utf8(bytes)
                .unwrap()
                .contains("finite pair count")
        );

        let matching = compare_values(
            std::slice::from_ref(&reference),
            std::slice::from_ref(&reference),
            policy,
        );
        assert_eq!(matching.status(), CheckStatus::Pass);
        assert_eq!(matching.metrics().unwrap().rms(), 0.0);
    }

    let all_nonfinite = encoded_f32(vec![2], &[f32::NAN, f32::INFINITY]);
    let result = compare_values(
        std::slice::from_ref(&all_nonfinite),
        std::slice::from_ref(&all_nonfinite),
        ComparisonPolicy::F32_IEEE,
    );
    assert_eq!(result.metrics().unwrap().rms(), 0.0);
}

#[test]
fn ieee_class_sign_zero_and_finite_faults_still_fail_and_other_vjps_stay_strict() {
    for (left, right) in [
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
        (f32::INFINITY, f32::NEG_INFINITY),
        (f32::INFINITY, 1.0),
        (1.0, f32::INFINITY),
        (0.0, -0.0),
        (f32::from_bits(1.0f32.to_bits() + 256), 1.0),
    ] {
        let result = compare_values(
            &[encoded_f32(vec![1], &[left])],
            &[encoded_f32(vec![1], &[right])],
            vjp_policy("pow"),
        );
        assert_eq!(result.status(), CheckStatus::Fail);
    }

    // `add`, `fmod` and the unary domain operations are on the IEEE list (the derivative of a
    // domain operation at its boundary is `g / 0`); `copy` and the smooth unaries stay strict.
    for family in ["copy", "exp", "sin"] {
        assert_eq!(vjp_policy(family), ComparisonPolicy::F32);

        for value in [f32::NAN, f32::INFINITY] {
            let tensor = encoded_f32(vec![1], &[value]);
            assert_eq!(
                compare_values(
                    std::slice::from_ref(&tensor),
                    std::slice::from_ref(&tensor),
                    vjp_policy(family)
                )
                .status(),
                CheckStatus::Fail
            );
        }
    }

    for family in [
        "add",
        "fmod",
        "log",
        "log2",
        "log10",
        "log1p",
        "sqrt",
        "rsqrt",
        "reciprocal",
        "asin",
        "acos",
        "acosh",
        "atanh",
    ] {
        assert_eq!(vjp_policy(family), ComparisonPolicy::F32_IEEE, "{family}");
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let tensor = encoded_f32(vec![1], &[value]);
            let same = compare_values(
                std::slice::from_ref(&tensor),
                std::slice::from_ref(&tensor),
                vjp_policy(family),
            );
            assert_eq!(same.status(), CheckStatus::Pass, "{family} {value}");
        }

        let (plus, minus) = (
            encoded_f32(vec![1], &[f32::INFINITY]),
            encoded_f32(vec![1], &[f32::NEG_INFINITY]),
        );
        assert_eq!(
            compare_values(&[plus], &[minus], vjp_policy(family)).status(),
            CheckStatus::Fail,
            "{family}: the sign of an infinity is judged"
        );
    }
}
