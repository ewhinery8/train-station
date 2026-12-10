use super::{
    F64_UNARY_ULP_BOUNDS, FINITE_EXPONENT_FIELDS, boundary_values, candidate_forward,
    candidate_gradient, correctly_rounded_root, gradient_inputs, gradient_seeds, log_spaced_values,
    score_forward, score_gradient, ulp_bound,
};
use crate::correctness::oracle::tests::test_support::{Threading, isas};
use crate::correctness::oracle::types::OracleStatus;

const PER_BINADE: u64 = 64;

fn sweep_inputs() -> Vec<f64> {
    let mut inputs = log_spaced_values(PER_BINADE);
    inputs.extend(boundary_values());

    inputs
}

#[test]
fn the_sweep_reaches_every_binade_and_each_boundary_class() {
    let values = log_spaced_values(PER_BINADE);
    let mut per_binade = vec![0u64; FINITE_EXPONENT_FIELDS as usize];

    for value in &values {
        per_binade[((value.to_bits() >> 52) & 0x7ff) as usize] += 1;
    }

    assert!(per_binade.iter().all(|count| *count == PER_BINADE * 2));
    assert!(values.iter().any(|value| value.is_sign_negative()));

    let boundary = boundary_values();
    assert!(boundary.iter().any(|value| value.to_bits() == 0));
    assert!(boundary.iter().any(|value| value.to_bits() == 1 << 63));
    assert!(boundary.contains(&f64::from_bits(1)));
    assert!(boundary.contains(&f64::MAX));
    assert!(boundary.contains(&f64::INFINITY));
    assert!(boundary.iter().any(|value| value.is_nan()));
    assert!(boundary.contains(&f64::MAX.sqrt()));
}

#[test]
fn the_reference_root_is_correctly_rounded_even_next_to_a_midpoint() {
    // Exact roots, including a subnormal radicand.
    assert_eq!(correctly_rounded_root(4.0), 2.0);
    assert_eq!(correctly_rounded_root(0.25), 0.5);
    assert_eq!(correctly_rounded_root(f64::from_bits(1)), 2.0f64.powi(-537));

    // The roots of `1 - 2^-53` and `1 + 2^-52` lie `2^-109` and `2^-107` below a midpoint: they
    // round down to `1 - 2^-53` and to one, which double-double cannot tell.
    let below_one = f64::from_bits(1.0f64.to_bits() - 1);
    assert_eq!(correctly_rounded_root(below_one), below_one);
    assert_eq!(
        correctly_rounded_root(f64::from_bits(1.0f64.to_bits() + 1)),
        1.0
    );

    // The host root is correctly rounded too: the two agree on every positive sweep input.
    for x in sweep_inputs()
        .into_iter()
        .filter(|x| x.is_finite() && *x > 0.0)
    {
        assert_eq!(
            correctly_rounded_root(x).to_bits(),
            x.sqrt().to_bits(),
            "{x:e}"
        );
    }
}

#[test]
fn sqrt_and_square_sweeps_are_within_their_bound_on_every_isa() {
    let inputs = sweep_inputs();

    for (family, bound) in F64_UNARY_ULP_BOUNDS.into_iter().take(2) {
        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_forward(&runtime, family, &inputs);
            let score = score_forward(family, bound, &inputs, &candidate);

            assert_eq!(score.checked, inputs.len(), "{family} {isa}");
            assert_eq!(score.failures, 0, "{family} {isa}: {score:?}");
            assert!(score.max_ulp <= bound, "{family} {isa}: {score:?}");
        }
    }
}

#[test]
fn an_injected_fault_above_the_bound_is_rejected() {
    let runtime = isas(Threading::CallerOnly).swap_remove(0).1;
    let inputs = sweep_inputs();

    for (family, bound) in F64_UNARY_ULP_BOUNDS.into_iter().take(7) {
        let clean = candidate_forward(&runtime, family, &inputs);
        assert_eq!(score_forward(family, bound, &inputs, &clean).failures, 0);

        // Metric: ULP distance. Perturb one ordinary result to `bound + 1` ULP away.
        let ordinary = inputs
            .iter()
            .position(|x| *x == 1.0)
            .expect("an ordinary input");
        let mut faulty = clean.clone();
        faulty[ordinary] = f64::from_bits(faulty[ordinary].to_bits() + u64::from(bound) + 1);

        let score = score_forward(family, bound, &inputs, &faulty);

        assert_eq!(score.failures, 1, "{family}");
        assert_eq!(score.first_failure, Some(inputs[ordinary].to_bits()));
        assert_eq!(score.max_ulp, bound + 1);

        // The sign of a zero result is part of the contract, which the ULP distance cannot see.
        let zero = clean
            .iter()
            .position(|value| *value == 0.0)
            .expect("a zero result");
        let mut flipped = clean.clone();
        flipped[zero] = -flipped[zero];

        assert_eq!(score_forward(family, bound, &inputs, &flipped).failures, 1);

        // NaN input must give NaN, except sign(NaN), whose exact result is zero.
        let nan = inputs.iter().position(|x| x.is_nan()).expect("a NaN");
        let mut finite = clean;
        finite[nan] = if family == "sign_f64" { 1.0 } else { 0.0 };

        assert_eq!(score_forward(family, bound, &inputs, &finite).failures, 1);
    }
}

#[test]
fn the_bound_table_names_each_swept_family() {
    assert_eq!(ulp_bound("sqrt_f64"), Some(0));
    assert_eq!(ulp_bound("square_f64"), Some(0));
    assert_eq!(ulp_bound("rsqrt_f64"), Some(1));
    assert_eq!(ulp_bound("reciprocal_f64"), Some(0));
    assert_eq!(ulp_bound("sin_f64"), Some(1));
    assert_eq!(ulp_bound("cos_f64"), Some(1));
    assert_eq!(ulp_bound("tan_f64"), Some(3));
    assert_eq!(ulp_bound("asin_f64"), Some(1));
    assert_eq!(ulp_bound("acos_f64"), Some(1));
    assert_eq!(ulp_bound("atan_f64"), Some(1));

    for (family, bound) in [
        ("sinh_f64", 2),
        ("cosh_f64", 1),
        ("tanh_f64", 2),
        ("asinh_f64", 4),
        ("acosh_f64", 2),
        ("atanh_f64", 3),
    ] {
        assert_eq!(ulp_bound(family), Some(bound));
    }
}

#[test]
fn group_one_sweeps_match_the_integer_reference_and_are_bitwise_invariant() {
    let inputs = sweep_inputs();

    for (family, bound) in F64_UNARY_ULP_BOUNDS.into_iter().skip(2).take(5) {
        let mut baseline = None;

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_forward(&runtime, family, &inputs);
            let score = score_forward(family, bound, &inputs, &candidate);

            assert_eq!(score.checked, inputs.len());
            assert_eq!(score.failures, 0, "{family} {isa}: {score:?}");
            assert_eq!(score.max_ulp, bound, "{family} {isa}");

            let bits: Vec<u64> = candidate.iter().map(|value| value.to_bits()).collect();

            if let Some(expected) = &baseline {
                assert_eq!(&bits, expected, "{family} {isa}");
            } else {
                baseline = Some(bits);
            }
        }
    }
}

#[test]
fn integer_references_cover_exact_powers_and_rounding_boundaries() {
    use super::root::{reciprocal, reciprocal_root};

    for (input, reciprocal_value, root_value) in [
        (1.0, 1.0, 1.0),
        (4.0, 0.25, 0.5),
        (0.25, 4.0, 2.0),
        (f64::from_bits(1), f64::INFINITY, 2.0f64.powi(537)),
        (2.0f64.powi(1022), 2.0f64.powi(-1022), 2.0f64.powi(-511)),
    ] {
        assert_eq!(reciprocal(input), reciprocal_value);
        assert_eq!(reciprocal_root(input), root_value);
    }

    // Around one, reciprocal and reciprocal root cross distinct rounding midpoints.
    let below_one = f64::from_bits(1.0f64.to_bits() - 1);
    let above_one = f64::from_bits(1.0f64.to_bits() + 1);

    assert_eq!(reciprocal_root(below_one), 1.0);
    assert_eq!(reciprocal_root(above_one), below_one);

    let overflow_edge = 1u64 << 50;
    for bits in [
        overflow_edge - 1,
        overflow_edge,
        overflow_edge + 1,
        f64::MAX.to_bits(),
    ] {
        let input = f64::from_bits(bits);

        assert_eq!(reciprocal(input).to_bits(), (1.0 / input).to_bits());
    }

    for input in sweep_inputs()
        .into_iter()
        .filter(|value| value.is_finite() && *value > 0.0)
    {
        assert_eq!(
            reciprocal(input).to_bits(),
            (1.0 / input).to_bits(),
            "{input:e}"
        );
    }
}

#[test]
fn group_one_seeded_gradients_pass_and_faults_are_rejected() {
    let values = log_spaced_values(4);

    for family in [
        "abs_f64",
        "neg_f64",
        "sign_f64",
        "rsqrt_f64",
        "reciprocal_f64",
    ] {
        // Existing root integration cases own the extreme ATen overflow/underflow branches;
        // f64_vjp models the normal derivative form.
        let inputs: Vec<f64> = values
            .iter()
            .copied()
            .filter(|value| (1.0e-90..1.0e90).contains(&value.abs()))
            .collect();
        let seeds = gradient_seeds(inputs.len());

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let mut candidate = candidate_gradient(&runtime, family, &inputs, &seeds);
            let score = score_gradient(family, &inputs, &seeds, &candidate);

            assert_eq!(
                score.status,
                OracleStatus::Pass,
                "{family} {isa}: {score:?}"
            );

            let ordinary = inputs
                .iter()
                .position(|value| (1.0..2.0).contains(value))
                .unwrap();
            candidate[ordinary] += 1.0;

            assert_eq!(
                score_gradient(family, &inputs, &seeds, &candidate).status,
                OracleStatus::Fail
            );
        }
    }
}

#[test]
fn saved_output_gradients_satisfy_the_vjp_targets_and_a_planted_error_is_rejected() {
    let mut values = log_spaced_values(4);
    values.extend(boundary_values());

    for family in ["sqrt_f64", "square_f64"] {
        let inputs = gradient_inputs(family, &values);
        let seeds = gradient_seeds(inputs.len());

        for (isa, runtime) in isas(Threading::CallerOnly) {
            let candidate = candidate_gradient(&runtime, family, &inputs, &seeds);
            let score = score_gradient(family, &inputs, &seeds, &candidate);

            assert_eq!(
                score.status,
                OracleStatus::Pass,
                "{family} {isa}: {score:?}"
            );
        }

        let runtime = isas(Threading::CallerOnly).swap_remove(0).1;
        let mut faulty = candidate_gradient(&runtime, family, &inputs, &seeds);
        let ordinary = inputs
            .iter()
            .position(|x| (1.0..2.0).contains(&x.abs()))
            .expect("an ordinary input");

        // Metric: bound ratio. 64 ULP is far past the allowance of a few roundings.
        faulty[ordinary] = f64::from_bits(faulty[ordinary].to_bits() + 64);
        let score = score_gradient(family, &inputs, &seeds, &faulty);

        assert_eq!(score.status, OracleStatus::Fail, "{family}");
    }
}
