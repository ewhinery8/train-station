//! Exhaustive oracle tests on chunk samples; full \(2^{32}\) runs use the validator's `--exhaustive`.

use train_station::{BuiltinCpuProvider, Runtime};

use super::super::exhaustive::{ChunkScore, score_square_chunk};
use super::super::exhaustive_isa::{ForcedIsa, kernel_name, run_inplace};
use super::super::exhaustive_unary::{
    run_candidate, score_outputs, score_unary_chunk, unary_limit,
};

fn runtime() -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn assert_chunk(family: &str, score: &ChunkScore) {
    assert_eq!(score.unresolved, 0, "{family} {score:?}");
    assert_eq!(score.class_failures, 0, "{family} {score:?}");
    assert!(score.max_ulp <= unary_limit(family), "{family} {score:?}");
}

#[test]
fn forced_abs_kernels_name_their_isa() {
    use train_station::kernel::DispatchMode;
    use train_station::{BuiltinCpuProvider, Runtime, Tensor};

    use super::super::exhaustive_isa::{ForcedIsa, kernel_name};
    for isa in ForcedIsa::ALL {
        let name = kernel_name("abs", isa);
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_mode(DispatchMode::force(&name, "1.0.0"))
            .dispatch_trace_limit(1)
            .build()
            .unwrap();
        let values = [1.0f32, -2.0, 0.0, 4.0];
        runtime.enter(|| {
            let tensor = Tensor::from_iter(values, &[4]).unwrap();
            tensor.abs().unwrap().to_vec::<f32>().unwrap();
        });
        let path = runtime.selected_paths();
        assert_eq!(path[0].name, name, "{}", isa.label());
    }
}

#[test]
fn square_candidate_chunk_matches_oracle_on_samples() {
    let samples = [
        0.0f32,
        -0.0,
        1.0,
        -2.0,
        f32::from_bits(1),
        f32::NAN,
        f32::MAX,
    ];
    let score = runtime()
        .enter(|| score_square_chunk("square", &samples))
        .expect("square chunk");
    assert_eq!(score.class_failures, 0);
    assert_eq!(score.max_ulp, 0);
}

/// Samples mix inputs outside the mathematical domain (scored as IEEE results), NaN, and
/// subnormals in one chunk.
#[test]
fn unary_math_candidate_chunk_matches_oracle_on_samples() {
    let runtime = runtime();
    let samples = [
        0.5f32,
        1.0,
        2.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::NAN,
        f32::INFINITY,
        -0.0,
        -1.0,
        -3.0,
    ];
    // `sign` is excluded: the candidate keeps NaN/±0 where torch returns +0.
    for family in [
        "exp",
        "log",
        "sqrt",
        "abs",
        "neg",
        "reciprocal",
        "rsqrt",
        "log1p",
        "log2",
        "log10",
        "asin",
        "acos",
        "acosh",
        "atanh",
    ] {
        let score = runtime
            .enter(|| score_unary_chunk(family, &samples))
            .unwrap();
        assert_chunk(family, &score);
        let expected_outside = samples
            .iter()
            .filter(|x| crate::correctness::seed_families::outside_domain(family, **x))
            .count() as u64;
        assert_eq!(score.outside_domain, expected_outside, "{family}");
    }
}

/// Dense edge + stride probe before full-domain runs (not a \(2^{32}\) proof).
#[test]
fn unary_math_open_ops_dense_edge_probe() {
    let runtime = runtime();
    let mut samples = vec![
        0.0f32,
        -0.0,
        1.0,
        -1.0 + f32::EPSILON,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        0.5,
        -0.5,
        2.0,
        f32::from_bits(0x3ed4_13d0),
        f32::from_bits(0xbe95_f619),
        16.0,
        -16.0,
        88.0,
        -18.0,
        -19.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    samples.extend((-126i32..=127).map(|n| 2.0f32.powi(n)));
    samples.extend((0..u32::MAX - 2048).step_by(2048).map(f32::from_bits));
    for family in ["expm1", "log1p", "log2", "log10", "log"] {
        let score = runtime
            .enter(|| score_unary_chunk(family, &samples))
            .unwrap();
        assert_chunk(family, &score);
    }
}

#[test]
fn exhaustive_activation_chunks_match_oracle_and_inplace_on_each_isa() {
    use train_station::kernel::DispatchMode;

    // Nineteen elements exercise packed lanes, a tail, and the subnormal rounding boundary.
    let samples = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        -2.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(2),
        -f32::from_bits(2),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for family in ["sigmoid", "silu", "gelu", "relu", "leaky_relu", "clamp"] {
        let mut scalar_outputs = [Vec::new(), Vec::new(), Vec::new()];
        for isa in ForcedIsa::ALL {
            let name = kernel_name(family, isa);
            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .dispatch_mode(DispatchMode::force(&name, "1.0.0"))
                .dispatch_trace_limit(1)
                .build()
                .unwrap();
            for (index, inputs) in [&[][..], &samples[..1], &samples[..]]
                .into_iter()
                .enumerate()
            {
                let candidate = runtime
                    .enter(|| run_candidate(family, inputs))
                    .unwrap()
                    .unwrap();
                let inplace = runtime
                    .enter(|| run_inplace(family, inputs))
                    .unwrap()
                    .unwrap();
                let bits: Vec<_> = candidate.iter().map(|value| value.to_bits()).collect();
                assert_eq!(
                    bits,
                    inplace
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "{family} {}",
                    isa.label()
                );
                if isa == ForcedIsa::Scalar {
                    scalar_outputs[index] = bits;
                } else {
                    assert_eq!(bits, scalar_outputs[index], "{family} {}", isa.label());
                }
                let mut score = ChunkScore::default();
                score_outputs(family, &inputs.to_vec(), &candidate, &mut score).unwrap();
                assert_chunk(family, &score);
                assert_eq!(score.histogram.total(), inputs.len() as u64, "{family}");
            }
            assert_eq!(runtime.selected_paths()[0].name, name);
        }
    }
}

#[test]
fn exhaustive_activation_sigmoid_regression_inputs_match_oracle() {
    let inputs: Vec<_> = [0xc069_c069, 0xc11e_c11e, 0xc178_c178]
        .into_iter()
        .map(f32::from_bits)
        .collect();
    let score = runtime()
        .enter(|| score_unary_chunk("sigmoid", &inputs))
        .unwrap();
    assert_chunk("sigmoid", &score);
}

#[test]
fn exhaustive_activation_silu_regression_inputs_match_oracle() {
    let inputs: Vec<_> = [0xbef9_bef9, 0xbf44_bf44, 0xc072_c072]
        .into_iter()
        .map(f32::from_bits)
        .collect();
    let score = runtime()
        .enter(|| score_unary_chunk("silu", &inputs))
        .unwrap();
    assert_chunk("silu", &score);
}

#[test]
fn exhaustive_activation_subnormal_rounding_certificates_reject_wrong_zero_classes() {
    for family in ["silu", "gelu"] {
        for (input, positive, negative) in [
            (1, 1, 0x8000_0000),
            (2, 1, 0x8000_0001),
            (3, 2, 0x8000_0001),
            (5, 3, 0x8000_0002),
            (0x007f_ffff, 0x0040_0000, 0x803f_ffff),
            (0x0080_0000, 0x0040_0000, 0x8040_0000),
            (0x0080_0001, 0x0040_0001, 0x8040_0000),
            (0x00ff_ffff, 0x0080_0000, 0x807f_ffff),
        ] {
            let negative = if family == "gelu" && negative == 0x8000_0000 {
                0
            } else {
                negative
            };
            let inputs = vec![f32::from_bits(input), f32::from_bits(input | 0x8000_0000)];
            let mut score = ChunkScore::default();
            score_outputs(
                family,
                &inputs,
                &[f32::from_bits(positive), f32::from_bits(negative)],
                &mut score,
            )
            .unwrap();
            assert_chunk(family, &score);
            assert_eq!(score.histogram.exact, 2, "{family} {input:08x}");
        }
        let mut score = ChunkScore::default();
        score_outputs(family, &vec![f32::from_bits(1)], &[0.0], &mut score).unwrap();
        assert_eq!(score.class_failures, 1, "{family}");
        assert_eq!(score.unresolved, 0, "{family}");
    }
}

#[test]
fn exhaustive_activation_strided_domain_probe() {
    let inputs: Vec<_> = (0..=u32::MAX).step_by(65_537).map(f32::from_bits).collect();
    let runtime = runtime();
    for family in ["sigmoid", "silu", "gelu", "relu", "leaky_relu", "clamp"] {
        let score = runtime
            .enter(|| score_unary_chunk(family, &inputs))
            .unwrap();
        assert_chunk(family, &score);
    }
}

#[test]
fn exhaustive_activation_gate_rejects_one_ulp_over_each_bound() {
    let input = vec![1.0f32];
    for family in ["sigmoid", "silu", "gelu", "relu", "leaky_relu", "clamp"] {
        let truth = if matches!(family, "relu" | "leaky_relu" | "clamp") {
            1.0
        } else {
            super::super::eval::evaluate_forward(
                family,
                std::slice::from_ref(&input),
                &[vec![1]],
                &[],
            )
            .unwrap()
            .values[0] as f32
        };
        let limit = unary_limit(family);
        let fault = f32::from_bits(truth.to_bits() + limit + 1);
        let mut score = ChunkScore::default();
        score_outputs(family, &input, &[fault], &mut score).unwrap();
        assert_eq!(score.unresolved, 0, "{family}");
        assert_eq!(score.class_failures, 0, "{family}");
        assert_eq!(score.histogram.total(), 1, "{family}");
        assert_eq!(score.max_ulp, limit + 1, "{family}");
    }
}

#[test]
fn exhaustive_activation_exact_parameters_and_zero_signs_are_checked() {
    let inputs = vec![-2.0, -0.0, 0.0, 2.0];
    for (family, expected) in [
        ("relu", vec![0.0, -0.0, 0.0, 2.0]),
        ("leaky_relu", vec![-0.02, -0.0, 0.0, 2.0]),
        ("clamp", vec![-1.0, -0.0, 0.0, 1.0]),
    ] {
        let mut score = ChunkScore::default();
        score_outputs(family, &inputs, &expected, &mut score).unwrap();
        assert_chunk(family, &score);
        assert_eq!(score.histogram.exact, inputs.len() as u64, "{family}");

        let mut wrong_zero = expected;
        wrong_zero[1] = 0.0;
        let mut score = ChunkScore::default();
        score_outputs(family, &inputs, &wrong_zero, &mut score).unwrap();
        assert_eq!(score.class_failures, 1, "{family}");
    }
    let mut score = ChunkScore::default();
    score_outputs("gelu", &vec![-0.0, -f32::MAX], &[0.0, 0.0], &mut score).unwrap();
    assert_chunk("gelu", &score);
    score_outputs("gelu", &vec![-0.0], &[-0.0], &mut score).unwrap();
    assert_eq!(score.class_failures, 1);
}
