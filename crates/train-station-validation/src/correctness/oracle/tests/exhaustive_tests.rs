//! Exhaustive oracle tests: chunk samples by default, full \(2^{32}\) runs on request.
//!
//! Full-domain evidence: `cargo test -p train-station-validation --release --lib
//! exhaustive_<op>_tensor_path_full_domain -- --ignored --nocapture`. Set `TS_EXHAUSTIVE_DIR`
//! to write `exhaustive_<op>.json`; `TS_EXHAUSTIVE_OUT` names the square file directly.

use train_station::{BuiltinCpuProvider, Runtime};

use super::super::exhaustive::{ChunkScore, exhaustive_square, score_square_chunk};
use super::super::exhaustive_isa::{ForcedIsa, exhaustive_forced, kernel_name, run_inplace};
use super::super::exhaustive_unary::{
    run_candidate, score_outputs, score_unary_chunk, unary_limit,
};
use super::super::types::ExhaustiveReport;

fn runtime() -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn workers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn write_summary(report: &ExhaustiveReport) {
    let path = summary_path(report);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).expect("summary dir");
    }
    let payload = super::super::exhaustive_json(report).expect("json");
    let mut body = Vec::new();
    crate::report::write_json(&payload, &mut body).expect("encode");
    let preimage = path.with_extension("body.json");
    std::fs::write(&preimage, &body).expect("write body");
    let digest = crate::worker::file_sha256(&preimage).expect("sha256");
    let _ = std::fs::remove_file(&preimage);
    let mut stamped = report.clone();
    stamped.artifact_sha256 = digest;
    let payload = super::super::exhaustive_json(&stamped).expect("json");
    let mut bytes = Vec::new();
    crate::report::write_json(&payload, &mut bytes).expect("encode");
    std::fs::write(&path, &bytes).expect("write summary");
}

fn summary_path(report: &ExhaustiveReport) -> std::path::PathBuf {
    if report.operation() == "square"
        && let Some(file) = std::env::var_os("TS_EXHAUSTIVE_OUT")
    {
        return std::path::PathBuf::from(file);
    }
    let dir = std::env::var_os("TS_EXHAUSTIVE_DIR").map_or_else(
        || std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/exhaustive"),
        std::path::PathBuf::from,
    );
    let name = if report.isa.is_empty() {
        format!("exhaustive_{}.json", report.operation())
    } else {
        format!("exhaustive_{}_{}.json", report.operation(), report.isa)
    };
    dir.join(name)
}

/// Prints the evidence line recorded from `--nocapture` runs.
#[allow(clippy::print_stdout)]
fn assert_full_domain(report: &ExhaustiveReport, limit: u32) {
    println!(
        "{} isa={} kernel={} complete={} max_ulp={} hist={:?}",
        report.operation(),
        report.isa,
        report.kernel,
        report.complete(),
        report.max_ulp(),
        report.ulp_histogram()
    );
    write_summary(report);
    assert!(report.complete(), "{report:?}");
    assert_eq!(report.tested_count(), 1u64 << 32);
    assert_eq!(
        report.unresolved_oracle, 0,
        "{:?}",
        report.unresolved_inputs
    );
    assert_eq!(report.class_failures, 0, "{report:?}");
    assert_eq!(
        report.bitwise_mismatch_count, 0,
        "{:?}",
        report.bitwise_examples
    );
    assert_eq!(report.inplace_mismatch_count, 0, "{report:?}");
    assert!(report.max_ulp() <= limit, "{report:?}");
}

fn assert_chunk(family: &str, score: &ChunkScore) {
    assert_eq!(score.unresolved, 0, "{family} {score:?}");
    assert_eq!(score.class_failures, 0, "{family} {score:?}");
    assert!(score.max_ulp <= unary_limit(family), "{family} {score:?}");
}

#[test]
fn forced_abs_kernels_name_their_isa() {
    use train_station::{BuiltinCpuProvider, DispatchMode, Runtime, Tensor};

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
    use train_station::DispatchMode;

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

#[test]
#[ignore = "full-domain Tensor::square exhaustive; explicit evidence run"]
fn exhaustive_square_tensor_path_full_domain() {
    let report = exhaustive_square(workers()).expect("exhaustive square");
    assert_full_domain(&report, 0);
    assert_eq!(report.shard_count, 4096);
    assert_eq!(
        report.contract_identity,
        "square@f32/exhaustive-tensor-square-v2"
    );
}

macro_rules! exhaustive_unary_tests {
    ($($test:ident => $family:literal),+ $(,)?) => {$(
        #[test]
        #[ignore = "full-domain unary exhaustive; explicit evidence run"]
        fn $test() {
            let reports = exhaustive_forced($family, workers()).expect($family);
            for report in &reports {
                write_summary(report);
            }
            for report in &reports {
                assert_full_domain(report, unary_limit($family));
            }
        }
    )+};
}

exhaustive_unary_tests! {
    exhaustive_abs_tensor_path_full_domain => "abs",
    exhaustive_neg_tensor_path_full_domain => "neg",
    exhaustive_sign_tensor_path_full_domain => "sign",
    exhaustive_sqrt_tensor_path_full_domain => "sqrt",
    exhaustive_reciprocal_tensor_path_full_domain => "reciprocal",
    exhaustive_rsqrt_tensor_path_full_domain => "rsqrt",
    exhaustive_exp_tensor_path_full_domain => "exp",
    exhaustive_exp2_tensor_path_full_domain => "exp2",
    exhaustive_expm1_tensor_path_full_domain => "expm1",
    exhaustive_log_tensor_path_full_domain => "log",
    exhaustive_log2_tensor_path_full_domain => "log2",
    exhaustive_log10_tensor_path_full_domain => "log10",
    exhaustive_log1p_tensor_path_full_domain => "log1p",
    exhaustive_sin_tensor_path_full_domain => "sin",
    exhaustive_cos_tensor_path_full_domain => "cos",
    exhaustive_tan_tensor_path_full_domain => "tan",
    exhaustive_asin_tensor_path_full_domain => "asin",
    exhaustive_acos_tensor_path_full_domain => "acos",
    exhaustive_atan_tensor_path_full_domain => "atan",
    exhaustive_sinh_tensor_path_full_domain => "sinh",
    exhaustive_cosh_tensor_path_full_domain => "cosh",
    exhaustive_tanh_tensor_path_full_domain => "tanh",
    exhaustive_asinh_tensor_path_full_domain => "asinh",
    exhaustive_acosh_tensor_path_full_domain => "acosh",
    exhaustive_atanh_tensor_path_full_domain => "atanh",
    exhaustive_erf_tensor_path_full_domain => "erf",
    exhaustive_erfc_tensor_path_full_domain => "erfc",
    exhaustive_sigmoid_tensor_path_full_domain => "sigmoid",
    exhaustive_silu_tensor_path_full_domain => "silu",
    exhaustive_gelu_tensor_path_full_domain => "gelu",
    exhaustive_relu_tensor_path_full_domain => "relu",
    exhaustive_leaky_relu_tensor_path_full_domain => "leaky_relu",
    exhaustive_clamp_tensor_path_full_domain => "clamp",
}
