use crate::kernel::DispatchMode;
use crate::ops::shared::simd::Isa;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn scalar_integer_powers_preserve_range_and_one_ulp_accuracy() {
    // Exact powers of two, plus nearest-f32 results of exact rational powers.
    let cases = [
        (4294967296.0f32, -4.0, 0x0020_0000u32),
        (-67108864.0, -5.0, 0x8008_0000),
        (65536.0, -8.0, 0x0020_0000),
        (256.0, -16.0, 0x0020_0000),
        (f32::from_bits(0x3f80_029f), 8.0, 0x3f80_14fa),
        (f32::from_bits(0x3f80_0144), 16.0, 0x3f80_1442),
    ];

    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_mode(DispatchMode::force(
                format!("pow_scalar_cpu_{suffix}"),
                "1.0.0",
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for (base, exponent, expected) in cases {
                let input = Tensor::from_slice(&[base; 19]).unwrap();
                let output = input.pow_scalar(exponent).unwrap().to_vec::<f32>().unwrap();
                for actual in output {
                    assert!(
                        actual.to_bits().abs_diff(expected) <= 1,
                        "{suffix}: {base}^{exponent}: {actual:?}, expected bits {expected:#x}"
                    );
                }
            }
        });
    }
}

/// Every integer in ±4..=±16, a non-multiple of the AVX2 width, and range extremes.
#[test]
fn scalar_integer_exponents_cover_shortcut_range_and_extremes() {
    let mut pairs = Vec::new();
    for exponent in -16i32..=16 {
        if exponent.abs() >= 4 {
            pairs.push((1.5f32, exponent));
            pairs.push((-1.5, exponent));
        }
    }

    let subnormal = f32::from_bits(0x0040_0000);
    let tiny = f32::from_bits(0x3580_0000);
    pairs.extend([
        (1024.0f32, 16),
        (-1024.0, 15),
        (tiny, 16),
        (f32::MIN_POSITIVE, 4),
        (f32::MIN_POSITIVE, -4),
        (subnormal, 8),
        (subnormal, -6),
    ]);

    assert_eq!(pairs.iter().filter(|pair| pair.0 == 1.5).count(), 26);

    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_mode(DispatchMode::force(
                format!("pow_scalar_cpu_{suffix}"),
                "1.0.0",
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for (base, exponent) in &pairs {
                score_scalar_power(suffix, *base, *exponent);
            }
        });
    }
}

#[test]
fn pow_bits_match_across_scalar_sse_and_avx2_including_tails() {
    if !Isa::Avx2.host_available() || !Isa::Sse.host_available() {
        return;
    }

    let edges = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        2.0,
        0.5,
        3.0,
        -2.0,
        1.5,
        0.75,
        10.0,
        0.1,
        64.0,
        96.5,
        -4.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];

    let mut bases = Vec::new();
    let mut exponents = Vec::new();
    for base in edges {
        for exponent in edges {
            bases.push(base);
            exponents.push(exponent);
        }
    }

    bases.extend_from_slice(&[2.0, 3.0, 1.0001]);
    exponents.extend_from_slice(&[2.5, 80.0, -40.0]);
    assert!(bases.len() > 16 && bases.len() % 8 != 0);

    let scalar = forced_pow(
        &bases,
        &exponents,
        ("pow_cpu_scalar", "serial-scalar-cleanup"),
    );

    for kernel in ["pow_cpu_sse", "pow_cpu_avx2"] {
        for schedule in ["serial-scalar-cleanup", "serial-masked-edge"] {
            if kernel.ends_with("sse") && schedule.ends_with("masked-edge") {
                continue;
            }

            let actual = forced_pow(&bases, &exponents, (kernel, schedule));
            assert_eq!(actual, scalar, "{kernel} {schedule}");
        }
    }

    let mut seeds = vec![1.0f32; bases.len()];
    seeds[0] = -1.0;
    seeds[4] = f32::INFINITY;
    seeds[bases.len() - 1] = f32::NAN;

    let scalar_grads = forced_tangents(
        (&bases, &exponents, &seeds),
        ("pow_tangents_cpu_scalar", "serial-scalar-cleanup"),
    );

    for kernel in ["pow_tangents_cpu_sse", "pow_tangents_cpu_avx2"] {
        for schedule in ["serial-scalar-cleanup", "serial-masked-edge"] {
            if kernel.ends_with("sse") && schedule.ends_with("masked-edge") {
                continue;
            }
            assert_eq!(
                forced_tangents((&bases, &exponents, &seeds), (kernel, schedule)),
                scalar_grads,
                "{kernel} {schedule}"
            );
        }
    }

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let base = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
        base.pow(&Tensor::scalar(-0.0f32).unwrap())
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(f32::NAN).unwrap()),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(base.grad().unwrap().to_vec::<f32>().unwrap(), [0.0]);
    });
}

fn forced_pow(bases: &[f32], exponents: &[f32], kernel: (&str, &str)) -> Vec<u32> {
    let runtime = Runtime::builder()
        .dispatch_trace_limit(1)
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel.0, "1.0.0"),
            (kernel.1, 1),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        Tensor::from_slice(bases)
            .unwrap()
            .pow(&Tensor::from_slice(exponents).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    })
}

#[test]
fn unit_rows_keep_bits_through_offsets_and_mixed_tails() {
    let bases = [
        f32::from_bits(0x7fa0_0123),
        -0.0,
        f32::from_bits(0xffc0_5678),
        1.0,
        1.0,
        -1.0,
        -1.0,
        f32::INFINITY,
    ];
    let exponents = [
        0.0,
        -0.0,
        0.0,
        f32::NAN,
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
    ];
    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }

        for (operation, version) in [("pow", "1.0.0"), ("pow_scalar", "1.0.0")] {
            let runtime = Runtime::builder()
                .cpu_features(crate::runtime::CpuFeatures::ALL)
                .dispatch_mode(DispatchMode::force(
                    format!("{operation}_cpu_{suffix}"),
                    version,
                ))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                for length in [
                    0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025,
                ] {
                    for (unit_base, mixed) in [(false, 0), (true, 0), (true, 1), (true, 2)] {
                        if operation == "pow_scalar" && !unit_base {
                            continue;
                        }

                        let mut left = vec![99.0];
                        let mut right = vec![99.0];
                        for index in 0..length {
                            left.push(if operation == "pow" && !unit_base {
                                bases[index % 8]
                            } else {
                                1.0
                            });
                            right.push(if unit_base && index % 8 == 2 {
                                f32::from_bits(0x7fa0_0123)
                            } else {
                                exponents[index % 8]
                            });
                        }

                        let mut expected = vec![1.0f32.to_bits(); length];
                        if mixed != 0 && length > 0 {
                            let offset = if mixed == 1 { 1 } else { length };
                            left[offset] = 4.0;
                            right[offset] = 2.5;
                            expected[offset - 1] = 32.0f32.to_bits();
                        }

                        let input = Tensor::from_slice(&left)
                            .unwrap()
                            .slice(0, crate::SliceRange::new(1, length + 1))
                            .unwrap();

                        let output = if operation == "pow" {
                            let exponent = Tensor::from_slice(&right)
                                .unwrap()
                                .slice(0, crate::SliceRange::new(1, length + 1))
                                .unwrap();
                            input.pow(&exponent).unwrap()
                        } else {
                            input.pow_scalar(2.5).unwrap()
                        };

                        let actual: Vec<_> = output
                            .to_vec::<f32>()
                            .unwrap()
                            .into_iter()
                            .map(f32::to_bits)
                            .collect();

                        assert_eq!(
                            actual, expected,
                            "{operation}/{suffix}/{length}/{unit_base}/{mixed}"
                        );
                    }
                }
            });
        }
    }
}

fn forced_tangents(values: (&[f32], &[f32], &[f32]), kernel: (&str, &str)) -> Vec<u32> {
    let (bases, exponents, seeds) = values;

    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel.0, "1.0.0"),
            (kernel.1, 1),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let base = Tensor::from_slice(bases)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let exponent = Tensor::from_slice(exponents)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        base.pow(&exponent)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(seeds).unwrap()),
                ..Default::default()
            })
            .unwrap();

        let mut bits = base
            .grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        bits.extend(
            exponent
                .grad()
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits()),
        );

        bits
    })
}

const POWER_LEN: usize = 17;

fn score_scalar_power(suffix: &str, base: f32, exponent: i32) {
    let output = Tensor::from_slice(&[base; POWER_LEN])
        .unwrap()
        .pow_scalar(exponent as f32)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(output.len(), POWER_LEN);
    assert_ne!(POWER_LEN % 8, 0);

    let expected = certified_f32(integer_power_f64(base, exponent)).unwrap_or_else(|| {
        panic!("{suffix}: {base}^{exponent} sits within 2^-48 of an f32 boundary")
    });

    for actual in output {
        let ulp = ulp_between(actual, expected);
        assert!(
            ulp <= 1,
            "{suffix}: {base}^{exponent}: got {actual:?} ({:#x}), expected {expected:?} ({:#x}), ulp {ulp}",
            actual.to_bits(),
            expected.to_bits()
        );
    }
}

/// At most eight f64 roundings for `|exponent| <= 16`. Relative error stays under `2^-48`.
fn integer_power_f64(base: f32, exponent: i32) -> f64 {
    let negative = exponent < 0;
    let mut exp = exponent.unsigned_abs();
    let mut result = 1.0f64;
    let mut factor = f64::from(base);

    while exp > 0 {
        if exp & 1 == 1 {
            result *= factor;
        }

        exp >>= 1;
        if exp > 0 {
            factor *= factor;
        }
    }

    if negative { result.recip() } else { result }
}

fn certified_f32(value: f64) -> Option<f32> {
    if !value.is_finite() {
        return value.is_infinite().then_some(if value.is_sign_positive() {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        });
    }

    let err = value.abs() / ((1u64 << 48) as f64);
    let overflow = (f64::from(f32::MAX) + f64::from_bits(1151u64 << 52)) * 0.5;

    if value - err >= overflow {
        return Some(f32::INFINITY);
    }
    if value + err <= -overflow {
        return Some(f32::NEG_INFINITY);
    }

    let zero_edge = f64::from(f32::from_bits(1)) * 0.5;
    if value.abs() + err < zero_edge {
        return Some(if value.is_sign_negative() { -0.0 } else { 0.0 });
    }

    let rounded = value as f32;
    if !rounded.is_finite() || rounded == 0.0 {
        return None;
    }
    let spacing = f32_spacing(rounded);
    let delta = (value - f64::from(rounded)).abs();

    if delta > spacing * 0.5 {
        return None;
    }

    (spacing * 0.5 - delta > err).then_some(rounded)
}

fn f32_spacing(value: f32) -> f64 {
    let bits = value.abs().to_bits();

    if bits >= 0x7f7f_ffff {
        return f64::from(f32::MAX) - f64::from(f32::from_bits(0x7f7f_fffe));
    }

    f64::from(f32::from_bits(bits + 1)) - f64::from(value.abs())
}

fn ulp_between(actual: f32, expected: f32) -> u32 {
    if actual.is_nan() || expected.is_nan() {
        return if actual.is_nan() && expected.is_nan() {
            0
        } else {
            u32::MAX
        };
    }

    if float_tag(actual) != float_tag(expected) {
        return u32::MAX;
    }

    if actual.is_infinite() || actual == 0.0 {
        return 0;
    }

    sign_magnitude(actual.to_bits()).abs_diff(sign_magnitude(expected.to_bits()))
}

fn float_tag(value: f32) -> u8 {
    if value == 0.0 {
        1 + u8::from(value.is_sign_negative())
    } else if value.is_infinite() {
        3 + u8::from(value.is_sign_negative())
    } else {
        5 + u8::from(value.is_sign_negative())
    }
}

fn sign_magnitude(bits: u32) -> i32 {
    let signed = bits as i32;
    if signed < 0 {
        i32::MIN - signed
    } else {
        signed
    }
}
