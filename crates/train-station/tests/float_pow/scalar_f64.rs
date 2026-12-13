//! Exact F64 scalar-root bits across the public forced execution paths.

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuFeatures;
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn f64_scalar_square_root_special_bits_match_every_configuration() {
    let bases = [
        0.0f64,
        -0.0,
        f64::from_bits(1),
        -2.0,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1.0,
        f64::from_bits(0x5ff0_0000_0000_0000),
        f64::from_bits(0xfff8_0000_0000_0123),
        f64::from_bits(0x7ff0_0000_0000_0123),
        f64::from_bits(0xfff0_0000_0000_0123),
    ];
    let expected = [
        0,
        0x8000_0000_0000_0000,
        0x1e60_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x5fef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x4ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x7ff8_0000_0000_0000,
    ];

    let features = CpuFeatures::detect();
    let mut results = Vec::new();

    for (available, suffix) in [
        (true, "scalar"),
        (features.sse2(), "sse"),
        (features.avx2() && features.fma(), "avx2"),
        (features.avx512f(), "avx512"),
    ] {
        if !available {
            continue;
        }

        for configuration in [
            None,
            Some("serial-scalar-cleanup"),
            Some("serial-masked-edge"),
        ] {
            if configuration == Some("serial-masked-edge") && matches!(suffix, "scalar" | "sse") {
                continue;
            }

            let kernel = format!("pow_scalar_float_cpu_{suffix}");
            let mode = if let Some(configuration) = configuration {
                DispatchMode::force_schedule((&kernel, "1.0.0"), (configuration, 1))
            } else {
                DispatchMode::force(&kernel, "1.0.0")
            };

            let runtime = Runtime::builder()
                .cpu_features(CpuFeatures::ALL)
                .dispatch_trace_limit(1)
                .dispatch_mode(mode)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                Tensor::from_slice(&bases)
                    .unwrap()
                    .pow_scalar(0.5f64)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap()
                    .into_iter()
                    .map(f64::to_bits)
                    .collect::<Vec<_>>()
            });

            let paths = runtime.selected_paths();
            assert_eq!(paths.len(), 1);
            assert_eq!(paths[0].name, kernel);
            assert_eq!(paths[0].version, "1.0.0");
            assert_eq!(paths[0].workers(), 1);
            if let Some(configuration) = configuration {
                assert_eq!(paths[0].configuration().name(), configuration);
            }

            results.push((kernel, configuration, actual));
        }
    }

    assert!(
        results.iter().all(|(_, _, actual)| actual == &expected),
        "configuration result bits: {results:#x?}"
    );
}
