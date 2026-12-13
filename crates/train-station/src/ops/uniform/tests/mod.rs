pub(super) mod complex_tests;
pub(super) mod precision;

use crate::kernel::DispatchMode;
use crate::ops::{
    shared::construction::Construct,
    shared::random::word,
    uniform::Uniform,
    uniform::fill::fill,
    uniform::kernels::lanes::{Lane, Partition},
    uniform::kernels::typed::SamplingAttributes,
};
use crate::runtime::CpuFeatures;
use crate::{
    BF16_DTYPE, Bf16, BuiltinCpuProvider, Distribution, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE,
    GeneratorState, Runtime, Tensor,
};

#[test]
fn typed_keys_separate_output_storage_and_use_the_shared_f32_key() {
    let generator = GeneratorState {
        seed: 23,
        counter: 7,
    };
    let distribution = Distribution {
        loc: -0.0,
        scale: 1.0,
    };

    let shared =
        crate::ops::shared::random::RandomAttributes::new(&[17], generator, (distribution, true))
            .unwrap();

    let keys: Vec<_> = [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE]
        .into_iter()
        .map(|dtype| {
            SamplingAttributes::new(&[17], generator, (distribution, true, dtype))
                .unwrap()
                .key()
        })
        .collect();

    assert_eq!(keys[0], shared.key());
    for first in 0..keys.len() {
        for second in first + 1..keys.len() {
            assert_ne!(keys[first], keys[second]);
        }
    }

    assert_eq!(
        crate::Tensor::uniform_with(
            &[0],
            generator,
            distribution,
            crate::TensorOptions::new(&crate::I64_DTYPE)
        )
        .expect_err("invalid uniform parameters")
        .kind(),
        crate::ErrorKind::Dtype
    );
}

#[test]
fn typed_streams_replay_at_partition_and_counter_boundaries() {
    for dtype in [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE, &F32_DTYPE] {
        let key = GeneratorState {
            seed: 23,
            counter: 7,
        };
        let attributes = SamplingAttributes::new(
            &[257],
            key,
            (
                Distribution {
                    loc: 0.0,
                    scale: 1.0,
                },
                true,
                dtype,
            ),
        )
        .unwrap();

        let width = dtype.element_stride();
        let mut whole = vec![0u64; 257];
        let mut split = vec![0u64; 257];
        // SAFETY: aligned exclusive buffers have capacity for every admitted dtype.
        unsafe {
            Uniform::write(&attributes, whole.as_mut_ptr().cast(), (0, 257)).unwrap();
            for range in [(0, 1), (1, 17), (17, 256), (256, 257)] {
                Uniform::write(&attributes, split.as_mut_ptr().cast(), range).unwrap();
            }
        }

        assert_eq!(whole, split);

        let tail = SamplingAttributes::new(
            &[240],
            key.advance(17).unwrap(),
            (attributes.random.distribution, true, dtype),
        )
        .unwrap();
        let mut replay = vec![0u64; 257];
        // SAFETY: aligned exclusive buffer covers the replay partition.
        unsafe {
            Uniform::write(&tail, replay.as_mut_ptr().cast(), (0, 240)).unwrap();
        }

        let bytes = |buffer: &[u64]| {
            buffer
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect::<Vec<_>>()
        };

        assert_eq!(
            &bytes(&whole)[17 * width..257 * width],
            &bytes(&replay)[..240 * width]
        );

        if dtype == &F64_DTYPE {
            let expected = (word(key, 0, 0) >> 11) as f64 / 9_007_199_254_740_992.0;
            assert_eq!(whole[0], expected.to_bits());
            assert_ne!(expected, f64::from(expected as f32));
        }
    }
}

#[test]
fn half_rounding_never_publishes_the_excluded_upper_endpoint() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let attributes = SamplingAttributes::new(
            &[65_537],
            GeneratorState {
                seed: 11,
                counter: 3,
            },
            (
                Distribution {
                    loc: 0.0,
                    scale: 1.0,
                },
                true,
                dtype,
            ),
        )
        .unwrap();

        let mut output = vec![0u16; 65_537];
        // SAFETY: both half encodings are aligned two-byte elements in this exclusive buffer.
        unsafe {
            Uniform::write(&attributes, output.as_mut_ptr().cast(), (0, 65_537)).unwrap();
        }

        assert!(output.into_iter().all(|bits| {
            let value = if dtype == &F16_DTYPE {
                F16::from_bits(bits).to_f32()
            } else {
                Bf16::from_bits(bits).to_f32()
            };
            (0.0..1.0).contains(&value)
        }));
    }
}

#[test]
fn f64_uniform_validates_bounds_in_the_output_dtype() {
    let distribution = Distribution {
        loc: f64::from(f32::MAX),
        scale: f64::from(f32::MAX),
    };
    let generator = GeneratorState {
        seed: 23,
        counter: 7,
    };

    assert!(SamplingAttributes::new(&[17], generator, (distribution, true, &F32_DTYPE)).is_err());

    let attributes =
        SamplingAttributes::new(&[17], generator, (distribution, true, &F64_DTYPE)).unwrap();
    let mut output = [0.0f64; 17];
    // SAFETY: aligned exclusive buffer has exactly the admitted F64 element count.
    unsafe {
        Uniform::write(&attributes, output.as_mut_ptr().cast(), (0, 17)).unwrap();
    }

    assert!(output.iter().all(|&value| value.is_finite()
        && value >= f64::from(f32::MAX)
        && value < 2.0 * f64::from(f32::MAX)));
}

#[test]
fn half_uniform_repairs_fractional_and_collapsed_storage_intervals() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        for distribution in [
            Distribution {
                loc: 0.0,
                scale: 0.1,
            },
            Distribution {
                loc: 1.0008,
                scale: 1e-7,
            },
        ] {
            let attributes = SamplingAttributes::new(
                &[65_537],
                GeneratorState {
                    seed: 11,
                    counter: 3,
                },
                (distribution, true, dtype),
            )
            .unwrap();
            let mut output = vec![0u16; 65_537];
            let round = |value: f64| {
                if dtype == &F16_DTYPE {
                    F16::from_f64(value).to_f32()
                } else {
                    Bf16::from_f64(value).to_f32()
                }
            };
            let lower = round(distribution.loc);
            let upper = round(distribution.loc + distribution.scale);

            // SAFETY: aligned exclusive half storage covers the complete admitted output.
            unsafe {
                Uniform::write(&attributes, output.as_mut_ptr().cast(), (0, 65_537)).unwrap();
            }

            assert!(output.into_iter().all(|bits| {
                let value = if dtype == &F16_DTYPE {
                    F16::from_bits(bits).to_f32()
                } else {
                    Bf16::from_bits(bits).to_f32()
                };
                value >= lower && (value < upper || (lower == upper && value == lower))
            }));
        }
    }
}

/// Bits written to a zeroed 257-slot buffer by `lane` over `range`.
fn lane_bits(attributes: &SamplingAttributes, range: (usize, usize), lane: Lane) -> Vec<u64> {
    let mut buffer = vec![0u64; 257];
    // SAFETY: the aligned buffer covers every admitted dtype for 257 elements and the lane was
    // reported supported by this host.
    unsafe {
        fill(
            attributes,
            Partition::new(buffer.as_mut_ptr().cast::<u8>(), range),
            lane,
        );
    }

    buffer
}

#[test]
fn lane_streams_equal_the_scalar_stream_at_every_offset_tail_and_counter() {
    let distributions = [
        Distribution {
            loc: 0.0,
            scale: 1.0,
        },
        Distribution {
            loc: -3.5,
            scale: 7.25,
        },
        Distribution {
            loc: 1.0008,
            scale: 1e-7,
        },
        Distribution {
            loc: 16_777_216.0,
            scale: 1.0,
        },
        Distribution {
            loc: -0.0,
            scale: 0.0,
        },
    ];
    let ranges = [
        (0, 257),
        (0, 3),
        (0, 4),
        (5, 6),
        (3, 250),
        (250, 257),
        (17, 17),
    ];
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for distribution in distributions {
            for counter in [0, 7, u64::MAX - 300] {
                // Bounds outside a half dtype are rejected at construction.
                let Ok(attributes) = SamplingAttributes::new(
                    &[257],
                    GeneratorState { seed: 23, counter },
                    (distribution, true, dtype),
                ) else {
                    continue;
                };

                for range in ranges {
                    let expected = lane_bits(&attributes, range, Lane::Scalar);
                    for lane in Lane::supported() {
                        assert_eq!(
                            lane_bits(&attributes, range, lane),
                            expected,
                            "{lane:?} {} {distribution:?} {counter} {range:?}",
                            dtype.name()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn lane_words_equal_the_stream_words() {
    for lane in Lane::supported() {
        let attributes = SamplingAttributes::new(
            &[257],
            GeneratorState {
                seed: 99,
                counter: 5,
            },
            (
                Distribution {
                    loc: 0.0,
                    scale: 1.0,
                },
                true,
                &F64_DTYPE,
            ),
        )
        .unwrap();

        let bits = lane_bits(&attributes, (0, 257), lane);

        for (index, &value) in bits.iter().enumerate().take(257) {
            let unit = (word(attributes.random.generator, index, 0) >> 11) as f64
                / 9_007_199_254_740_992.0;
            assert_eq!(value, unit.to_bits(), "{lane:?} sample {index}");
        }
    }
}

#[test]
fn admitted_isa_selects_the_matching_sample_lane() {
    use crate::kernel::IsaLane;

    assert_eq!(Lane::from_isa(IsaLane::Scalar), Lane::Scalar);
    assert_eq!(Lane::from_isa(IsaLane::Sse), Lane::Scalar);
    assert_eq!(Lane::from_isa(IsaLane::Avx512), Lane::Scalar);

    let avx2 = Lane::from_isa(IsaLane::Avx2);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        assert_eq!(avx2, Lane::Avx2);
    } else {
        assert_eq!(avx2, Lane::Scalar);
    }
    #[cfg(not(target_arch = "x86_64"))]
    assert_eq!(avx2, Lane::Scalar);
}

#[test]
fn admitted_schedules_match_the_scalar_stream() {
    let host = CpuFeatures::detect();
    let mut names = vec!["uniform_cpu"];
    if host.avx2() && host.fma() {
        names.push("uniform_cpu_avx2");
    }

    let key = GeneratorState {
        seed: 23,
        counter: 7,
    };
    let distribution = Distribution {
        loc: -3.5,
        scale: 7.25,
    };

    let scalar = forced_uniform("uniform_cpu");
    let expected = scalar.enter(|| {
        Tensor::uniform(&[7], key, distribution)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    });

    for name in names {
        let runtime = forced_uniform(name);
        let values = runtime.enter(|| {
            Tensor::uniform(&[7], key, distribution)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        });

        assert_eq!(values, expected, "{name}");
        assert_eq!(runtime.selected_paths().last().unwrap().name, name);
    }
}

fn forced_uniform(name: &str) -> Runtime {
    Runtime::builder()
        .dispatch_trace_limit(4)
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(DispatchMode::force(name, "splitmix-substreams-v1"))
        .build()
        .unwrap()
}

#[test]
fn sampler_catalog_exposes_only_scalar_and_avx2_identities() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for (operation, scalar, avx2) in [
        ("uniform", "uniform_cpu", "uniform_cpu_avx2"),
        ("normal", "normal_cpu", "normal_cpu_avx2"),
        ("randint", "randint_cpu", "randint_cpu_avx2"),
    ] {
        let identities: Vec<_> = runtime
            .catalog()
            .kernels()
            .iter()
            .filter(|kernel| kernel.operation().name == operation)
            .map(|kernel| kernel.identity())
            .collect();

        assert_eq!(identities.len(), 2, "{operation}: {identities:?}");

        for name in [scalar, avx2] {
            assert!(identities.contains(&crate::kernel::KernelIdentity {
                name,
                version: "splitmix-substreams-v1",
            }));
        }
    }
}
