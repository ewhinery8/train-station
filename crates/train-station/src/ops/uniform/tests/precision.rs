use crate::ops::normal::fill::fill as normal_fill;
use crate::ops::uniform::fill::fill as uniform_fill;
use crate::ops::uniform::kernels::lanes::{Lane, Partition};
use crate::ops::uniform::kernels::typed::SamplingAttributes;
use crate::{
    BF16_DTYPE, C64_DTYPE, C128_DTYPE, Distribution, F16_DTYPE, F32_DTYPE, F64_DTYPE,
    GeneratorState, Tensor, TensorOptions,
};

#[test]
fn f64_samplers_apply_parameters_without_f32_rounding() {
    let key = GeneratorState {
        seed: 23,
        counter: 7,
    };
    let distribution = Distribution {
        loc: 1.0 + 2.0f64.powi(-30),
        scale: 1.0 + 2.0f64.powi(-29),
    };

    for construct in [Tensor::uniform_with, Tensor::normal_with] {
        let standard = construct(
            &[17],
            key,
            Distribution {
                loc: 0.0,
                scale: 1.0,
            },
            TensorOptions::new(&F64_DTYPE),
        )
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
        let actual = construct(&[17], key, distribution, TensorOptions::new(&F64_DTYPE))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        let mut detects_rounding = false;
        for (actual, standard) in actual.into_iter().zip(standard) {
            let expected = distribution.loc + distribution.scale * standard;
            let rounded = f64::from(distribution.loc as f32)
                + f64::from(distribution.scale as f32) * standard;
            assert_eq!(actual.to_bits(), expected.to_bits());
            detects_rounding |= actual.to_bits() != rounded.to_bits();
        }

        assert!(detects_rounding);

        for location in [distribution.loc, -0.0] {
            let values = construct(
                &[17],
                key,
                Distribution {
                    loc: location,
                    scale: 0.0,
                },
                TensorOptions::new(&F64_DTYPE),
            )
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
            assert!(
                values
                    .iter()
                    .all(|value| value.to_bits() == location.to_bits())
            );
        }
    }
}

#[test]
fn f64_distribution_bits_separate_keys_and_hash_identity_for_every_output_dtype() {
    let original = Distribution {
        loc: 1.0,
        scale: 2.0,
    };
    let changes = [
        Distribution {
            loc: 1.0f64.next_up(),
            ..original
        },
        Distribution {
            scale: 2.0f64.next_up(),
            ..original
        },
    ];

    let identities: std::collections::HashSet<_> =
        [original, changes[0], changes[1]].into_iter().collect();
    assert_eq!(identities.len(), 3);

    for dtype in [
        &F32_DTYPE,
        &F64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ] {
        let key = |distribution| {
            SamplingAttributes::new(
                &[17],
                GeneratorState {
                    seed: 23,
                    counter: 7,
                },
                (distribution, true, dtype),
            )
            .unwrap()
            .key()
        };

        for changed in changes {
            assert_ne!(key(original), key(changed), "{}", dtype.name());
        }
    }
}

#[test]
fn f64_sampler_range_is_not_limited_by_f32_parameters() {
    let key = GeneratorState {
        seed: 23,
        counter: 7,
    };
    let location = 2.0f64.powi(200);

    for construct in [Tensor::uniform_with, Tensor::normal_with] {
        let tensor = construct(
            &[17],
            key,
            Distribution {
                loc: location,
                scale: 0.0,
            },
            TensorOptions::new(&F64_DTYPE),
        )
        .unwrap();

        assert!(
            tensor
                .to_vec::<f64>()
                .unwrap()
                .iter()
                .all(|&value| value == location)
        );
    }

    for dtype in [&F32_DTYPE, &C64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        assert!(
            Tensor::uniform_with(
                &[0],
                key,
                Distribution {
                    loc: location,
                    scale: 0.0
                },
                TensorOptions::new(dtype),
            )
            .is_err()
        );
    }

    assert!(
        Tensor::uniform_with(
            &[0],
            key,
            Distribution {
                loc: f64::MAX,
                scale: f64::MAX
            },
            TensorOptions::new(&F64_DTYPE),
        )
        .is_err()
    );
}

#[test]
fn f64_parameters_replay_across_lanes_partitions_and_counters_for_every_sampler_dtype() {
    let key = GeneratorState {
        seed: 23,
        counter: 7,
    };
    let distribution = Distribution {
        loc: 1.0 + 2.0f64.powi(-30),
        scale: 1.0 + 2.0f64.powi(-29),
    };

    for dtype in [
        &F32_DTYPE,
        &F64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ] {
        for uniform in [true, false] {
            let fill = if uniform { uniform_fill } else { normal_fill };
            let attributes =
                SamplingAttributes::new(&[257], key, (distribution, uniform, dtype)).unwrap();
            let tail = SamplingAttributes::new(
                &[240],
                key.advance(17).unwrap(),
                (distribution, uniform, dtype),
            )
            .unwrap();

            let mut baseline = vec![0u128; 257];
            // SAFETY: aligned exclusive storage covers every element of the admitted dtype.
            unsafe {
                fill(
                    &attributes,
                    Partition::new(baseline.as_mut_ptr().cast(), (0, 257)),
                    Lane::Scalar,
                );
            }

            for lane in Lane::supported() {
                let mut partitioned = vec![0u128; 257];
                let mut replay = vec![0u128; 240];
                // SAFETY: each buffer is aligned, exclusive and covers its disjoint ranges.
                unsafe {
                    for range in [(0, 1), (1, 17), (17, 256), (256, 257)] {
                        fill(
                            &attributes,
                            Partition::new(partitioned.as_mut_ptr().cast(), range),
                            lane,
                        );
                    }
                    fill(
                        &tail,
                        Partition::new(replay.as_mut_ptr().cast(), (0, 240)),
                        lane,
                    );
                }

                assert_eq!(baseline, partitioned, "{} {uniform} {lane:?}", dtype.name());

                let bytes = |words: &[u128]| {
                    words
                        .iter()
                        .flat_map(|word| word.to_ne_bytes())
                        .collect::<Vec<_>>()
                };
                let width = dtype.element_stride();
                assert_eq!(
                    &bytes(&baseline)[17 * width..257 * width],
                    &bytes(&replay)[..240 * width]
                );
            }
        }
    }
}
