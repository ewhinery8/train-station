use crate::ops::normal::fill::fill as normal_fill;
use crate::ops::uniform::fill::fill as uniform_fill;
use crate::ops::uniform::kernels::lanes::{Lane, Partition};
use crate::ops::uniform::kernels::typed::SamplingAttributes;
use crate::{
    C64, C64_DTYPE, C128, C128_DTYPE, Distribution, ErrorKind, GeneratorState, Tensor,
    TensorOptions,
};

#[test]
fn complex_sampler_lanes_partitions_and_counter_replay_preserve_component_bits() {
    for dtype in [&C64_DTYPE, &C128_DTYPE] {
        for uniform in [true, false] {
            let attributes = SamplingAttributes::new(
                &[257],
                GeneratorState {
                    seed: 23,
                    counter: 7,
                },
                (
                    Distribution {
                        loc: -3.5,
                        scale: 7.25,
                    },
                    uniform,
                    dtype,
                ),
            )
            .unwrap();

            let fill = if uniform { uniform_fill } else { normal_fill };
            let mut baseline = vec![0u128; 257];

            // SAFETY: this aligned buffer covers 257 exclusive C64/C128 slots.
            unsafe {
                fill(
                    &attributes,
                    Partition::new(baseline.as_mut_ptr().cast(), (0, 257)),
                    Lane::Scalar,
                )
            };

            for lane in Lane::supported() {
                let mut split = vec![0u128; 257];
                for range in [(0, 1), (1, 3), (3, 17), (17, 256), (256, 257)] {
                    // SAFETY: ranges are disjoint, in bounds, with the matching output dtype.
                    unsafe {
                        fill(
                            &attributes,
                            Partition::new(split.as_mut_ptr().cast(), range),
                            lane,
                        )
                    };
                }

                assert_eq!(baseline, split, "{}/{uniform}", dtype.name());
            }

            let tail = SamplingAttributes::new(
                &[240],
                attributes.random.generator.advance(17).unwrap(),
                (attributes.random.distribution, uniform, dtype),
            )
            .unwrap();
            let mut replay = vec![0u128; 240];

            // SAFETY: aligned exclusive buffer contains every replayed output slot.
            unsafe {
                fill(
                    &tail,
                    Partition::new(replay.as_mut_ptr().cast(), (0, 240)),
                    Lane::Scalar,
                )
            };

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

#[test]
fn complex_sampler_zero_scale_and_counter_boundaries_are_checked_before_publication() {
    for dtype in [&C64_DTYPE, &C128_DTYPE] {
        for normal in [false, true] {
            let construct = if normal {
                Tensor::normal_with
            } else {
                Tensor::uniform_with
            };

            let distribution = Distribution {
                loc: -0.0,
                scale: 0.0,
            };

            for count in [0, 1, 17] {
                let value = construct(
                    &[count],
                    GeneratorState {
                        seed: 23,
                        counter: 7,
                    },
                    distribution,
                    TensorOptions::new(dtype),
                )
                .unwrap();

                assert_eq!(value.dtype(), dtype);
                assert!(!value.tracks_grad());

                let components: Vec<f64> = if dtype == &C64_DTYPE {
                    value
                        .to_vec::<C64>()
                        .unwrap()
                        .into_iter()
                        .flat_map(|value| [f64::from(value.re), f64::from(value.im)])
                        .collect()
                } else {
                    value
                        .to_vec::<C128>()
                        .unwrap()
                        .into_iter()
                        .flat_map(|value| [value.re, value.im])
                        .collect()
                };

                for component in components {
                    assert_eq!(component.to_bits(), (-0.0f64).to_bits());
                }
            }

            let exhausted = construct(
                &[1],
                GeneratorState {
                    seed: 23,
                    counter: u64::MAX,
                },
                distribution,
                TensorOptions::new(dtype),
            );

            assert_eq!(exhausted.err().unwrap().kind(), ErrorKind::Shape);
        }
    }
}
