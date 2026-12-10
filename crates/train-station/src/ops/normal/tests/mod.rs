use crate::ops::normal::Normal;
use crate::ops::normal::fill::fill;
use crate::ops::shared::construction::Construct;
use crate::ops::uniform::kernels::lanes::{Lane, Partition};
use crate::ops::uniform::kernels::typed::SamplingAttributes;
use crate::{
    BF16_DTYPE, BuiltinCpuProvider, CpuFeatures, DispatchMode, Distribution, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, GeneratorState, Runtime, Tensor,
};

#[test]
fn typed_normal_is_partition_invariant_and_preserves_zero_scale() {
    for dtype in [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE, &F32_DTYPE] {
        for scale in [0.0, 1.0] {
            let attributes = SamplingAttributes::new(
                &[257],
                GeneratorState {
                    seed: 23,
                    counter: 7,
                },
                (Distribution { loc: -0.0, scale }, false, dtype),
            )
            .unwrap();
            let mut whole = vec![0u64; 257];
            let mut split = vec![0u64; 257];

            // SAFETY: exclusive aligned buffers cover every admitted storage dtype.
            unsafe {
                Normal::write(&attributes, whole.as_mut_ptr().cast(), (0, 257)).unwrap();
                Normal::write(&attributes, split.as_mut_ptr().cast(), (0, 17)).unwrap();
                Normal::write(&attributes, split.as_mut_ptr().cast(), (17, 257)).unwrap();
            }

            assert_eq!(whole, split);
            if scale == 0.0 {
                let bytes: Vec<_> = whole.into_iter().flat_map(u64::to_ne_bytes).collect();

                for lane in
                    bytes[..257 * dtype.element_stride()].chunks_exact(dtype.element_stride())
                {
                    assert_eq!(lane[lane.len() - 1], 0x80);
                    assert!(lane[..lane.len() - 1].iter().all(|&byte| byte == 0));
                }
            }
        }
    }
}

/// Bits written to a zeroed 1031-slot buffer by `lane` over `range`.
fn lane_bits(attributes: &SamplingAttributes, range: (usize, usize), lane: Lane) -> Vec<u64> {
    let mut buffer = vec![0u64; 1031];
    // SAFETY: the aligned buffer covers every admitted dtype for 1031 elements and the lane was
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
fn lane_streams_equal_the_scalar_stream_at_every_offset_tail_and_batch_edge() {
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
            loc: 1.0e4,
            scale: 3.0e38,
        },
        Distribution {
            loc: -0.0,
            scale: 0.0,
        },
    ];

    // Batches hold 32 samples: cover one short, exact, over-by-one and partial-block tails.
    let ranges = [
        (0, 1031),
        (0, 1),
        (0, 3),
        (0, 4),
        (0, 5),
        (0, 31),
        (0, 32),
        (0, 33),
        (7, 71),
        (1000, 1031),
        (13, 13),
    ];

    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for distribution in distributions {
            for counter in [0, 7, u64::MAX - 1100] {
                let attributes = SamplingAttributes::new(
                    &[1031],
                    GeneratorState { seed: 23, counter },
                    (distribution, false, dtype),
                )
                .unwrap();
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
fn admitted_schedules_match_the_scalar_stream() {
    let host = CpuFeatures::detect();
    let mut names = vec!["normal_cpu"];

    if host.avx2() && host.fma() {
        names.push("normal_cpu_avx2");
    }

    let key = GeneratorState {
        seed: 11,
        counter: 3,
    };
    let distribution = Distribution {
        loc: 0.5,
        scale: 1.25,
    };

    let scalar = forced_normal("normal_cpu");
    let expected = scalar.enter(|| {
        Tensor::normal(&[33], key, distribution)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    });

    for name in names {
        let runtime = forced_normal(name);
        let values = runtime.enter(|| {
            Tensor::normal(&[33], key, distribution)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        });

        assert_eq!(values, expected, "{name}");
        assert_eq!(runtime.selected_paths().last().unwrap().name, name);
    }
}

fn forced_normal(name: &str) -> Runtime {
    Runtime::builder()
        .dispatch_trace_limit(4)
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(DispatchMode::force(name, "splitmix-substreams-v1"))
        .build()
        .unwrap()
}
