//! Observe the actual copy body when the ambient runtime differs from the tensor's owner.

use crate::ops::index::IndexSpec;
use crate::ops::index::region_tiles::{RegionLane, take_executed_lanes};
use crate::ops::shared::simd::CpuFeatures;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

#[test]
fn assignment_executes_only_the_bound_runtime_region_lane() {
    let host = CpuFeatures::detect();
    let unrestricted = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let masks = [
        CpuFeatures::none(),
        CpuFeatures::none().with_sse2(host.sse2()),
        CpuFeatures::none().with_avx2(host.avx2()),
    ];

    for features in masks {
        for workers in [1, 2, 4] {
            let runtime = Runtime::builder()
                .fusion(false)
                .cpu_features(features)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();
            let lane = RegionLane::from_features(runtime.cpu_features());
            for geometry in 0..3 {
                let (mut target, source, specs, expected) = runtime.enter(|| assignment(geometry));
                take_executed_lanes();
                unrestricted.enter(|| target.set_index_(&specs, &source).unwrap());

                let executed = take_executed_lanes();
                let actual = target.to_vec::<f32>().unwrap();

                assert_eq!(
                    executed,
                    if cfg!(target_arch = "x86_64") && lane != RegionLane::Scalar {
                        1 << lane as u8
                    } else {
                        0
                    },
                    "{features:?}, workers={workers}, geometry={geometry}"
                );
                assert_eq!(
                    actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }
}

fn assignment(geometry: usize) -> (Tensor, Tensor, Vec<IndexSpec>, Vec<u32>) {
    let values: Vec<f32> = (0..19 * 19)
        .map(|index| match index % 4 {
            0 => -0.0,
            1 => f32::from_bits(0x7fc0_1234),
            2 => f32::from_bits(1),
            _ => index as f32,
        })
        .collect();
    let full = IndexSpec::Ellipsis;

    match geometry {
        0 => {
            let target = Tensor::zeros(&[19, 3]).unwrap();
            let source = Tensor::from_slice(&values[..20])
                .unwrap()
                .slice(0, crate::layout::SliceRange::new(1, 20))
                .unwrap();

            let mut expected = vec![0; 19 * 3];
            for row in 0..19 {
                expected[row * 3 + 1] = values[row + 1].to_bits();
            }

            (
                target,
                source,
                vec![full_axis(), IndexSpec::Index(1)],
                expected,
            )
        }
        1 => {
            let source = Tensor::from_iter(values.iter().copied(), &[19, 19]).unwrap();
            let target = Tensor::zeros(&[19, 19]).unwrap();

            let expected = (0..19 * 19)
                .map(|index| values[(index % 19) * 19 + index / 19].to_bits())
                .collect();

            (
                target,
                source.transpose(0, 1).unwrap(),
                vec![full],
                expected,
            )
        }
        _ => (
            Tensor::zeros(&[19]).unwrap(),
            Tensor::scalar(-0.0f32).unwrap(),
            vec![full],
            vec![(-0.0f32).to_bits(); 19],
        ),
    }
}

fn full_axis() -> IndexSpec {
    IndexSpec::Slice {
        start: None,
        end: None,
        step: 1,
    }
}
