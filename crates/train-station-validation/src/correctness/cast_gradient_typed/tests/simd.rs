//! Seeded half/complex cast regression against the independent shipped expectations.
//! Feature restrictions exercise the portable, SSE and AVX2 catalogs without forcing
//! unrelated fixture construction or view-adjoint kernels onto a cast-only path.

use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, Runtime};

use super::super::seeds::shipped;
use super::super::{CastGradientScenario, Seed, Source, View};
use crate::correctness::cast_gradient_typed::scenarios::seed_of;
use crate::correctness::cast_gradient_typed::tests::library;
use crate::correctness::oracle::int_cast::Mode;

#[test]
fn all_shipped_half_complex_cast_gradients_obey_the_oracle_under_feature_restrictions() {
    let features = [
        CpuFeatures::NONE,
        CpuFeatures::NONE.with_sse2(true),
        CpuFeatures::ALL,
    ];
    for features in features {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .cpu_features(features)
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
            .build()
            .unwrap();

        runtime.enter(|| {
            let mut checked = 0;

            for scenario in shipped() {
                let judgement = scenario.judge(&library(scenario));
                assert!(
                    judgement.state.is_ok(),
                    "{} {features:?}: {judgement:?}",
                    scenario.name()
                );
                assert!(
                    judgement.values.is_ok(),
                    "{} {features:?}: {judgement:?}",
                    scenario.name()
                );
                checked += 1;
            }

            assert_eq!(checked, 2040);
        });
    }
}

#[test]
fn seeded_half_cast_tails_round_once_and_reject_a_rotated_gradient() {
    for count in [0, 1, 7, 8, 9, 15, 16, 17, 33, 1025] {
        let source_bits = vec![0x3c00; count];
        let source = Source::f16(&[count], View::Identity, &source_bits);

        let values: Vec<f32> = (0..count)
            .map(|index| {
                // Nonuniform dyadics plus the binary16 subnormal midpoint and signed zero.
                match index % 7 {
                    0 => -0.0,
                    1 => f32::from_bits(0x3300_0000),
                    2 => f32::from_bits(0x3300_0001),
                    _ => (index % 31) as f32 * 0.125 - 2.0,
                }
            })
            .collect();

        let scenario = CastGradientScenario::differentiable(
            "simd_tail",
            (Mode::Exact, source),
            Seed::F32(values.clone()),
        )
        .unwrap();

        let judgement = scenario.judge(&library(&scenario));
        assert!(
            judgement.state.is_ok() && judgement.values.is_ok(),
            "count={count}: {judgement:?}"
        );

        if count > 1 {
            let mut rotated = values.clone();
            rotated.rotate_left(1);

            let fault = CastGradientScenario::differentiable(
                "rotated",
                (Mode::Exact, scenario.source().clone()),
                seed_of(
                    "f32",
                    &rotated
                        .iter()
                        .map(|&value| f64::from(value))
                        .collect::<Vec<_>>(),
                ),
            )
            .unwrap();

            assert!(
                scenario.judge(&library(&fault)).values.is_err(),
                "count={count}"
            );
        }
    }
}
