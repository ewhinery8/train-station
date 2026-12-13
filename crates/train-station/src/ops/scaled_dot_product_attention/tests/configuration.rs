//! Complete actual configuration and private seeded-adjoint team checks.

use super::super::AttentionOptions;
use crate::Tensor;

#[test]
fn private_adjoint_isa_requires_effective_fma_and_never_selects_avx512() {
    use crate::ops::shared::simd::Isa;
    use crate::runtime::CpuFeatures;

    let wide = CpuFeatures::ALL.with_avx2(false);
    for (features, expected) in [
        (CpuFeatures::NONE, None),
        (wide.with_fma(false), None),
        (wide, None),
        (CpuFeatures::ALL, Some(Isa::Avx2)),
    ] {
        // Metadata only: synthetic hardware must never reach a target-feature body.
        assert_eq!(
            crate::ops::scaled_dot_product_attention::backward::work::isa_for(features),
            expected
        );
    }

    for requested in [CpuFeatures::NONE, wide.with_fma(false), wide] {
        let runtime = crate::Runtime::builder()
            .cpu_features(requested)
            .install(crate::BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        assert_eq!(
            crate::ops::scaled_dot_product_attention::backward::work::runtime_isa(&runtime),
            crate::ops::scaled_dot_product_attention::backward::work::isa_for(
                runtime.cpu_features()
            )
        );
    }
}

#[test]
fn every_actual_attention_configuration_keeps_logical_key_leaves_and_statistics() {
    let runtime = crate::Runtime::builder()
        .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(4))
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for keys in [1, 7, 15, 16, 17, 1023, 1024, 1025, 2049] {
            let query = Tensor::from_iter(
                (0..12).map(|index| (index % 11) as f32 * 0.125 - 0.5),
                &[3, 4],
            )
            .unwrap()
            .transpose(0, 1)
            .unwrap();
            let k = Tensor::from_iter(
                (0..keys * 3).map(|index| (index % 19) as f32 * 0.125 - 0.75),
                &[3, keys],
            )
            .unwrap()
            .transpose(0, 1)
            .unwrap();
            let value = Tensor::from_iter(
                (0..keys * 5).map(|index| (index % 13) as f32 * 0.25 - 1.0),
                &[keys, 5],
            )
            .unwrap();

            let operation = super::super::Attention {
                options: AttentionOptions::new().packed(),
                mask: super::super::MaskKind::None,
            };
            crate::kernel::verify_multi_output(&runtime, &operation, &[query, k, value]);
        }
    });
}

#[test]
#[allow(clippy::print_stdout)] // explicit configured-path evidence under --nocapture
fn every_private_adjoint_team_and_isa_keeps_seeded_gradient_bits() {
    use crate::gradtrack::{RequestedInputs, RequestedVjp, SavedOrigin, SavedValue};

    for keys in [17, 64, 1025] {
        let mut reference = None;
        for features in [
            crate::runtime::CpuFeatures::NONE,
            crate::runtime::CpuFeatures::ALL,
            crate::runtime::CpuFeatures::ALL.with_fma(false),
            crate::runtime::CpuFeatures::ALL.with_avx2(false),
        ] {
            let schedules = if cfg!(feature = "parallel") {
                &[
                    ("attention-vjp-serial", 1),
                    ("attention-vjp-team2", 2),
                    ("attention-vjp-team4", 4),
                ][..]
            } else {
                &[("attention-vjp-serial", 1)][..]
            };
            for &(name, workers) in schedules {
                let runtime = crate::Runtime::builder()
                    .cpu_features(features)
                    .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(4))
                    .dispatch_mode(crate::kernel::DispatchMode::force_schedule(
                        ("attention_cpu_scalar", "1.0.0"),
                        (name, workers),
                    ))
                    .install(crate::BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                let actual = runtime.enter(|| {
                    let query = Tensor::from_iter(
                        (0..192).map(|index| (index % 7) as f32 * 0.125 - 0.25),
                        &[64, 3],
                    )
                    .unwrap();
                    let key = Tensor::zeros(&[keys, 3]).unwrap();
                    let value = Tensor::from_iter(
                        (0..keys * 5).map(|index| (index % 19) as f32 * 0.25 - 1.0),
                        &[keys, 5],
                    )
                    .unwrap();
                    let mask = Tensor::zeros(&[keys]).unwrap();
                    let statistics = Tensor::from_iter(
                        (0..128).map(|index| if index % 2 == 0 { 0.0 } else { keys as f32 }),
                        &[64, 2],
                    )
                    .unwrap();
                    let seed = Tensor::from_iter(
                        (0..320).map(|index| (index % 11) as f32 * 0.125 - 0.5),
                        &[5, 64],
                    )
                    .unwrap()
                    .transpose(0, 1)
                    .unwrap();

                    use crate::ops::scaled_dot_product_attention::{backward, backward::work::Demand, backward::work::PhaseWork};
                    let geometry =
                        super::super::shape::Geometry::bound(seed.layout(), key.layout(), query.layout());
                    let isa = backward::work::runtime_isa(&runtime);
                    let attributes = super::super::Attention {
                        options: AttentionOptions::new().packed(),
                        mask: super::super::MaskKind::Float,
                    };

                    // Every team the client admits is enumerated: four groups of rows and
                    // at least seventeen mask elements give each worker a job.
                    let limit = runtime
                        .cpu_executor()
                        .client_worker_limit(runtime.cpu_client())
                        .min(4) as u32;
                    if workers > limit {
                        return None;
                    }

                    let demand = Demand {
                        query: true,
                        key: true,
                        value: true,
                        mask: true,
                    };
                    let fused = PhaseWork::adjoint(
                        (geometry, attributes, isa),
                        demand,
                        workers > 1,
                    );
                    let scalar = PhaseWork::mask((geometry, attributes), keys);
                    println!("actual private keys={keys} config={name} workers={workers} fused={fused:?} mask={scalar:?}");

                    let saved = [
                        SavedValue::from_value(query.value(), SavedOrigin::input(0)),
                        SavedValue::from_value(key.value(), SavedOrigin::input(1)),
                        SavedValue::from_value(value.value(), SavedOrigin::input(2)),
                        SavedValue::from_value(mask.value(), SavedOrigin::input(3)),
                        SavedValue::from_value(statistics.value(), SavedOrigin::output(1)),
                    ];

                    // Exact analytically specified invocation statistics: K=0 and
                    // mask=0 make every score zero, with M=0 and S=key_count.
                    // Calling the private VJP directly avoids falsely claiming
                    // the forward kernel accepts a private adjoint schedule.
                    Some(
                        super::super::backward::requested(
                            &super::super::Attention {
                                options: AttentionOptions::new().packed(),
                                mask: super::super::MaskKind::Float,
                            },
                            RequestedVjp::new(
                                RequestedInputs::from_ordinals(&[0, 1, 2, 3]),
                                &saved,
                                &[seed],
                            ),
                        )
                        .unwrap()
                        .into_iter()
                        .map(|gradient| {
                            gradient
                                .gradient
                                .to_vec::<f32>()
                                .unwrap()
                                .into_iter()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>(),
                    )
                });

                let Some(actual) = actual else {
                    continue;
                };

                if let Some(reference) = &reference {
                    assert_eq!(&actual, reference, "{name} {features:?}, keys={keys}");
                } else {
                    reference = Some(actual);
                }
            }
        }
    }
}

#[test]
fn scratch_capacity_cannot_manufacture_private_work_or_admit_an_ineligible_team() {
    use crate::ops::scaled_dot_product_attention::{
        backward, backward::work::Demand, backward::work::PhaseWork, backward::work::Teams,
    };

    let runtime = crate::Runtime::builder()
        .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(4))
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let output = crate::tensor::Layout::from_shape(&[4, 5], 4).unwrap();
    let query = crate::tensor::Layout::from_shape(&[4, 3], 4).unwrap();
    let key = crate::tensor::Layout::from_shape(&[7, 3], 4).unwrap();
    let geometry = super::super::shape::Geometry::bound(&output, &key, &query);

    let attributes = super::super::Attention {
        options: AttentionOptions::new().packed(),
        mask: super::super::MaskKind::None,
    };

    // Scores and output-gradient products once, then one product for each gradient.
    let demand = Demand {
        query: true,
        key: true,
        value: true,
        mask: false,
    };
    let work = |_: u32| PhaseWork::adjoint((geometry, attributes, None), demand, false);
    assert_eq!(
        work(1).contraction_flops(),
        2 * 4 * 7 * ((3 + 5) + 3 + 3 + 5)
    );

    let blocking =
        crate::ops::scaled_dot_product_attention::kernels::cpu::Caches::default().blocking();
    let call = crate::ops::scaled_dot_product_attention::kernels::cpu::plan(
        (geometry, attributes, None),
        (blocking, false),
    );
    let stride =
        crate::ops::scaled_dot_product_attention::backward::adjoint_scratch::Scratch::elements(
            &call, false,
        );
    let teams = |scratch: usize| Teams {
        names: super::super::backward::SCHEDULES,
        work: &work,
        scratch,
        blocking,
    };
    let ordinary = backward::work::configurations(&runtime, teams(stride));
    let inflated = backward::work::configurations(&runtime, teams(stride * 1024));
    assert_eq!(ordinary.len(), 1);
    assert_eq!(inflated.len(), 1);

    assert_eq!(
        ordinary.as_slice()[0].work().flops(),
        inflated.as_slice()[0].work().flops()
    );
    assert_eq!(ordinary.as_slice()[0].workers(), 1);

    let forced = crate::kernel::ForcedSchedule {
        name: "attention-vjp-team2",
        workers: 2,
        version: None,
    };

    assert!(
        crate::kernel::bind_configuration(
            ordinary.as_slice()[0],
            ordinary.as_slice(),
            (4, Some(forced))
        )
        .is_err()
    );
}

#[test]
fn empty_normal_branch_broadcast_keeps_scalar_mask_zero_gradient() {
    let huge = usize::MAX / 16;
    for prefix in [&[0usize][..], &[huge, huge, huge, 0][..]] {
        let mut shape = prefix.to_vec();
        shape.extend([1, 1]);

        let query = Tensor::zeros(&shape).unwrap();
        let key = Tensor::ones(&[1, 1]).unwrap();
        let value = Tensor::ones(&[1, 1]).unwrap();
        let mask = Tensor::scalar(0.0f32).unwrap().requires_grad(true).unwrap();

        let output = query
            .scaled_dot_product_attention_with(&key, &value, Some(&mask), AttentionOptions::new())
            .unwrap();
        assert!(output.to_vec::<f32>().unwrap().is_empty());

        output
            .backward_with(crate::BackwardOptions {
                seed: Some(Tensor::zeros(output.shape()).unwrap()),
                retain: false,
            })
            .unwrap();

        assert_eq!(mask.grad().unwrap().to_vec::<f32>().unwrap(), [0.0]);
    }
}

#[test]
fn legacy_boolean_mask_contribution_has_the_full_input_shape_and_dtype() {
    use crate::gradtrack::{SavedOrigin, SavedValue};

    let query = Tensor::ones(&[1, 1]).unwrap();
    let key = Tensor::ones(&[1, 1]).unwrap();
    let value = Tensor::ones(&[1, 1]).unwrap();
    let mask = Tensor::from_slice(&[crate::Bool(1)])
        .unwrap()
        .reshape(&[1, 1])
        .unwrap();
    let attributes = super::super::Attention {
        options: AttentionOptions::new().packed(),
        mask: super::super::MaskKind::Bool,
    };

    let (_, statistics) = query
        .apply_inputs(attributes, &[&key, &value, &mask])
        .unwrap();
    let saved = [
        SavedValue::from_value(query.value(), SavedOrigin::input(0)),
        SavedValue::from_value(key.value(), SavedOrigin::input(1)),
        SavedValue::from_value(value.value(), SavedOrigin::input(2)),
        SavedValue::from_value(mask.value(), SavedOrigin::input(3)),
        SavedValue::from_value(statistics.value(), SavedOrigin::output(1)),
    ];

    let gradients =
        super::super::backward::legacy(attributes, &saved, &[Tensor::ones(&[1, 1]).unwrap()])
            .unwrap();

    assert_eq!(gradients.len(), 4);
    assert_eq!(gradients[3].shape(), mask.shape());
    assert_eq!(
        gradients[3].dtype().identity(),
        crate::BOOL_DTYPE.identity()
    );
    assert_eq!(
        gradients[3].to_vec::<crate::Bool>().unwrap(),
        [crate::Bool(0)]
    );
}

#[test]
fn descriptors_and_unsupported_regions_keep_complete_multioutput_sources() {
    use crate::operation::FusionBarrier;
    use crate::ops::{
        layer_norm::LayerNorm,
        rms_norm::RmsNorm,
        shared::normalization::{Normalization, NormalizationKind},
    };
    use crate::{BuiltinCpuProvider, Runtime};

    fn check<O: crate::operation::Operation<Output = (Tensor, Tensor)> + Clone + Send + Sync>(
        operation: O,
        inputs: &[Tensor],
        barrier: FusionBarrier,
    ) {
        let runtime = inputs[0].value().runtime();
        let descriptor = runtime.catalog().operation_for::<O>().unwrap();
        assert!(descriptor.effects().is_pure());
        assert_eq!(descriptor.fusion_barrier(), barrier);
        assert_eq!(
            descriptor.aliases(),
            &[crate::operation::OutputAlias::Fresh; 2]
        );

        let specs: Vec<_> = inputs
            .iter()
            .map(|input| {
                crate::operation::TensorSpec::new(
                    input.dtype().identity(),
                    input.layout().clone(),
                    input.device().identity(),
                )
            })
            .collect();

        let mut builder = crate::plan::Fusion::builder(runtime);
        let mut slots: Vec<_> = specs
            .iter()
            .cloned()
            .map(|spec| builder.input(spec).unwrap())
            .collect();
        slots[0] = builder
            .operation(crate::ops::Add, &[slots[0], slots[0]])
            .unwrap()[0];
        let pair = builder.operation(operation, &slots).unwrap();
        let value = builder.operation(crate::ops::Relu, &[pair[0]]).unwrap()[0];
        let source = builder.finish(&[value, pair[1]]).unwrap();

        let compiled = runtime
            .compile(
                &source,
                crate::plan::CompileOptions::new()
                    .limits(crate::plan::CompileLimits {
                        min_elements: 0,
                        ..crate::plan::CompileLimits::DEFAULT
                    })
                    .specialize(crate::plan::Specialization::Exact(specs.into_boxed_slice())),
            )
            .unwrap();

        assert!(compiled.report().unwrap().variants().is_empty());
        let references: Vec<_> = inputs.iter().collect();
        let expected = runtime
            .without_fusion(|| source.apply_unfused(runtime, &references))
            .unwrap();
        let actual = compiled.apply(&references).unwrap();
        assert_eq!(actual.len(), 2);

        for (actual, expected) in actual.iter().zip(&expected) {
            if actual.dtype().identity() == crate::F64_DTYPE.identity() {
                assert_eq!(
                    actual
                        .to_vec::<f64>()
                        .unwrap()
                        .into_iter()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>(),
                    expected
                        .to_vec::<f64>()
                        .unwrap()
                        .into_iter()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>()
                );
            } else {
                assert_eq!(
                    actual
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>(),
                    expected
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        for epoch in [0.125f32, -0.375] {
            let input = Tensor::from_iter((0..12).map(|index| index as f32 * epoch - 0.5), &[4, 3])
                .unwrap();
            check(
                LayerNorm(
                    Normalization::new(NormalizationKind::Layer, &[3], (false, false, 1e-5))
                        .unwrap(),
                ),
                std::slice::from_ref(&input),
                FusionBarrier::Eligible,
            );
            check(
                RmsNorm(
                    Normalization::new(NormalizationKind::Rms, &[3], (false, false, 1e-5)).unwrap(),
                ),
                std::slice::from_ref(&input),
                FusionBarrier::Eligible,
            );
            check(
                super::super::Attention {
                    options: AttentionOptions::new().packed(),
                    mask: super::super::MaskKind::None,
                },
                &[
                    input,
                    Tensor::ones(&[7, 3]).unwrap(),
                    Tensor::ones(&[7, 5]).unwrap(),
                ],
                FusionBarrier::Eligible,
            );
        }
    });
}
