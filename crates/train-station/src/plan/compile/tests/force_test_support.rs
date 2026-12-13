//! Forced primitive dispatch in the presence of a whole-region generator.
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::kernel::{DispatchMode, KernelFeature, KernelIdentity};
use crate::ops::shared::tests::test_support::bits;
use crate::plan::{
    Choice, CompileOptions, DeclineReason, Lowering, LoweringIdentity, LoweringSpec, Plan,
    Producer, Region, Specialization, SpecializationPolicy,
    compile::tests::lifetime::{Probe, native},
    compile::tests::{add_mul, builder_with, ramp, spec},
};
use crate::runtime::{CpuFeatures, CpuThreading, ProviderIdentity};
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorError};

const FORCED: KernelIdentity = KernelIdentity {
    name: "add_cpu_scalar",
    version: "1.0.0",
};

struct CountedLowering(Arc<AtomicUsize>);

// SAFETY: observes metadata-only admission and always declines without executing work.
unsafe impl Lowering for CountedLowering {
    fn lower(&self, _: Region<'_>, _: &Runtime) -> Result<Option<Plan>, TensorError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(None)
    }
}

pub(in super::super) fn forced_generator_case(
    (name, masked, qualified): (&str, bool, bool),
    fusion: bool,
) {
    let probe = Probe::default();
    let lowerings = Arc::new(AtomicUsize::new(0));
    let runtime = runtime_with_force((name, masked, qualified), fusion, (&probe, &lowerings));
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let inputs = [
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        ];

        let references = inputs.each_ref();
        let expected = observe(&runtime, || definition.apply(&runtime, &references));

        assert_eq!(probe.generated.load(Ordering::SeqCst), 0);
        assert_eq!(probe.runs.load(Ordering::SeqCst), 0);
        assert_eq!(
            lowerings.load(Ordering::SeqCst),
            usize::from(name.is_empty() && fusion)
        );

        if let Err((kind, message)) = &expected {
            assert_eq!(*kind, ErrorKind::Catalog);
            assert!(message.contains(if masked {
                "forced kernel is ineligible"
            } else {
                "forced kernel is not registered"
            }));
        } else {
            assert!(!masked && (name.is_empty() || name == FORCED.name));
        }

        for specialization in [
            Specialization::Exact(inputs.each_ref().map(spec).into()),
            Specialization::Shape,
        ] {
            for policy in [
                SpecializationPolicy::Preferred,
                SpecializationPolicy::Disabled,
                SpecializationPolicy::Required,
            ] {
                let before = probe.generated.load(Ordering::SeqCst);
                let options = CompileOptions::new()
                    .policy(policy)
                    .specialize(specialization.clone());
                let result = runtime.compile(&definition, options);

                if !name.is_empty() && policy == SpecializationPolicy::Required {
                    let error = result.err().unwrap();
                    assert_eq!(error.kind(), ErrorKind::Catalog);
                    assert_eq!(
                        error.message(),
                        "required specialization produced no variant"
                    );
                    assert_eq!(probe.generated.load(Ordering::SeqCst), before);
                    continue;
                }

                let compiled = result.unwrap();
                let generated = name.is_empty() && policy != SpecializationPolicy::Disabled;
                let report = compiled.report().unwrap();
                assert_eq!(report.variants().len(), usize::from(generated));

                if generated {
                    assert!(matches!(
                        report.variants()[0].producer(),
                        Producer::Generator(_)
                    ));
                } else if policy == SpecializationPolicy::Preferred {
                    assert_eq!(report.declined()[0].reason(), DeclineReason::Target);
                }

                assert_eq!(
                    probe.generated.load(Ordering::SeqCst) - before,
                    usize::from(generated)
                );

                let runs = probe.runs.load(Ordering::SeqCst);
                let actual = observe(&runtime, || compiled.apply(&references));
                assert_eq!(actual, expected);
                assert_eq!(
                    probe.runs.load(Ordering::SeqCst) - runs,
                    usize::from(generated)
                );

                assert_eq!(
                    matches!(
                        compiled.explain(&references).unwrap().choice(),
                        Choice::Variant(_)
                    ),
                    generated
                );
            }
        }

        if !name.is_empty() {
            assert_eq!(lowerings.load(Ordering::SeqCst), 0);
        }
    });
}

fn runtime_with_force(
    (name, masked, qualified): (&str, bool, bool),
    fusion: bool,
    (probe, lowerings): (&Probe, &Arc<AtomicUsize>),
) -> Runtime {
    let mut builder = builder_with(CpuThreading::CallerOnly, CpuFeatures::detect())
        .fusion(fusion)
        .install(BuiltinCpuProvider)
        .unwrap();
    native(probe, false)(&mut builder);
    builder
        .register_lowering(
            LoweringSpec {
                identity: LoweringIdentity {
                    name: "forced_dispatch_probe",
                    version: "1",
                },
                provider: ProviderIdentity::of::<CountedLowering>("1"),
                priority: 0,
            },
            CountedLowering(Arc::clone(lowerings)),
        )
        .unwrap();

    let mode = if name.is_empty() {
        DispatchMode::Automatic
    } else {
        DispatchMode::force(name, FORCED.version)
    };

    let mode = if qualified {
        mode.require_provider(ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"))
    } else {
        mode
    };

    let feature = KernelFeature::new("forced_add_mask");
    if masked {
        builder.label_kernel_feature(FORCED, feature).unwrap();
        builder = builder.disable_kernel_feature(feature);
    }

    builder.dispatch_mode(mode).build().unwrap()
}

fn observe(
    runtime: &Runtime,
    call: impl FnOnce() -> Result<Vec<Tensor>, TensorError>,
) -> Result<Vec<u32>, (ErrorKind, String)> {
    runtime.clear_selected_paths();
    let result = call()
        .map(|outputs| bits(&outputs[0]))
        .map_err(|error| (error.kind(), error.message().into()));

    if !runtime.dispatch_mode().is_automatic() {
        let paths = runtime.selected_paths();
        assert!(paths.iter().all(|path| path.name != "generated_native"));

        if result.is_ok() {
            let adds: Vec<_> = paths
                .iter()
                .filter(|path| path.name.starts_with("add_cpu_"))
                .collect();
            assert_eq!(adds.len(), 1);
            assert_eq!(
                (adds[0].name, adds[0].version),
                (FORCED.name, FORCED.version)
            );
            assert_eq!(
                adds[0].provider(),
                Some(ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"))
            );
        } else {
            assert!(paths.iter().all(|path| path.name == "compiled_apply"));
        }
    }

    result
}
