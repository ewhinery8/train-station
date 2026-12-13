//! Cold and resident source permissions, including the separate training cache.
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ops::{Add, shared::tests::test_support::bits};
use crate::plan::{
    CompileOptions, Executable, Fusion, FusionBuilder, FusionLimits, Lowering, LoweringIdentity,
    LoweringSpec, Plan, Producer, Region,
    compile::tests::{builder_with, ramp, spec},
    compile::tiles::{TileTarget, tile_plan},
};
use crate::runtime::{CpuFeatures, CpuThreading, ProviderIdentity};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor, TensorError};

#[derive(Debug)]
struct AddLowering(Arc<AtomicUsize>);

// SAFETY: matches two ordinary Adds and delegates to the existing strict tile planner
// over the unchanged region, including its training save contract.
unsafe impl Lowering for AddLowering {
    fn lower(&self, region: Region<'_>, runtime: &Runtime) -> Result<Option<Plan>, TensorError> {
        let add = runtime.catalog().operation_for::<Add>().unwrap().id();

        if region.nodes().len() != 2 || region.nodes().iter().any(|node| node.operation_id() != add)
        {
            return Ok(None);
        }

        self.0.fetch_add(1, Ordering::SeqCst);
        let definition = Arc::new(region.fusion.clone());
        tile_plan(
            runtime,
            region,
            TileTarget {
                definition: &definition,
                exact: true,
                workers: u32::MAX,
            },
        )
    }
}

pub(in super::super) fn check_policy_orders() {
    for restricted in [
        FusionLimits {
            rewrites: 0,
            ..FusionLimits::DEFAULT
        },
        FusionLimits {
            candidates: 0,
            ..FusionLimits::DEFAULT
        },
    ] {
        for reverse in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let mut builder = builder_with(CpuThreading::CallerOnly, CpuFeatures::NONE)
                .fusion(true)
                .install(BuiltinCpuProvider)
                .unwrap();
            builder
                .register_lowering(
                    LoweringSpec {
                        identity: LoweringIdentity {
                            name: "policy_add",
                            version: "1",
                        },
                        provider: ProviderIdentity::of::<AddLowering>("1"),
                        priority: 0,
                    },
                    AddLowering(Arc::clone(&calls)),
                )
                .unwrap();
            let runtime = builder.build().unwrap();

            runtime.enter(|| {
                let left = ramp(&[1025], 0.125);
                let right = ramp(&[1025], -0.25);

                let definitions = [
                    definition(&runtime, [&left, &right], restricted),
                    definition(&runtime, [&left, &right], FusionLimits::DEFAULT),
                ];

                assert_eq!(definitions[0].identity(), definitions[1].identity());

                let mut cold = Vec::new();
                for (index, source) in definitions.iter().enumerate() {
                    runtime.clear_plan_cache();
                    let root = runtime.compile(source, CompileOptions::new()).unwrap();
                    let observed = observe(&runtime, &root, [&left, &right]);

                    let expected = if index == 0 {
                        Producer::InterpretedTiles
                    } else {
                        Producer::Lowering
                    };

                    assert_eq!(observed.0, [expected]);
                    assert_eq!(observed.1, [expected]);

                    cold.push(observed);
                }

                runtime.clear_plan_cache();
                let order = if reverse { [1, 0] } else { [0, 1] };
                let mut held = Vec::new();
                for index in order {
                    let before = calls.load(Ordering::SeqCst);
                    let root = runtime
                        .compile(&definitions[index], CompileOptions::new())
                        .unwrap();

                    assert_eq!(calls.load(Ordering::SeqCst) - before, index);
                    assert_eq!(observe(&runtime, &root, [&left, &right]), cold[index]);

                    held.push(root);
                }

                assert!(!Arc::ptr_eq(&held[0], &held[1]));
                for (root, index) in held.iter().zip(order) {
                    let before = calls.load(Ordering::SeqCst);
                    let cached = runtime
                        .compile(&definitions[index], CompileOptions::new())
                        .unwrap();

                    assert!(Arc::ptr_eq(root, &cached));
                    assert_eq!(observe(&runtime, &cached, [&left, &right]), cold[index]);
                    assert_eq!(calls.load(Ordering::SeqCst), before);
                }
            });
        }
    }
}

fn definition(runtime: &Runtime, inputs: [&Tensor; 2], limits: FusionLimits) -> Fusion {
    let mut builder = FusionBuilder::new(runtime, limits);
    let slots = inputs.map(|input| builder.input(spec(input)).unwrap());
    let output = builder.operation(Add, &slots).unwrap()[0];
    let output = builder.operation(Add, &[output, slots[1]]).unwrap()[0];
    builder.finish(&[output]).unwrap()
}

/// Producer identity exposes a forbidden lowering even when its output bits agree.
fn observe(
    runtime: &Runtime,
    root: &Arc<Executable>,
    [left, right]: [&Tensor; 2],
) -> (Vec<Producer>, Vec<Producer>, Vec<u32>, Vec<u32>) {
    let forward = root.apply(&[left, right]).unwrap().remove(0);
    let expected = runtime.without_fusion(|| bits(&left.add(right).unwrap().add(right).unwrap()));
    assert_eq!(bits(&forward), expected);

    let tracked = left.detach().requires_grad(true).unwrap();
    let training = crate::plan::training::prepare(root, runtime, &[&tracked, right])
        .unwrap()
        .expect("two Adds have a compiled training schedule");
    let again = crate::plan::training::prepare(root, runtime, &[&tracked, right])
        .unwrap()
        .unwrap();
    assert!(Arc::ptr_eq(&training, &again));

    let output = root.apply(&[&tracked, right]).unwrap().remove(0);
    assert_eq!(bits(&output), expected);

    let seed = ramp(&[1025], 0.5);
    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: false,
        })
        .unwrap();

    let gradient = bits(&tracked.grad().unwrap());
    assert_eq!(gradient, bits(&seed));

    let producers = |artifact: &Executable| {
        artifact
            .report()
            .unwrap()
            .variants()
            .iter()
            .map(|variant| variant.producer())
            .collect()
    };

    (
        producers(root),
        producers(&training),
        bits(&forward),
        gradient,
    )
}
