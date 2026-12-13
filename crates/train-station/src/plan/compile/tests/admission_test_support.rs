//! Counted generated entries with owned constants for byte-admission regressions.
use std::sync::atomic::Ordering;

use crate::kernel::{KernelInput, KernelOutput};
use crate::ops::shared::tests::test_support::bits;
use crate::plan::{
    Applicability, Choice, CompileLimits, CompileOptions, DeclineReason, Dimension, Generation,
    GenerationRequest, Generator, NativeEntry, Producer, Specialization, SpecializationPolicy,
    compile::tests::lifetime::{AddMulEntry, Probe, identity, runtime_with},
    compile::tests::{add_mul, chain_of, ordinary, ramp, spec},
};
use crate::runtime::{CpuThreading, ProviderIdentity};
use crate::{ErrorKind, Runtime, Tensor, TensorError};

const LARGE_CONSTANTS: usize = 64 << 10;
const NAMES: [&str; 2] = ["first_sized", "second_sized"];

#[derive(Debug)]
struct SizedEntry {
    inner: AddMulEntry,
    constants: Box<[u8]>,
}

// SAFETY: all execution delegates to AddMulEntry. The immutable constants are owned
// until the entry drops and their complete byte extent is included in code_bytes.
unsafe impl NativeEntry for SizedEntry {
    fn run(
        &self,
        inputs: &[KernelInput<'_>],
        outputs: &mut [KernelOutput<'_>],
    ) -> Result<(), TensorError> {
        self.inner.run(inputs, outputs)
    }

    #[inline]
    fn code_bytes(&self) -> usize {
        self.inner.code_bytes() + self.constants.len()
    }
}

#[derive(Debug)]
struct SizedGenerator {
    probe: Probe,
    constant_bytes: usize,
}

impl Generator for SizedGenerator {
    fn generate(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        self.probe.generated.fetch_add(1, Ordering::SeqCst);
        Ok(Generation::Built(request.native(
            SizedEntry {
                inner: AddMulEntry {
                    probe: self.probe.clone(),
                },
                constants: vec![0; self.constant_bytes].into_boxed_slice(),
            },
            Applicability { packed_only: false },
        )?))
    }
}

fn sized_runtime(sizes: [usize; 2]) -> (Runtime, [Probe; 2]) {
    let probes = [Probe::default(), Probe::default()];

    let runtime = runtime_with(CpuThreading::CallerOnly, |builder| {
        // Reverse registration order: the priority order must still govern visits.
        for index in [1, 0] {
            let mut descriptor = identity(NAMES[index]);
            descriptor.provider = ProviderIdentity::of::<SizedGenerator>("1");
            descriptor.priority = 20 - index as i32;

            builder
                .register_generator(
                    descriptor,
                    SizedGenerator {
                        probe: probes[index].clone(),
                        constant_bytes: sizes[index],
                    },
                )
                .unwrap();
        }
    });

    (runtime, probes)
}

fn inputs() -> [Tensor; 3] {
    [
        ramp(&[40, 40], 0.25),
        ramp(&[40, 40], -0.5),
        ramp(&[40, 40], 0.125),
    ]
}

fn exact_options(inputs: &[Tensor; 3], policy: SpecializationPolicy) -> CompileOptions {
    CompileOptions::new()
        .policy(policy)
        .specialize(Specialization::Exact(inputs.each_ref().map(spec).into()))
}

pub(in super::super) fn fitting_generator_case(policy: SpecializationPolicy, large_first: bool) {
    let sizes = if large_first {
        [LARGE_CONSTANTS, 0]
    } else {
        [0, LARGE_CONSTANTS]
    };
    let (runtime, probes) = sized_runtime(sizes);
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let inputs = inputs();
        let options = exact_options(&inputs, policy);

        let unrestricted = runtime.compile(&definition, options.clone()).unwrap();
        let bytes = unrestricted.report().unwrap().bytes() - sizes[0];
        drop(unrestricted);
        runtime.clear_plan_cache();

        for probe in &probes {
            probe.generated.store(0, Ordering::SeqCst);
            probe.drops.store(0, Ordering::SeqCst);
            probe.dropped.store(false, Ordering::SeqCst);
        }

        let compiled = runtime
            .compile(
                &definition,
                options.limits(CompileLimits {
                    bytes,
                    ..CompileLimits::DEFAULT
                }),
            )
            .unwrap();
        let report = compiled.report().unwrap();
        let small = usize::from(large_first);
        let large = 1 - small;

        assert_eq!(report.variants().len(), 1);
        assert_eq!(
            report.variants()[0].producer(),
            Producer::Generator(identity(NAMES[small]).identity)
        );
        assert_eq!(report.bytes(), bytes);
        assert_eq!(probes[small].generated.load(Ordering::SeqCst), 1);
        assert_eq!(
            probes[large].generated.load(Ordering::SeqCst),
            usize::from(large_first)
        );
        assert_eq!(
            probes[large].drops.load(Ordering::SeqCst),
            usize::from(large_first)
        );
        assert_eq!(probes[small].drops.load(Ordering::SeqCst), 0);
        assert!(
            probes
                .iter()
                .all(|probe| probe.runs.load(Ordering::SeqCst) == 0)
        );
        if large_first {
            assert!(
                report
                    .declined()
                    .iter()
                    .any(|decline| decline.reason() == DeclineReason::Bytes)
                    || report.omitted_declines() > 0
            );
        }

        let [x, y, z] = &inputs;
        assert!(matches!(
            compiled.explain(&[x, y, z]).unwrap().choice(),
            Choice::Variant(0)
        ));
        assert_eq!(
            bits(&compiled.apply(&[x, y, z]).unwrap()[0]),
            ordinary(x, y, z)
        );
        assert_eq!(probes[small].runs.load(Ordering::SeqCst), 1);
        assert_eq!(probes[large].runs.load(Ordering::SeqCst), 0);

        drop(compiled);
        runtime.clear_plan_cache();
        assert_eq!(probes[small].drops.load(Ordering::SeqCst), 1);
        assert_eq!(
            probes[large].drops.load(Ordering::SeqCst),
            usize::from(large_first)
        );
    });
}

pub(in super::super) fn interpreted_candidate_case(
    policy: SpecializationPolicy,
    candidates: usize,
) {
    let (runtime, probes) = sized_runtime([LARGE_CONSTANTS; 2]);
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let inputs = inputs();
        let options = exact_options(&inputs, policy);

        let interpreted = runtime
            .compile(
                &definition,
                options.clone().limits(CompileLimits {
                    candidates: 0,
                    ..CompileLimits::DEFAULT
                }),
            )
            .unwrap();
        let report = interpreted.report().unwrap();

        assert_eq!(report.variants().len(), 1);
        assert_eq!(report.variants()[0].producer(), Producer::InterpretedTiles);
        let bytes = report.bytes();

        drop(interpreted);
        runtime.clear_plan_cache();

        let compiled = runtime
            .compile(
                &definition,
                options.limits(CompileLimits {
                    bytes,
                    candidates,
                    ..CompileLimits::DEFAULT
                }),
            )
            .unwrap();
        let report = compiled.report().unwrap();

        assert_eq!(report.variants().len(), 1);
        assert_eq!(report.variants()[0].producer(), Producer::InterpretedTiles);
        assert!(report.bytes() <= bytes);

        for (index, probe) in probes.iter().enumerate() {
            let expected = usize::from(index < candidates);
            assert_eq!(probe.generated.load(Ordering::SeqCst), expected);
            assert_eq!(probe.drops.load(Ordering::SeqCst), expected);
            assert_eq!(probe.runs.load(Ordering::SeqCst), 0);
        }

        let [x, y, z] = &inputs;
        assert_eq!(
            bits(&compiled.apply(&[x, y, z]).unwrap()[0]),
            ordinary(x, y, z)
        );

        drop(compiled);
        runtime.clear_plan_cache();

        for (index, probe) in probes.iter().enumerate() {
            assert_eq!(
                probe.drops.load(Ordering::SeqCst),
                usize::from(index < candidates)
            );
        }
    });
}

pub(in super::super) fn no_candidate_case(
    policy: SpecializationPolicy,
    (variants, allowance): (usize, usize),
) {
    let (runtime, probes) = sized_runtime([LARGE_CONSTANTS, 0]);
    runtime.enter(|| {
        let dimensions = [Dimension::Fixed(40); 2];
        let definition = chain_of(&runtime, [&dimensions; 3], false);

        let bare = runtime
            .compile(
                &definition,
                CompileOptions::new()
                    .policy(SpecializationPolicy::Disabled)
                    .limits(CompileLimits {
                        declined: 0,
                        ..CompileLimits::DEFAULT
                    }),
            )
            .unwrap();
        let bytes = bare.report().unwrap().bytes() + allowance;
        let result = runtime.compile(
            &definition,
            CompileOptions::new().policy(policy).limits(CompileLimits {
                variants,
                bytes,
                ..CompileLimits::DEFAULT
            }),
        );

        match policy {
            SpecializationPolicy::Required => {
                let error = result.unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Catalog);
                assert_eq!(
                    error.message(),
                    "required specialization produced no variant"
                );
            }
            SpecializationPolicy::Preferred => {
                let compiled = result.unwrap();
                let report = compiled.report().unwrap();
                assert!(report.variants().is_empty());
                assert!(report.bytes() <= bytes);

                let reason = if variants == 0 {
                    DeclineReason::Variants
                } else {
                    DeclineReason::Bytes
                };

                assert!(
                    report
                        .declined()
                        .iter()
                        .any(|decline| decline.reason() == reason)
                        || report.omitted_declines() > 0
                );

                let [x, y, z] = inputs();
                assert_eq!(
                    compiled.explain(&[&x, &y, &z]).unwrap().choice(),
                    Choice::Fallback
                );
                assert_eq!(
                    bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
                    ordinary(&x, &y, &z)
                );
            }
            SpecializationPolicy::Disabled => unreachable!("specializing policies only"),
        }

        runtime.clear_plan_cache();
        let expected = usize::from(variants != 0 && allowance != 0);
        for probe in &probes {
            assert_eq!(probe.generated.load(Ordering::SeqCst), expected);
            assert_eq!(probe.drops.load(Ordering::SeqCst), expected);
            assert_eq!(probe.runs.load(Ordering::SeqCst), 0);
        }
    });
}
