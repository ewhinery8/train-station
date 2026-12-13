//! Generators, native-entry lifetime, identity collisions, saturation and eviction.
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crate::kernel::{KernelInput, KernelOutput};
use crate::operation::TensorSpec;
use crate::ops::shared::tests::test_support::bits;
use crate::plan::{
    Applicability, Choice, CompileLimits, CompileOptions, DeclineReason, Generation,
    GenerationRequest, Generator, GeneratorIdentity, GeneratorSpec, MissReason, NativeEntry,
    PlanCacheStats, Producer, Specialization, SpecializationPolicy,
    compile::tests::admission_test_support::{
        fitting_generator_case, interpreted_candidate_case, no_candidate_case,
    },
    compile::tests::{add_mul, builder_with, ordinary, ramp},
};
use crate::runtime::{CpuFeatures, CpuThreading, ProviderIdentity};
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, RuntimeBuilder, Tensor, TensorError};

/// Observation points shared by a generator and the entries it builds.
#[derive(Clone, Default)]
pub(in crate::plan) struct Probe {
    pub(in crate::plan) generated: Arc<AtomicUsize>,
    pub(in crate::plan) runs: Arc<AtomicUsize>,
    pub(in crate::plan) dropped: Arc<AtomicBool>,
    pub(in crate::plan) drops: Arc<AtomicUsize>,
    pub(in crate::plan) fail: Arc<AtomicBool>,
    pub(in crate::plan) inspect_cache_on_drop: Arc<AtomicBool>,
    pub(in crate::plan) cache_stats_on_drop: Arc<[OnceLock<PlanCacheStats>; 2]>,
}

/// `(a + b) * c` over any broadcast, signed or offset layouts of F32 operands.
#[derive(Debug)]
pub(in crate::plan) struct AddMulEntry {
    pub(in super::super) probe: Probe,
}

impl std::fmt::Debug for Probe {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Probe")
    }
}

impl Drop for AddMulEntry {
    fn drop(&mut self) {
        let index = self.probe.drops.fetch_add(1, Ordering::SeqCst);
        if self.probe.inspect_cache_on_drop.load(Ordering::SeqCst) {
            let stats = crate::default_runtime().unwrap().plan_cache_stats();
            self.probe.cache_stats_on_drop[index].set(stats).unwrap();
        }
        self.probe.dropped.store(true, Ordering::SeqCst);
    }
}

// SAFETY: reads only layout-reachable scalars through the borrowed inputs, writes every
// element of the single contiguous output with strict IEEE operations, retains nothing,
// spawns nothing, and reports its (nonexistent) code size truthfully.
unsafe impl NativeEntry for AddMulEntry {
    fn run(
        &self,
        inputs: &[KernelInput<'_>],
        outputs: &mut [KernelOutput<'_>],
    ) -> Result<(), TensorError> {
        self.probe.runs.fetch_add(1, Ordering::SeqCst);

        if self.probe.fail.load(Ordering::SeqCst) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "injected entry failure",
            ));
        }

        let spec = outputs[0].spec();
        let shape = spec.layout.shape().to_vec();
        let base = outputs[0].as_mut_ptr();
        let mut coordinates = vec![0usize; shape.len()];

        for index in 0..spec.layout.numel() {
            let read = |input: &KernelInput<'_>| {
                let layout = input.spec().layout;
                let lead = shape.len() - layout.rank();
                let mut offset = layout.byte_offset() as isize;
                for (axis, &coordinate) in coordinates.iter().enumerate().skip(lead) {
                    if layout.shape()[axis - lead] != 1 {
                        offset += coordinate as isize * layout.byte_strides()[axis - lead];
                    }
                }

                // SAFETY: the signed map reaches an initialized scalar of this input.
                unsafe { input.as_ptr().offset(offset).cast::<f32>().read_unaligned() }
            };
            let value = (read(&inputs[0]) + read(&inputs[1])) * read(&inputs[2]);

            // SAFETY: the fresh contiguous output holds `numel` floats.
            unsafe {
                base.add(spec.layout.byte_offset() + index * 4)
                    .cast::<f32>()
                    .write_unaligned(value);
            }

            for axis in (0..shape.len()).rev() {
                coordinates[axis] += 1;
                if coordinates[axis] < shape[axis] {
                    break;
                }
                coordinates[axis] = 0;
            }
        }
        Ok(())
    }

    fn code_bytes(&self) -> usize {
        256
    }
}

pub(in crate::plan) enum Mode {
    Native { packed_only: bool },
    Fail,
    Decline,
    Wrong,
}

pub(in crate::plan) struct TestGenerator {
    pub(in crate::plan) probe: Probe,
    pub(in crate::plan) mode: Mode,
}

impl Generator for TestGenerator {
    fn generate(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        self.probe.generated.fetch_add(1, Ordering::SeqCst);
        match self.mode {
            Mode::Native { packed_only } => Ok(Generation::Built(request.native(
                AddMulEntry {
                    probe: self.probe.clone(),
                },
                Applicability { packed_only },
            )?)),
            Mode::Fail => Err(TensorError::new(
                ErrorKind::Execution,
                "injected generator failure",
            )),
            Mode::Decline => Ok(Generation::Declined("injected decline")),
            // An executable of another catalog must be rejected against this request.
            Mode::Wrong => {
                let other = runtime_with(CpuThreading::CallerOnly, |_| {});
                let definition = add_mul(&other, 2, false);
                Ok(Generation::Built(
                    other.compile(&definition, CompileOptions::new())?,
                ))
            }
        }
    }
}

pub(in crate::plan) fn identity(name: &'static str) -> GeneratorSpec {
    GeneratorSpec {
        identity: GeneratorIdentity { name, version: "1" },
        provider: ProviderIdentity::of::<TestGenerator>("1"),
        priority: 0,
    }
}

pub(in crate::plan) fn runtime_with(
    threading: CpuThreading,
    register: impl FnOnce(&mut RuntimeBuilder),
) -> Runtime {
    let mut builder = builder_with(threading, CpuFeatures::detect())
        .install(BuiltinCpuProvider)
        .unwrap();
    register(&mut builder);
    builder.build().unwrap()
}

pub(in crate::plan) fn native(
    probe: &Probe,
    packed_only: bool,
) -> impl FnOnce(&mut RuntimeBuilder) {
    let probe = probe.clone();
    move |builder| {
        builder
            .register_generator(
                identity("test_native"),
                TestGenerator {
                    probe,
                    mode: Mode::Native { packed_only },
                },
            )
            .unwrap();
    }
}

#[test]
fn generated_native_variants_serve_tiny_runtime_extents_without_regeneration() {
    let probe = Probe::default();
    let runtime = runtime_with(CpuThreading::CallerOnly, native(&probe, true));
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let options = CompileOptions::new().limits(CompileLimits {
            min_elements: 1,
            ..CompileLimits::DEFAULT
        });
        let compiled = runtime.compile(&definition, options).unwrap();

        let report = compiled.report().unwrap();
        assert_eq!(report.variants().len(), 1);
        assert!(matches!(
            report.variants()[0].producer(),
            Producer::Generator(_)
        ));

        let generated = probe.generated.load(Ordering::SeqCst);
        assert_eq!(generated, 1);
        let generations = runtime.plan_cache_stats().generations;

        for shape in [[0usize, 3], [1, 1], [2, 3], [5, 2], [7, 9]] {
            let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));
            let explained = compiled.explain(&[&x, &y, &z]).unwrap();
            let empty = shape[0] * shape[1] == 0;

            assert_eq!(
                matches!(explained.choice(), Choice::Variant(_)),
                !empty,
                "{shape:?}"
            );

            runtime.clear_selected_paths();
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), ordinary(&x, &y, &z), "{shape:?}");

            if !empty {
                assert_eq!(runtime.selected_paths()[0].name, "generated_native");
            }
        }

        assert_eq!(probe.generated.load(Ordering::SeqCst), generated);
        assert_eq!(runtime.plan_cache_stats().generations, generations);

        // A packed-only entry declines a gathered operand: a miss with the whole definition.
        let (x, y, z) = (
            ramp(&[30, 20], 0.25).transpose(0, 1).unwrap(),
            ramp(&[20, 30], -0.5),
            ramp(&[20, 30], 0.125),
        );

        assert_eq!(
            compiled.explain(&[&x, &y, &z]).unwrap().miss(),
            Some(MissReason::Gathered)
        );
        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            ordinary(&x, &y, &z)
        );
    });
}

#[test]
fn unpacked_native_entries_gather_for_themselves_and_exact_layouts_dispatch_in_request_order() {
    let probe = Probe::default();
    let runtime = runtime_with(CpuThreading::CallerOnly, native(&probe, false));
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);

        let spec = |x: &Tensor| {
            TensorSpec::new(
                x.dtype().identity(),
                x.layout().clone(),
                x.device().identity(),
            )
        };

        let packed = ramp(&[6, 5], 0.25);
        let flipped = ramp(&[5, 6], 0.25).transpose(0, 1).unwrap();
        let y = ramp(&[6, 5], -0.5);
        let z = ramp(&[6, 5], 0.125);

        let options = CompileOptions::new()
            .specialize(Specialization::Exact(Box::from([
                spec(&flipped),
                spec(&y),
                spec(&z),
            ])))
            .specialize(Specialization::Exact(Box::from([
                spec(&packed),
                spec(&y),
                spec(&z),
            ])));

        let compiled = runtime.compile(&definition, options).unwrap();
        assert_eq!(compiled.report().unwrap().variants().len(), 2);

        for x in [&packed, &flipped] {
            let index = match compiled.explain(&[x, &y, &z]).unwrap().choice() {
                Choice::Variant(index) => index,
                other => panic!("{other:?}"),
            };
            assert_eq!(index, usize::from(std::ptr::eq(x, &packed)));
            assert_eq!(
                bits(&compiled.apply(&[x, &y, &z]).unwrap()[0]),
                ordinary(x, &y, &z)
            );
        }

        // A third layout matches no exact variant: layout miss, whole definition.
        let strided = ramp(&[6, 10], 0.5);
        let skipped = strided.narrow(1, 0, 5).unwrap();
        assert_eq!(skipped.shape(), &[6, 5]);

        let explained = compiled.explain(&[&skipped, &y, &z]).unwrap();
        assert_eq!(explained.miss(), Some(MissReason::Layout));
        assert_eq!(
            bits(&compiled.apply(&[&skipped, &y, &z]).unwrap()[0]),
            ordinary(&skipped, &y, &z)
        );
    });
}

#[test]
fn failed_declined_and_invalid_generators_are_recorded_and_the_default_variant_remains() {
    let probe = Probe::default();
    let runtime = runtime_with(CpuThreading::CallerOnly, |builder| {
        for (priority, mode, name) in [
            (30, Mode::Fail, "fails"),
            (20, Mode::Decline, "declines"),
            (10, Mode::Wrong, "wrong"),
        ] {
            let mut spec = identity(name);
            spec.priority = priority;

            builder
                .register_generator(
                    spec,
                    TestGenerator {
                        probe: probe.clone(),
                        mode,
                    },
                )
                .unwrap();
        }

        // Tie and duplicate registrations are rejected before the catalog freezes.
        let tie = GeneratorSpec {
            priority: 10,
            ..identity("tie")
        };

        assert!(
            builder
                .register_generator(
                    tie,
                    TestGenerator {
                        probe: Probe::default(),
                        mode: Mode::Decline
                    }
                )
                .is_err()
        );
        assert!(
            builder
                .register_generator(
                    GeneratorSpec {
                        priority: 99,
                        ..identity("fails")
                    },
                    TestGenerator {
                        probe: Probe::default(),
                        mode: Mode::Decline
                    }
                )
                .is_err()
        );
    });
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();

        let report = compiled.report().unwrap();
        assert_eq!(report.variants().len(), 1);
        assert_eq!(report.variants()[0].producer(), Producer::InterpretedTiles);

        let reasons: Vec<_> = report
            .declined()
            .iter()
            .map(|record| record.reason())
            .collect();

        assert!(matches!(
            reasons[0],
            DeclineReason::GeneratorFailed {
                kind: ErrorKind::Execution,
                ..
            }
        ));
        assert!(matches!(
            reasons[1],
            DeclineReason::Generator {
                reason: "injected decline",
                ..
            }
        ));
        assert!(matches!(
            reasons[2],
            DeclineReason::GeneratorFailed {
                kind: ErrorKind::Catalog,
                ..
            }
        ));

        let (x, y, z) = (
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        );

        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            ordinary(&x, &y, &z)
        );
    });
}

#[test]
fn oversized_generator_yields_to_fitting_candidate() {
    for policy in [
        SpecializationPolicy::Required,
        SpecializationPolicy::Preferred,
    ] {
        for large_first in [true, false] {
            fitting_generator_case(policy, large_first);
        }
        for candidates in [1, 2] {
            interpreted_candidate_case(policy, candidates);
        }
        for bounds in [(0, 1 << 20), (1, 0), (1, 1)] {
            no_candidate_case(policy, bounds);
        }
    }
}

#[test]
fn forced_dispatch_with_exact_generator() {
    use crate::plan::compile::tests::force_test_support::forced_generator_case;

    for fusion in [false, true] {
        for qualified in [false, true] {
            for (name, masked) in [
                ("add_cpu_scalar", false),
                ("add_cpu_scalar", true),
                ("missing_kernel", false),
                ("", false),
            ] {
                forced_generator_case((name, masked, qualified), fusion);
            }
        }
    }
}
